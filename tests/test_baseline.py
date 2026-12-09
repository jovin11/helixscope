import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from app import create_app
from pssp_model import decode_probabilities, encode_sequence, encode_structures
from pssp_model.baseline import CONTRACT, WIDTH, resource_root
from pssp_model.training import fine_tune_model, train_model


def test_encoding_contract():
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    assert CONTRACT["amino_acids"] == alphabet
    assert CONTRACT["classes"] == ["H", "E", "C"]
    encoded = encode_sequence(alphabet)
    assert encoded.dtype == np.float32
    assert encoded.shape == (400, 20)
    np.testing.assert_array_equal(encoded[:20], np.eye(20))
    assert not encoded[20:].any()
    np.testing.assert_array_equal(encode_structures("HEC")[:3], np.eye(3))


@pytest.mark.parametrize(
    "row",
    [[2, -1, 0], [0.2, 0.2, 0.2], [np.nan, 0, 1], [np.inf, 0, 0], [1, 0], [1, 0, 0, 0]],
)
def test_invalid_distribution(row):
    with pytest.raises(ValueError):
        decode_probabilities(np.array([row], dtype=float), sequence_length=1)


@pytest.mark.parametrize("sequence", ["", "AX", ">one\nA\n>two\nC", "A" * 401])
def test_invalid_request(sequence):
    response = (
        create_app().test_client().post("/predict", json={"input_data": sequence})
    )
    assert response.status_code == 422
    assert {"error", "details"} == response.json.keys()


def test_service_errors(tmp_path):
    path = tmp_path / "candidate.keras"
    client = create_app({"MODEL_PATH": path}).test_client()
    for contents in (None, b"corrupt", b"PK\x03\x04other model"):
        if contents is not None:
            path.write_bytes(contents)
        assert client.get("/health").json["model"]["loaded"] is False
        for response in (
            client.get("/ready"),
            client.post("/predict", json={"sequence": "A"}),
        ):
            assert response.status_code == 503
            assert response.json == {"error": "The prediction model is unavailable."}
    for payload, status in [({"sequence": 5}, 400), ({"sequence": "A" * 70000}, 413)]:
        response = client.post("/predict", json=payload)
        assert response.status_code == status
        assert set(response.json) == {"error"}


def test_training_protects_existing_destinations(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Existing destination reached model initialization")

    monkeypatch.setattr("pssp_model.training.build_model", unexpected)
    monkeypatch.setitem(
        sys.modules, "tensorflow.keras.models", SimpleNamespace(load_model=unexpected)
    )
    original = (resource_root() / CONTRACT["artifact"]).read_bytes()
    copy = tmp_path / CONTRACT["artifact"]
    copy.write_bytes(original)
    hard = tmp_path / "hard.keras"
    os.link(copy, hard)
    alias = tmp_path / "alias.keras"
    alias.symlink_to(copy)
    dangling = tmp_path / "dangling.keras"
    dangling.symlink_to(tmp_path / "absent")
    folder = tmp_path / "nested"
    folder.mkdir()
    x, y = np.zeros((2, 400, 20)), np.zeros((2, 400, 3))
    for path in (copy, hard, alias, dangling, folder / ".." / copy.name):
        with pytest.raises(FileExistsError):
            train_model(x, y, output_path=path)
        with pytest.raises(FileExistsError):
            fine_tune_model(copy, x, y, output_path=path)
        assert copy.read_bytes() == original
    assert dangling.is_symlink() and not dangling.exists()


def test_checkpoint_atomic_publication(tmp_path):
    from pssp_model.training import _new_checkpoint

    target = tmp_path / "result.keras"
    with pytest.raises(FileExistsError), _new_checkpoint(target) as staged:
        staged.write_bytes(b"candidate")
        target.write_bytes(b"concurrent winner")
    assert target.read_bytes() == b"concurrent winner"
    assert not staged.exists()
    other = tmp_path / "new.keras"
    with _new_checkpoint(other) as staged:
        staged.write_bytes(b"finished")
    assert other.read_bytes() == b"finished"


def test_invalid_admission_limit():
    with pytest.raises(ValueError):
        create_app({"MAX_SEQUENCE_LENGTH": WIDTH + 1})


def test_unavailable_loader_is_retryable(monkeypatch):
    from pssp_model import ProteinStructurePredictor

    calls = []

    def unavailable(path):
        calls.append(path)
        raise ImportError("Unsupported runtime")

    monkeypatch.setattr(
        ProteinStructurePredictor, "_load_keras_model", staticmethod(unavailable)
    )
    client = create_app().test_client()
    assert client.get("/ready").status_code == 503
    assert client.get("/health").json["model"]["loaded"] is False
    assert client.post("/predict", json={"sequence": "A"}).status_code == 503
    assert len(calls) == 2


def test_invalid_checkpoint_paths_fail_before_training(tmp_path):
    x, y = np.zeros((2, 400, 20)), np.zeros((2, 400, 3))
    for path, error in [
        (tmp_path / "result.txt", ValueError),
        (tmp_path / "absent" / "result.keras", FileNotFoundError),
        (tmp_path / ("x" * 5000 + ".keras"), OSError),
    ]:
        with pytest.raises(error):
            train_model(x, y, output_path=path)
        with pytest.raises(error):
            fine_tune_model(tmp_path / "unused", x, y, output_path=path)


def test_link_restriction_precedes_model_initialization(tmp_path, monkeypatch):
    target = tmp_path / "result.keras"

    def deny_link(source, destination):
        assert source.is_file()
        assert source.parent.parent == destination.parent == tmp_path
        assert destination != target
        raise PermissionError("Hard links restricted")

    def unexpected(*args, **kwargs):
        pytest.fail("Model initialized before link probe")

    monkeypatch.setattr(os, "link", deny_link)
    monkeypatch.setattr("pssp_model.training.build_model", unexpected)
    monkeypatch.setitem(
        sys.modules, "tensorflow.keras.models", SimpleNamespace(load_model=unexpected)
    )
    x, y = np.zeros((2, 400, 20)), np.zeros((2, 400, 3))
    with pytest.raises(PermissionError, match="Hard links restricted"):
        train_model(x, y, output_path=target)
    with pytest.raises(PermissionError, match="Hard links restricted"):
        fine_tune_model(tmp_path / "unused", x, y, output_path=target)
    assert list(tmp_path.iterdir()) == []
