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


def test_training_protects_shipped_file(tmp_path):
    frozen = resource_root() / CONTRACT["artifact"]
    alias = tmp_path / "alias.keras"
    alias.symlink_to(frozen)
    for path in (frozen, alias):
        with pytest.raises(ValueError, match="distinct"):
            train_model(np.empty(0), np.empty(0), output_path=path)
        with pytest.raises(ValueError, match="distinct"):
            fine_tune_model(frozen, np.empty(0), np.empty(0), output_path=path)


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
