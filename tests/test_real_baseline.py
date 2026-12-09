"""Reference outputs captured at baa324a before any inference edits."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
from app import create_app
from pssp_model import ProteinStructurePredictor, encode_sequence
from pssp_model.baseline import CONTRACT, resource_root

pytest.importorskip("tensorflow")

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
ARTIFACT = resource_root() / CONTRACT["artifact"]
FIXTURE = Path(__file__).parent / "fixtures" / "v1_scores.npz"
# Absolute tolerances for unrounded float32 scores and four-decimal API values.
RAW_ATOL = 1e-5
JSON_ATOL = RAW_ATOL + 0.00005


def check_result(result, sequence, scores):
    labels = "".join("HEC"[i] for i in scores.argmax(axis=1))
    assert result["sequence"] == sequence
    assert result["prediction"] == labels
    maxima = scores.max(axis=1)
    np.testing.assert_allclose(result["confidence"], maxima, atol=JSON_ATOL, rtol=0)
    assert all(value == round(value, 4) for value in result["confidence"])
    summary = result["summary"]
    assert summary["mean_confidence"] == round(summary["mean_confidence"], 4)
    assert summary["mean_confidence"] == pytest.approx(maxima.mean(), abs=JSON_ATOL)
    assert summary["length"] == len(labels)
    assert summary["class_counts"] == dict(
        zip(("helix", "sheet", "coil"), (labels.count(label) for label in "HEC"))
    )


def test_real_model_and_routes():
    app = create_app()
    client = app.test_client()
    assert client.get("/health").json["model"]["loaded"] is False
    assert client.get("/ready").status_code == 200
    model = app.extensions["prediction_service"]._get_model()
    assert model.count_params() == 646211
    with np.load(FIXTURE) as fixture:
        for seq in ("A", ALPHABET, ALPHABET * 20):
            ref = fixture[f"scores_{len(seq)}"]
            scores = model.predict(encode_sequence(seq)[None], verbose=0)
            assert scores.shape == (1, 400, 3)
            np.testing.assert_allclose(
                scores[0, : len(seq)], ref, atol=RAW_ATOL, rtol=0
            )
            for route, body in [
                ("/predict", {"input_data": seq}),
                ("/api/v1/predict", {"sequence": ">example\n" + seq.lower()}),
            ]:
                res = client.post(route, json=body)
                assert res.status_code == 200
                check_result(res.json, seq, ref)
    for asset in ("/", "/static/pssp.css", "/static/pssp.js"):
        assert client.get(asset).status_code == 200


def test_real_concurrent_cold_and_warm():
    calls = []

    def load(path):
        calls.append(path)
        return ProteinStructurePredictor._load_keras_model(path)

    predictor = ProteinStructurePredictor(ARTIFACT, max_length=20, model_loader=load)
    with np.load(FIXTURE) as fixture, ThreadPoolExecutor(max_workers=4) as pool:
        barrier = Barrier(4)

        def predict(sequence):
            barrier.wait(timeout=30)
            return predictor.predict(sequence).to_dict()

        for _ in range(2):
            seqs = ["A", ALPHABET] * 2
            for seq, result in zip(seqs, pool.map(predict, seqs)):
                check_result(result, seq, fixture[f"scores_{len(seq)}"])
    assert calls == [ARTIFACT]


def test_cli_text_and_json():
    env = dict(os.environ)
    import cli

    env["PYTHONPATH"] = str(Path(cli.__file__).parent)
    command = [sys.executable, "-m", "cli", ALPHABET]
    text = subprocess.check_output(command, env=env, text=True)
    assert text.splitlines() == [
        "Sequence  " + ALPHABET,
        "Structure CCCCCCCHECCCCCCCEEEE",
    ]
    data = subprocess.check_output(
        command + ["--json", "--model", str(ARTIFACT)], env=env, text=True
    )
    with np.load(FIXTURE) as fixture:
        check_result(json.loads(data), ALPHABET, fixture["scores_20"])


def test_descriptor_provenance_is_installed():
    document = resource_root() / CONTRACT["historical_replay_document"]
    assert CONTRACT["candidate_validation_sha256"] in document.read_text(
        encoding="utf-8"
    )


def test_hdf5_training_callback_publishes_loadable_model(tmp_path, monkeypatch):
    import tensorflow as tf
    from pssp_model.training import train_model

    model = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(1)])
    model.compile(loss="mse")

    def save_at_epoch_end(*args, callbacks, **kwargs):
        checkpoint = callbacks[0]
        checkpoint.set_model(model)
        checkpoint.on_epoch_end(0, {"val_accuracy": 1.0})

    monkeypatch.setattr(model, "fit", save_at_epoch_end)
    monkeypatch.setattr("pssp_model.training.build_model", lambda **kwargs: model)
    target = tmp_path / "result.hdf5"
    data = np.ones((2, 1, 1))
    train_model(data, data, output_path=target)
    restored = tf.keras.models.load_model(target, compile=False)
    for actual, expected in zip(restored.get_weights(), model.get_weights()):
        np.testing.assert_array_equal(actual, expected)
