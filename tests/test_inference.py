from pathlib import Path

import numpy as np
import pytest
from pssp_model import ProteinStructurePredictor


class FakeModel:
    def predict(self, inputs, **_kwargs):
        assert inputs.shape == (1, 400, 20)
        output = np.zeros((1, 400, 3), dtype=np.float32)
        output[0, :] = (0.1, 0.1, 0.8)
        output[0, 0] = (0.9, 0.05, 0.05)
        output[0, 1] = (0.05, 0.85, 0.1)
        return output


def test_predictor_lazy_loads_once_and_returns_summary():
    model_path = Path(__file__).resolve().parents[1] / "best_model_v2.keras"
    load_calls = []

    def loader(path):
        load_calls.append(path)
        return FakeModel()

    predictor = ProteinStructurePredictor(model_path, max_length=8, model_loader=loader)

    assert predictor.status()["loaded"] is False
    first = predictor.predict("ACD")
    second = predictor.predict("AC")

    assert len(load_calls) == 1
    assert first.structure == "HEC"
    assert first.to_dict()["summary"]["class_counts"] == {
        "helix": 1,
        "sheet": 1,
        "coil": 1,
    }
    assert second.structure == "HE"
    assert predictor.status()["loaded"] is True


def test_rejects_model_output_with_enough_residues_but_wrong_tensor_shape():
    class WrongWidth:
        def predict(self, batch, **kwargs):
            return np.ones((1, 2, 3), dtype=np.float32) / 3

    path = Path(__file__).resolve().parents[1] / "best_model_v2.keras"
    predictor = ProteinStructurePredictor(path, model_loader=lambda _: WrongWidth())
    with pytest.raises(ValueError, match="output shape"):
        predictor.predict("AC")


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize(
    ("extra", "valid"),
    [(0, True), (0.000009, True), (0.000011, False), (0.0004, False)],
)
def test_probability_sum_precision(dtype, extra, valid):
    from pssp_model import decode_probabilities

    matrix = np.tile(np.array([0.5, 0.5, extra], dtype=dtype), (400, 1))

    class Model:
        def predict(self, inputs, **kwargs):
            return matrix[None]

    path = Path(__file__).resolve().parents[1] / "best_model_v2.keras"
    predictor = ProteinStructurePredictor(path, model_loader=lambda _: Model())
    if valid:
        assert decode_probabilities(matrix, sequence_length=1) == ("H", (0.5,))
        assert predictor.predict("A").structure == "H"
    else:
        with pytest.raises(ValueError, match="summing to one"):
            decode_probabilities(matrix, sequence_length=1)
        with pytest.raises(ValueError, match="summing to one"):
            predictor.predict("A")
