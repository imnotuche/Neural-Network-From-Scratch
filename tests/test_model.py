from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
from model.model import Model


type TestLayerSequence = (
    Layer_Dense |
    ReLU |
    SoftMax |
    CategoricalCrossEntropyLoss
)


def create_model_sequence() -> list[TestLayerSequence]:
    dense: Layer_Dense = Layer_Dense(2, 2)

    dense.weights = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float64
    )
    dense.biases = np.array(
        [[0.0, 0.0]],
        dtype=np.float64
    )

    return [
        dense,
        ReLU(),
        SoftMax(),
        CategoricalCrossEntropyLoss()
    ]


#verify that saving a model creates the expected file
def test_save_model(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model.npz"

    model.save(sequence, str(model_path))

    assert model_path.exists()


#verify that saving a model creates the required directory
def test_save_model_creates_directory(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "models" / "model.npz"

    model.save(sequence, str(model_path))

    assert model_path.exists()


#verify that the npz extension is automatically added
def test_save_model_adds_extension(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model"

    model.save(sequence, str(model_path))

    assert (tmp_path / "model.npz").exists()


#verify that saving without overwrite creates a unique filename
def test_save_model_creates_unique_filename(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model.npz"

    model.save(sequence, str(model_path))
    model.save(sequence, str(model_path))

    assert model_path.exists()
    assert (tmp_path / "model_1.npz").exists()


#verify that overwrite replaces an existing model file
def test_save_model_overwrite(tmp_path: Path) -> None:
    model: Model = Model()
    first_sequence: list[TestLayerSequence] = create_model_sequence()
    second_sequence: list[TestLayerSequence] = create_model_sequence()

    second_layer: TestLayerSequence = second_sequence[0]
    assert isinstance(second_layer, Layer_Dense)

    second_layer.weights = np.array(
        [[2.0, 0.0], [0.0, 2.0]],
        dtype=np.float64
    )

    model_path: Path = tmp_path / "model.npz"

    model.save(first_sequence, str(model_path))
    model.save(second_sequence, str(model_path), overwrite=True)

    loaded_model: Model = Model()
    loaded_model.load(str(model_path))

    inputs: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0]],
        dtype=np.float64
    )

    predictions: npt.NDArray[np.float64] = loaded_model.predict(inputs)

    expected: npt.NDArray[np.float64] = np.array(
        [[0.11920292, 0.88079708]],
        dtype=np.float64
    )

    np.testing.assert_allclose(predictions, expected, rtol=1e-6)


#verify that a saved model can be loaded and used for prediction
def test_load_model(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model.npz"

    model.save(sequence, str(model_path))

    loaded_model: Model = Model()
    loaded_model.load(str(model_path))

    inputs: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0]],
        dtype=np.float64
    )

    predictions: npt.NDArray[np.float64] = loaded_model.predict(inputs)

    expected: npt.NDArray[np.float64] = np.array(
        [[0.26894142, 0.73105858]],
        dtype=np.float64
    )

    np.testing.assert_allclose(predictions, expected, rtol=1e-6)


#verify that loading a model preserves its predictions
def test_load_model_preserves_predictions(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model.npz"

    model.save(sequence, str(model_path))

    inputs: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0], [3.0, 1.0]],
        dtype=np.float64
    )

    original_predictions: npt.NDArray[np.float64] = model.predict(inputs)

    loaded_model: Model = Model()
    loaded_model.load(str(model_path))

    loaded_predictions: npt.NDArray[np.float64] = loaded_model.predict(inputs)

    np.testing.assert_allclose(
        loaded_predictions,
        original_predictions
    )


#verify that loading a model preserves the expected output shape
def test_load_model_prediction_shape(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model.npz"

    model.save(sequence, str(model_path))

    loaded_model: Model = Model()
    loaded_model.load(str(model_path))

    inputs: npt.NDArray[np.float64] = np.ones(
        (5, 2),
        dtype=np.float64
    )

    predictions: npt.NDArray[np.float64] = loaded_model.predict(inputs)

    assert predictions.shape == (5, 2)


#verify that predictions from a loaded model sum to one
def test_load_model_probability_sums(tmp_path: Path) -> None:
    model: Model = Model()
    sequence: list[TestLayerSequence] = create_model_sequence()
    model_path: Path = tmp_path / "model.npz"

    model.save(sequence, str(model_path))

    loaded_model: Model = Model()
    loaded_model.load(str(model_path))

    inputs: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0], [3.0, 1.0]],
        dtype=np.float64
    )

    predictions: npt.NDArray[np.float64] = loaded_model.predict(inputs)

    probability_sums: npt.NDArray[np.float64] = np.sum(
        predictions,
        axis=1
    )

    expected: npt.NDArray[np.float64] = np.ones(
        2,
        dtype=np.float64
    )

    np.testing.assert_allclose(probability_sums, expected)


#verify that prediction raises an error when no inference layers exist
def test_predict_without_layers() -> None:
    model: Model = Model()

    inputs: npt.NDArray[np.float64] = np.ones(
        (1, 2),
        dtype=np.float64
    )

    with pytest.raises(ValueError, match="no inference layers"):
        model.predict(inputs)


#verify that loading an unsupported layer type raises an error
def test_load_unsupported_layer(tmp_path: Path) -> None:
    model: Model = Model()
    model_path: Path = tmp_path / "unsupported.npz"

    layers: npt.NDArray[np.str_] = np.array(
        [["layer0", "UnsupportedLayer"]]
    )

    np.savez(model_path, layers=layers)

    with pytest.raises(ValueError, match="Unsupported layer type"):
        model.load(str(model_path))