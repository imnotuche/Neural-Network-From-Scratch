import numpy as np
import numpy.typing as npt
import pytest

from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss


@pytest.fixture
def loss() -> CategoricalCrossEntropyLoss:
    return CategoricalCrossEntropyLoss()


def test_forward_with_label_encoded_targets(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify loss calculation with integer class labels
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3],
        [0.2, 0.2, 0.6]
    ])

    targets: npt.NDArray[np.int_] = np.array([0, 1, 2])

    result = loss.forward(predictions, targets)

    expected: float = -np.mean(np.log([0.7, 0.6, 0.6]))

    assert result == pytest.approx(expected)


def test_forward_with_one_hot_targets(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify loss calculation with one-hot encoded targets
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3],
        [0.2, 0.2, 0.6]
    ])

    targets: npt.NDArray[np.float64] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])

    result = loss.forward(predictions, targets)

    expected: float = -np.mean(np.log([0.7, 0.6, 0.6]))

    assert result == pytest.approx(expected)


def test_forward_stores_clipped_predictions(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify predictions are clipped to prevent log(0)
    predictions: npt.NDArray[np.float64] = np.array([
        [0.0, 1.0, 0.0]
    ])

    targets: npt.NDArray[np.int_] = np.array([0])

    loss.forward(predictions, targets)

    expected: npt.NDArray[np.float64] = np.array([
        [1e-7, 1 - 1e-7, 1e-7]
    ])

    np.testing.assert_allclose(loss.inputs, expected)


def test_forward_stores_integer_targets(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify label-encoded targets are stored as integer indices
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3]
    ])

    targets: npt.NDArray[np.int_] = np.array([0, 1])

    loss.forward(predictions, targets)

    np.testing.assert_array_equal(loss.targets, targets)
    assert np.issubdtype(loss.targets.dtype, np.integer)


def test_forward_converts_one_hot_targets_to_indices(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify one-hot targets are converted to class indices
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3]
    ])

    targets: npt.NDArray[np.float64] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    loss.forward(predictions, targets)

    expected: npt.NDArray[np.int_] = np.array([0, 1])

    np.testing.assert_array_equal(loss.targets, expected)


def test_backward_calculates_correct_derivatives(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify derivatives with respect to the predicted probabilities
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3]
    ])

    targets: npt.NDArray[np.int_] = np.array([0, 1])

    loss.forward(predictions, targets)
    loss.backward()

    expected: npt.NDArray[np.float64] = np.array([
        [-1 / (2 * 0.7), 0.0, 0.0],
        [0.0, -1 / (2 * 0.6), 0.0]
    ])

    np.testing.assert_allclose(loss.derivatives, expected)


def test_backward_with_one_hot_targets(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify backward derivatives are correct with one-hot targets
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3]
    ])

    targets: npt.NDArray[np.float64] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    loss.forward(predictions, targets)
    loss.backward()

    expected: npt.NDArray[np.float64] = np.array([
        [-1 / (2 * 0.7), 0.0, 0.0],
        [0.0, -1 / (2 * 0.6), 0.0]
    ])

    np.testing.assert_allclose(loss.derivatives, expected)


def test_backward_derivatives_have_same_shape_as_predictions(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify derivative dimensions match the prediction dimensions
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3]
    ])

    targets: npt.NDArray[np.int_] = np.array([0, 1])

    loss.forward(predictions, targets)
    loss.backward()

    assert loss.derivatives.shape == predictions.shape


def test_forward_rejects_invalid_target_dimensions(
    loss: CategoricalCrossEntropyLoss
) -> None:
    #verify target arrays with unsupported dimensions are rejected
    predictions: npt.NDArray[np.float64] = np.array([
        [0.7, 0.2, 0.1]
    ])

    targets: npt.NDArray[np.float64] = np.array([[[1.0, 0.0, 0.0]]])

    with pytest.raises(ValueError, match="y_true must be 1D or 2D"):
        loss.forward(predictions, targets)