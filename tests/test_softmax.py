import numpy as np
import numpy.typing as npt
import pytest

from layers.softmax import SoftMax


@pytest.fixture
def softmax() -> SoftMax:
    return SoftMax()


def test_forward_returns_probabilities(
    softmax: SoftMax
) -> None:
    #verify softmax produces the correct probabilities
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0, 3.0],
        [1.0, 1.0, 1.0]
    ])

    softmax.forward(inputs)

    expected: npt.NDArray[np.float64] = np.array([
        [0.09003057, 0.24472847, 0.66524096],
        [1 / 3, 1 / 3, 1 / 3]
    ])

    np.testing.assert_allclose(softmax.output, expected, rtol=1e-6)


def test_forward_probabilities_sum_to_one(
    softmax: SoftMax
) -> None:
    #verify probabilities in each sample sum to one
    inputs: npt.NDArray[np.float64] = np.array([
        [2.0, 3.0, 5.0],
        [1.0, 4.0, 2.0],
        [7.0, 2.0, 1.0]
    ])

    softmax.forward(inputs)

    expected: npt.NDArray[np.float64] = np.ones(3)

    np.testing.assert_allclose(
        np.sum(softmax.output, axis=1),
        expected
    )


def test_forward_probabilities_are_between_zero_and_one(
    softmax: SoftMax
) -> None:
    #verify all output probabilities are between zero and one
    inputs: npt.NDArray[np.float64] = np.array([
        [2.0, 3.0, 5.0],
        [1.0, 4.0, 2.0]
    ])

    softmax.forward(inputs)

    assert np.all(softmax.output >= 0)
    assert np.all(softmax.output <= 1)


def test_forward_preserves_input_shape(
    softmax: SoftMax
) -> None:
    #verify softmax output has the same dimensions as its input
    inputs: npt.NDArray[np.float64] = np.random.randn(5, 4)

    softmax.forward(inputs)

    assert softmax.output.shape == inputs.shape


def test_forward_handles_large_inputs(
    softmax: SoftMax
) -> None:
    #verify numerical stability with large input values
    inputs: npt.NDArray[np.float64] = np.array([
        [1000.0, 1001.0, 1002.0],
        [2000.0, 2000.0, 2000.0]
    ])

    softmax.forward(inputs)

    assert np.all(np.isfinite(softmax.output))

    np.testing.assert_allclose(
        np.sum(softmax.output, axis=1),
        np.ones(2)
    )


def test_backward_calculates_correct_derivatives(
    softmax: SoftMax
) -> None:
    #verify softmax backward calculates the correct derivatives using the jacobian
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0, 3.0]
    ])

    incoming_derivatives: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0, 3.0]
    ])

    softmax.forward(inputs)
    softmax.backward(incoming_derivatives)

    probabilities = softmax.output[0]

    jacobian: npt.NDArray[np.float64] = (
        np.diag(probabilities) - np.outer(probabilities, probabilities)
    )

    expected: npt.NDArray[np.float64] = np.array([
        jacobian.T @ incoming_derivatives[0]
    ])

    np.testing.assert_allclose(softmax.derivatives, expected)


def test_backward_handles_multiple_samples(
    softmax: SoftMax
) -> None:
    #verify derivatives are calculated independently for each sample
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 2.0, 1.0]
    ])

    incoming_derivatives: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 2.0, 1.0]
    ])

    softmax.forward(inputs)
    softmax.backward(incoming_derivatives)

    assert softmax.derivatives.shape == inputs.shape


def test_backward_derivatives_match_input_shape(
    softmax: SoftMax
) -> None:
    #verify backward derivatives have the same shape as the input
    inputs: npt.NDArray[np.float64] = np.random.randn(4, 5)

    incoming_derivatives: npt.NDArray[np.float64] = np.random.randn(4, 5)

    softmax.forward(inputs)
    softmax.backward(incoming_derivatives)

    assert softmax.derivatives.shape == inputs.shape


def test_backward_with_zero_incoming_derivatives(
    softmax: SoftMax
) -> None:
    #verify zero incoming derivatives produce zero output derivatives
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 2.0, 1.0]
    ])

    incoming_derivatives: npt.NDArray[np.float64] = np.zeros((2, 3))

    softmax.forward(inputs)
    softmax.backward(incoming_derivatives)

    expected: npt.NDArray[np.float64] = np.zeros((2, 3))

    np.testing.assert_allclose(softmax.derivatives, expected)


def test_backward_derivatives_sum_to_zero(
    softmax: SoftMax
) -> None:
    #verify derivatives with respect to softmax inputs sum to zero per sample
    inputs: npt.NDArray[np.float64] = np.random.randn(3, 4)

    incoming_derivatives: npt.NDArray[np.float64] = np.random.randn(3, 4)

    softmax.forward(inputs)
    softmax.backward(incoming_derivatives)

    expected: npt.NDArray[np.float64] = np.zeros(3)

    np.testing.assert_allclose(
        np.sum(softmax.derivatives, axis=1),
        expected,
        atol=1e-10
    )