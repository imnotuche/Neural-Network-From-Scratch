import numpy as np
import numpy.typing as npt
from layers.ReLU import ReLU


def test_forward():
    #verify that positive inputs remain unchanged while zero and negative inputs become zero
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.array(
        [[-2.0, 0.0, 3.0], [4.0, -5.0, 6.0]]
    )

    expected_output: npt.NDArray[np.float64] = np.array(
        [[0.0, 0.0, 3.0], [4.0, 0.0, 6.0]]
    )

    relu.forward(inputs)

    np.testing.assert_array_equal(relu.output, expected_output)


def test_forward_output_shape():
    #verify that the ReLU output retains the dimensions of its input
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.random.randn(5, 3)

    relu.forward(inputs)

    assert relu.output.shape == inputs.shape


def test_forward_stores_inputs():
    #verify that the original inputs are stored for use during backpropagation
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.array(
        [[-1.0, 2.0], [3.0, -4.0]]
    )

    relu.forward(inputs)

    np.testing.assert_array_equal(relu.inputs, inputs)


def test_backward_positive_inputs():
    #verify that incoming gradients pass through unchanged when the corresponding inputs are positive
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0], [3.0, 4.0]]
    )

    incoming_derivatives: npt.NDArray[np.float64] = np.array(
        [[0.5, 1.0], [1.5, 2.0]]
    )

    relu.forward(inputs)
    relu.backward(incoming_derivatives)

    np.testing.assert_array_equal(
        relu.derivatives,
        incoming_derivatives
    )


def test_backward_negative_inputs():
    #verify that gradients corresponding to negative inputs are set to zero
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.array(
        [[-1.0, -2.0], [-3.0, -4.0]]
    )

    incoming_derivatives: npt.NDArray[np.float64] = np.array(
        [[0.5, 1.0], [1.5, 2.0]]
    )

    expected_derivatives: npt.NDArray[np.float64] = np.zeros((2, 2))

    relu.forward(inputs)
    relu.backward(incoming_derivatives)

    np.testing.assert_array_equal(
        relu.derivatives,
        expected_derivatives
    )


def test_backward_zero_inputs():
    #verify that gradients corresponding to inputs equal to zero are also set to zero
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.array(
        [[0.0, 2.0], [-3.0, 0.0]]
    )

    incoming_derivatives: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0], [3.0, 4.0]]
    )

    expected_derivatives: npt.NDArray[np.float64] = np.array(
        [[0.0, 2.0], [0.0, 0.0]]
    )

    relu.forward(inputs)
    relu.backward(incoming_derivatives)

    np.testing.assert_array_equal(
        relu.derivatives,
        expected_derivatives
    )


def test_backward_mixed_inputs():
    #verify that the chain rule produces the correct gradients for positive, negative and zero inputs
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.array(
        [[-2.0, 3.0, 0.0], [4.0, -5.0, 6.0]]
    )

    incoming_derivatives: npt.NDArray[np.float64] = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    )

    expected_derivatives: npt.NDArray[np.float64] = np.array(
        [[0.0, 2.0, 0.0], [4.0, 0.0, 6.0]]
    )

    relu.forward(inputs)
    relu.backward(incoming_derivatives)

    np.testing.assert_array_equal(
        relu.derivatives,
        expected_derivatives
    )


def test_backward_output_shape():
    #verify that the calculated gradients retain the dimensions of the incoming gradients
    relu = ReLU()

    inputs: npt.NDArray[np.float64] = np.random.randn(5, 3)
    incoming_derivatives: npt.NDArray[np.float64] = np.random.randn(5, 3)

    relu.forward(inputs)
    relu.backward(incoming_derivatives)

    assert relu.derivatives.shape == incoming_derivatives.shape