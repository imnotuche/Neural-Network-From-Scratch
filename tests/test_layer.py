import numpy as np
import numpy.typing as npt
import pytest

from layers.layer import Layer_Dense

@pytest.fixture
def dense_layer() -> Layer_Dense:
    return Layer_Dense(2, 2)


#verify that weights and biases have the correct shapes
def test_parameter_initialization(dense_layer: Layer_Dense):
    assert dense_layer.weights.shape == (2, 2)
    assert dense_layer.biases.shape == (1, 2)


#verify that weights and biases are initialized with the expected values
def test_parameter_initialization_values(dense_layer: Layer_Dense):
    np.testing.assert_array_equal(
        dense_layer.biases,
        np.zeros((1, 2))
    )

    assert np.any(dense_layer.weights != 0)


#verify that input and output arrays are initialized with the correct shapes
def test_input_output_initialization(dense_layer: Layer_Dense):
    assert dense_layer.inputs.shape == (0, 2)
    assert dense_layer.output.shape == (0, 2)


#verify that all derivative arrays are initialized with zeros
def test_derivative_initialization(dense_layer: Layer_Dense):
    derivatives: list[npt.NDArray[np.float64]] = [
        dense_layer.weights_derivatives,
        dense_layer.biases_derivatives,
        dense_layer.inputs_derivatives,
        dense_layer.derivatives
    ]

    for derivative in derivatives:
        np.testing.assert_array_equal(
            derivative,
            np.zeros_like(derivative)
        )


#verify that forward propagation stores the inputs correctly
def test_forward_stores_inputs(dense_layer: Layer_Dense):
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    dense_layer.forward(inputs)

    np.testing.assert_array_equal(dense_layer.inputs, inputs)


#verify that forward propagation calculates the correct output
def test_forward_calculation(dense_layer: Layer_Dense):
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    dense_layer.weights = np.array([
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    dense_layer.biases = np.array([
        [0.5, 0.6]
    ])

    dense_layer.forward(inputs)

    expected_output: npt.NDArray[np.float64] = np.array([
        [1.2, 1.6],
        [2.0, 2.8]
    ])

    np.testing.assert_allclose(
        dense_layer.output,
        expected_output
    )


#verify that backward propagation calculates the correct weight gradients
def test_weights_derivatives(dense_layer: Layer_Dense):
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    derivatives: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    dense_layer.forward(inputs)
    dense_layer.backward(derivatives)

    expected_weights_derivatives: npt.NDArray[np.float64] = np.array([
        [10.0, 14.0],
        [14.0, 20.0]
    ])

    np.testing.assert_allclose(
        dense_layer.weights_derivatives,
        expected_weights_derivatives
    )


#verify that backward propagation calculates the correct bias gradients
def test_biases_derivatives(dense_layer: Layer_Dense):
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    derivatives: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    dense_layer.forward(inputs)
    dense_layer.backward(derivatives)

    expected_biases_derivatives: npt.NDArray[np.float64] = np.array([
        [4.0, 6.0]
    ])

    np.testing.assert_allclose(
        dense_layer.biases_derivatives,
        expected_biases_derivatives
    )


#verify that backward propagation calculates the correct input gradients
def test_inputs_derivatives(dense_layer: Layer_Dense):
    dense_layer.weights = np.array([
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    derivatives: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    dense_layer.forward(inputs)
    dense_layer.backward(derivatives)

    expected_inputs_derivatives: npt.NDArray[np.float64] = np.array([
        [0.5, 1.1],
        [1.1, 2.5]
    ])

    np.testing.assert_allclose(
        dense_layer.inputs_derivatives,
        expected_inputs_derivatives
    )


#verify that the general derivatives attribute stores the input gradients
def test_general_derivatives(dense_layer: Layer_Dense):
    inputs: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0]
    ])

    derivatives: npt.NDArray[np.float64] = np.array([
        [1.0, 2.0]
    ])

    dense_layer.forward(inputs)
    dense_layer.backward(derivatives)

    np.testing.assert_array_equal(
        dense_layer.derivatives,
        dense_layer.inputs_derivatives
    )


#verify that the update method correctly updates weights and biases
def test_parameter_update(dense_layer: Layer_Dense):
    dense_layer.weights = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    dense_layer.biases = np.array([
        [5.0, 6.0]
    ])

    weight_updates: npt.NDArray[np.float64] = np.array([
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    bias_updates: npt.NDArray[np.float64] = np.array([
        [0.5, 0.6]
    ])

    dense_layer.update(weight_updates, bias_updates)

    expected_weights: npt.NDArray[np.float64] = np.array([
        [0.9, 1.8],
        [2.7, 3.6]
    ])

    expected_biases: npt.NDArray[np.float64] = np.array([
        [4.5, 5.4]
    ])

    np.testing.assert_allclose(
        dense_layer.weights,
        expected_weights
    )

    np.testing.assert_allclose(
        dense_layer.biases,
        expected_biases
    )