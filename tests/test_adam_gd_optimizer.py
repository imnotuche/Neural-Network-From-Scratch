import numpy as np
import numpy.typing as npt
import pytest
from typing import TypeAlias

from optimiser.adam_gd_optimizer import AdamGD
from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from utils.learning_rate_decay import LRDecay


#type representing the values returned by the optimizer getter
OptimizerParameters: TypeAlias = tuple[
    int,
    float,
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.float64]]
]


@pytest.fixture
def dense_layer() -> Layer_Dense:
    return Layer_Dense(2, 3)


@pytest.fixture
def optimizer(dense_layer: Layer_Dense) -> AdamGD:
    return AdamGD(
        lr=0.01,
        sequence=[dense_layer]
    )


#verify that the optimizer initializes the correct number of moment arrays
def test_moment_initialization(optimizer: AdamGD):
    _, _, w_m1, b_m1, w_m2, b_m2 = optimizer.get_optimizer_parameters()

    assert len(w_m1) == 1
    assert len(b_m1) == 1
    assert len(w_m2) == 1
    assert len(b_m2) == 1


#verify that all moment arrays are initialized with zeros
def test_moments_start_at_zero(optimizer: AdamGD):
    _, _, w_m1, b_m1, w_m2, b_m2 = optimizer.get_optimizer_parameters()

    for moment in w_m1 + b_m1 + w_m2 + b_m2:
        np.testing.assert_array_equal(moment, np.zeros_like(moment))


#verify that only dense layers receive moment arrays
def test_only_trainable_layers_are_initialized(dense_layer: Layer_Dense):
    relu: ReLU = ReLU()

    optimizer: AdamGD = AdamGD(
        lr=0.01,
        sequence=[dense_layer, relu]
    )

    _, _, w_m1, b_m1, w_m2, b_m2 = optimizer.get_optimizer_parameters()

    assert len(w_m1) == 1
    assert len(b_m1) == 1
    assert len(w_m2) == 1
    assert len(b_m2) == 1


#verify that the optimizer updates the weights and biases
def test_parameter_update(optimizer: AdamGD, dense_layer: Layer_Dense):
    dense_layer.weights_derivatives = np.ones_like(dense_layer.weights)
    dense_layer.biases_derivatives = np.ones_like(dense_layer.biases)

    original_weights: npt.NDArray[np.float64] = dense_layer.weights.copy()
    original_biases: npt.NDArray[np.float64] = dense_layer.biases.copy()

    optimizer.update()

    assert not np.array_equal(dense_layer.weights, original_weights)
    assert not np.array_equal(dense_layer.biases, original_biases)


#verify that the first moment is updated using the exponential weighted average formula
def test_first_moment_calculation(optimizer: AdamGD, dense_layer: Layer_Dense):
    dense_layer.weights_derivatives = np.ones_like(dense_layer.weights)
    dense_layer.biases_derivatives = np.ones_like(dense_layer.biases)

    optimizer.update()

    _, _, w_m1, b_m1, _, _ = optimizer.get_optimizer_parameters()

    expected_weights: npt.NDArray[np.float64] = (
        (1 - 0.9) * np.ones_like(dense_layer.weights)
    )

    expected_biases: npt.NDArray[np.float64] = (
        (1 - 0.9) * np.ones_like(dense_layer.biases)
    )

    np.testing.assert_allclose(w_m1[0], expected_weights)
    np.testing.assert_allclose(b_m1[0], expected_biases)


#verify that the second moment is updated using the squared gradients
def test_second_moment_calculation(optimizer: AdamGD, dense_layer: Layer_Dense):
    dense_layer.weights_derivatives = np.ones_like(dense_layer.weights) * 2
    dense_layer.biases_derivatives = np.ones_like(dense_layer.biases) * 2

    optimizer.update()

    _, _, _, _, w_m2, b_m2 = optimizer.get_optimizer_parameters()

    expected_weights: npt.NDArray[np.float64] = (
        (1 - 0.999) * np.ones_like(dense_layer.weights) * 4
    )

    expected_biases: npt.NDArray[np.float64] = (
        (1 - 0.999) * np.ones_like(dense_layer.biases) * 4
    )

    np.testing.assert_allclose(w_m2[0], expected_weights)
    np.testing.assert_allclose(b_m2[0], expected_biases)


#verify that the iteration count increments after each update
def test_iteration_count(optimizer: AdamGD):
    optimizer.update()
    optimizer.update()

    iteration_count, _, _, _, _, _ = optimizer.get_optimizer_parameters()

    assert iteration_count == 3

#verify that the learning rate remains unchanged on the first update and decays on the second
def test_learning_rate_decay(dense_layer: Layer_Dense):
    decay: LRDecay = LRDecay(lr=0.01, rate=0.01)

    optimizer: AdamGD = AdamGD(
        lr=0.01,
        sequence=[dense_layer],
        decay=decay
    )

    #verify that the first update uses the initial learning rate
    optimizer.update()

    _, lr, _, _, _, _ = optimizer.get_optimizer_parameters()
    assert lr == pytest.approx(0.01)

    #verify that the second update applies the first decay step
    optimizer.update()

    _, lr, _, _, _, _ = optimizer.get_optimizer_parameters()

    expected_lr: float = 0.01 / (1 + (0.01 * 1))

    assert lr == pytest.approx(expected_lr)