
import numpy as np
import numpy.typing as npt
from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
from utils.learning_rate_decay import LRDecay
from typing import Optional

#type for layers, activations and loss
type LayerSequenceObject = (
    Layer_Dense |
    ReLU |
    SoftMax |
    CategoricalCrossEntropyLoss
)

#type for trainable layers only
type TrainableLayers = (
    Layer_Dense
)

class AdamGD:

    def __init__(
        self, 
        lr : float, #learning rate
        sequence : list[LayerSequenceObject], #array holding the order of layers and activations of the neural network 
        beta1 : float = 0.9, #exponential decay rate for first moment
        beta2 : float = 0.999, #exponential decay rate for second moment
        decay : Optional[LRDecay] = None #independent learning rate decay class
    ):
        self._learning_rate : float = lr
        self._sequence : list[LayerSequenceObject] = sequence 
        self._beta1 : float = beta1
        self._beta2 : float = beta2
        self._decay : Optional[LRDecay] = decay
        self._iteration_count : int = 1 #tracks the current iteration

        #array to hold the weighted average of derivatives of the weights of all layers
        self._w_moment1_weighted_derivatives : list[npt.NDArray[np.float64]] = []
        #array to hold the weighted average of derivatives of the biases of all layers
        self._b_moment1_weighted_derivatives : list[npt.NDArray[np.float64]] = []
        #array to hold the weighted average of squared derivatives of the weights of all layers
        self._w_moment2_weighted_derivatives : list[npt.NDArray[np.float64]] = []
        #array to hold the weighted average of squared derivatives of the biases of all layers
        self._b_moment2_weighted_derivatives : list[npt.NDArray[np.float64]] = []

        #initialize moments to zero for all trainable layers
        for layer in self._sequence:
            if isinstance(layer, Layer_Dense):
                self._w_moment1_weighted_derivatives.append(
                    np.zeros_like(layer.weights)
                )
                self._b_moment1_weighted_derivatives.append(
                    np.zeros_like(layer.biases)
                )
                self._w_moment2_weighted_derivatives.append(
                    np.zeros_like(layer.weights)
                )
                self._b_moment2_weighted_derivatives.append(
                    np.zeros_like(layer.biases)
                )

    #return the current learning rate and all moment arrays 
    #(initially provided for tests)
    def get_optimizer_parameters(self) -> tuple[
        int,
        float,
        list[npt.NDArray[np.float64]],
        list[npt.NDArray[np.float64]],
        list[npt.NDArray[np.float64]],
        list[npt.NDArray[np.float64]]
    ]:
        return (
            self._iteration_count,
            self._learning_rate,
            self._w_moment1_weighted_derivatives,
            self._b_moment1_weighted_derivatives,
            self._w_moment2_weighted_derivatives,
            self._b_moment2_weighted_derivatives
        )

    def update(self):

        #array to store only those layer objects with updatable parameters (weights and biases)
        layers : list[TrainableLayers] = []

        self._learning_rate = self._decay.forward() if self._decay else self._learning_rate

        #filter only those layer objects with updatable parameters (weights and biases)
        for layer in self._sequence:
            if isinstance(layer, Layer_Dense):
                layers.append(layer)

        #iterate through those layer objects with updatable parameters (weights and biases)
        for index, layer in enumerate(layers):

            #calculate the first moment (exponential weighted average) of the weights gradient
            weights_moment1 = (
                self._beta1 * self._w_moment1_weighted_derivatives[index]
                + (1 - self._beta1) * layer.weights_derivatives
            )

            #calculate the first moment (exponential weighted average) of the bias gradient
            bias_moment1 = (
                self._beta1 * self._b_moment1_weighted_derivatives[index]
                + (1 - self._beta1) * layer.biases_derivatives
            )

            #calculate the second moment (exponential weighted average) of the squared weights gradient
            weights_moment2 = (
                self._beta2 * self._w_moment2_weighted_derivatives[index]
                + (1 - self._beta2) * (layer.weights_derivatives ** 2)
            )

            #calculate the second moment (exponential weighted average) of the squared bias gradient
            bias_moment2 = (
                self._beta2 * self._b_moment2_weighted_derivatives[index]
                + (1 - self._beta2) * (layer.biases_derivatives ** 2)
            )

            #update all the moments after all weights are calculated
            self._w_moment1_weighted_derivatives[index] = weights_moment1
            self._b_moment1_weighted_derivatives[index] = bias_moment1

            self._w_moment2_weighted_derivatives[index] = weights_moment2
            self._b_moment2_weighted_derivatives[index] = bias_moment2

            #apply bias correction to the derivatives
            corrected_weights_moment1 = weights_moment1 / (1 - self._beta1**self._iteration_count)
            corrected_bias_moment1 = bias_moment1 / (1 - self._beta1**self._iteration_count)
            corrected_weights_moment2 = weights_moment2 / (1 - self._beta2**self._iteration_count)
            corrected_bias_moment2 = bias_moment2 / (1 - self._beta2**self._iteration_count)

            #calculate the updates
            weight_update = (
                self._learning_rate
                * corrected_weights_moment1
                / (np.sqrt(corrected_weights_moment2) + 1e-8)
            )

            bias_update = (
                self._learning_rate
                * corrected_bias_moment1
                / (np.sqrt(corrected_bias_moment2) + 1e-8)
            )

            #update the parameters
            layer.update(weight_update, bias_update)

        #increment iteration count
        self._iteration_count += 1
