import numpy as np
import numpy.typing as npt

class Layer_Dense:

    def __init__(
        self,
        inputs: int, #number of inputs/previous neurons
        neurons: int #number of resulting neurons
    ):

        #initialize weights using He initialization
        self.weights: npt.NDArray[np.float64] = (
            np.random.randn(inputs, neurons) * np.sqrt(2 / inputs)
        )

        #initialize biases
        self.biases: npt.NDArray[np.float64] = np.zeros((1, neurons))

        #initialize the input and output arrays
        self.inputs: npt.NDArray[np.float64] = np.zeros((0, inputs))
        self.output: npt.NDArray[np.float64] = np.zeros((0, neurons))

        #initialize gradients of the weights and biases
        self.weights_derivatives: npt.NDArray[np.float64] = np.zeros_like(self.weights)
        self.biases_derivatives: npt.NDArray[np.float64] = np.zeros_like(self.biases)

        #initialize gradients with respect to the inputs
        self.inputs_derivatives: npt.NDArray[np.float64] = np.zeros((0, inputs))

        #initialize the general derivatives attribute
        self.derivatives: npt.NDArray[np.float64] = np.zeros((0, inputs))

    def forward(self, inputs: npt.NDArray[np.float64]) -> None:
        self.inputs = np.array(inputs, dtype=np.float64)
        self.output = np.dot(self.inputs, self.weights) + self.biases

    def backward(self, derivatives: npt.NDArray[np.float64]) -> None:

        #calculate the gradient of the loss function with respect to the weights
        self.weights_derivatives = np.dot(self.inputs.T, derivatives)

        #calculate the gradient of the loss function with respect to the biases
        self.biases_derivatives = np.sum(derivatives, axis=0, keepdims=True)

        #calculate the gradient of the loss function with respect to the inputs
        self.inputs_derivatives = np.dot(derivatives, self.weights.T)

        #make the input derivatives accessible to the previous layer
        self.derivatives = self.inputs_derivatives

    def update(
        self,
        optimized_weight_derivatives: npt.NDArray[np.float64],
        optimised_bias_derivatives: npt.NDArray[np.float64]
    ) -> None:

        #update weights and biases using optimized derivatives
        self.weights -= optimized_weight_derivatives
        self.biases -= optimised_bias_derivatives