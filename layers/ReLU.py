#this is the ReLU activation function class

import numpy as np
import numpy.typing as npt

class ReLU:

    #declare the types of the attributes set in forward and backward
    inputs: npt.NDArray[np.float64]
    output: npt.NDArray[np.float64]
    derivatives: npt.NDArray[np.float64]

    def forward(self, inputs: npt.NDArray[np.float64]) -> None:
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(
        self, 
        derivatives: npt.NDArray[np.float64] #derivatives from previous layer
    ) -> None:

        #array to hold the derivatives of the ReLU function with respect to the ReLU inputs
        relu_derivatives: list[list[int]] = []

        #iterate through each sample in the ReLU inputs
        for sample in self.inputs:

            sample_derivatives: list[int] = [] #array to hold each samples derivatives

            #iterate through each feature/value in the sample
            for i in sample:
                sample_derivatives.append(0 if i <= 0 else 1)

            relu_derivatives.append(sample_derivatives)

        #apply the chain rule by multiplying the incoming gradients by the ReLU derivatives
        self.derivatives = np.multiply(derivatives, np.array(relu_derivatives))