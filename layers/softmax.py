#this is the softmax activation function class

import numpy as np
import numpy.typing as npt

class SoftMax:

    #declare the types of the attributes set in forward and backward
    output: npt.NDArray[np.float64]
    derivatives: npt.NDArray[np.float64]

    def forward(self, inputs: npt.NDArray[np.float64]) -> None:
        #subtract the largest number per matrix row (features)
        #from each number in that row making the highest number 0,
        #exponentiate them and keep the outputs in the same
        #dimensions as their inputs
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))

        #normalise to (0, 1)
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities

    def backward(
        self,
        derivatives: npt.NDArray[np.float64] #derivatives of the previous layer
    ) -> None:
        #array to hold the derivatives of the loss with respect to the softmax inputs
        derivatives_list: list[npt.NDArray[np.float64]] = []

        #iterate through each sample in the softmax output
        for sample_index, sample in enumerate(self.output):
            #array to hold the jacobian matrix for each sample
            jacobian: list[list[np.float64]] = []

            #iterate through each class in the sample
            for i in range(len(sample)):
                #array to hold the derivatives of probabilities with respect
                #to the softmax inputs for each class in the sample
                row: list[np.float64] = []

                #compare each class in the sample to every other class in the sample
                for j in range(len(sample)):

                    if i == j:
                        #apply the derivative of the softmax function for the correct class
                        row.append(sample[i] * (1 - sample[i]))
                    else:
                        #apply the derivative of the softmax function for the incorrect classes
                        row.append(-sample[i] * sample[j])

                jacobian.append(row)

            derivatives_list.append(
                #apply chain rule
                np.dot(np.array(jacobian).T, derivatives[sample_index])
            )

        self.derivatives = np.array(derivatives_list)