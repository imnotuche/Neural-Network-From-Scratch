#this is the ReLU activation function class

import numpy as np

class ReLU:
    
    def forward (self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, derivatives):

        self.derivatives = []

        relu_derivatives = []

        for sample in self.inputs:
            sample_derivatives = []
            for i in sample:
                sample_derivatives.append(0 if i <= 0 else 1)

            relu_derivatives.append(sample_derivatives)

        self.derivatives = np.multiply(derivatives, relu_derivatives)