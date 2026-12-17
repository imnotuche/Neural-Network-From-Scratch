#this is the ReLU activation function class

import numpy as np

class ReLU:
    
    def forward (self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, derivatives):

        #array to hold the derivatives of the loss with respect to the ReLU inputs
        self.derivatives = []
        #array to hold the derivatives of the ReLU function with respect to the ReLU inputs
        relu_derivatives = []

        #iterate through each sample in the ReLU inputs
        for sample in self.inputs:

            sample_derivatives = [] #array to hold each samples derivatives
            #iterate through each feature/value in the sample
            for i in sample:
                sample_derivatives.append(0 if i <= 0 else 1)

            relu_derivatives.append(sample_derivatives)

        #apply the chain rule
        self.derivatives = np.multiply(derivatives, relu_derivatives)