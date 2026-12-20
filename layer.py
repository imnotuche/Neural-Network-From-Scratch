#this is the layer class

import numpy as np

class Layer_Dense:
    #inputs: number of inputs/previous neurons
    #neurons: number of resulting neurons
    def __init__(self, inputs, neurons):

        # Initialize weights in the shape (inputs, neurons) using HE initialization, 
        #scaled by the number of input neurons
        self.weights = np.random.randn(inputs, neurons) * np.sqrt(2 / inputs)
        #initialize random vector of biases of shape (1, neurons)
        self.biases = np.zeros((1, neurons))

    def forward(self, inputs):
        self.inputs = np.array(inputs)
        self.output = np.dot(inputs, self.weights) + self.biases


    def backward(self, derivatives):

        #calculate the gradient of the loss function with respect to the weights
        self.weights_derivatives = np.dot(self.inputs.T, derivatives)
        #calculate the gradient of the loss function with respect to the biases
        self.biases_derivatives = np.sum(derivatives, axis=0, keepdims=True)
        #calculate the gradient of the loss function with respect to the inputs
        self.inputs_derivatives = np.dot(derivatives, self.weights.T)  

        #for caller to access the derivatives of the loss function with respect to the inputs
        self.derivatives = self.inputs_derivatives

    def update(self, optimized_weight_derivatives, optimised_bias_derivatives):
        #update the weights and biases using optimized derivatives from the optimizer
        self.weights -= optimized_weight_derivatives
        self.biases -= optimised_bias_derivatives
