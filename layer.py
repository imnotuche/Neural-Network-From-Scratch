#this is the layer class

import numpy as np

class Layer_Dense:
    #inputs: number of inputs/previous neurons
    #neurons: number of resulting neurons
    def __init__(self, inputs, neurons):
        #initialize a random matrix of weights of shape (inputs, neurons)
        self.weights = 0.1*np.random.randn(inputs, neurons)
        #initialize random vector of biases of shape (1, neurons)
        self.biases = np.zeros((1, neurons))

    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases



