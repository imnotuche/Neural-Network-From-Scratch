#this is the layer class

import numpy as np

class Layer_Dense:
    #inputs: number of inputs/previous neurons
    #neurons: number of resulting neurons
    def __init__(self, inputs, neurons):

        #initialize a random matrix of weights of shape (inputs, neurons)
        self.weights = 0.1*np.random.randn(inputs, neurons) * np.sqrt(2 / inputs)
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

    def update(self, learning_rate):
        #update the weights and biases using the calculated derivatives and learning rate
        self.weights -= learning_rate * self.weights_derivatives
        self.biases -= learning_rate * self.biases_derivatives
