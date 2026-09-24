#this is the softmax activation 
#function class

import numpy as np

class SoftMax:

    def forward(self, inputs):
        #subtract the largest number per matrix row (features) 
        #from each number in that  row making the highest number 0,
        #exponentiate them and keeep the outputs in the same 
        #dimensions as their inputs
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        #normalise to (0, 1)
        probabilities = exp_values/np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities