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

    def backward(self, derivatives):
        #array to hold the derivatives of the loss with respect to the softmax inputs
        self.derivatives = []

        #array to hold the jacobian matrix for each sample
        jacobian_matrix = []

        #iterate through each sample in the softmax output
        for sample in self.output:
            jacobian = []#array to hold the jacobian matrix for each sample

            #iterate through each class in the sample
            for i in range(len(sample)):
                #array to hold the derivatives of probabilities with respect 
                #to the softmax inputs for each class in the sample
                row = []

                #compare each class in the sample to every other class in the sample
                for j in range(len(sample)):

                    if i == j:
                        #apply the derivative of the softmax function for the correct class
                        row.append(sample[i] * (1 - sample[i]))
                    else:
                        #apply the derivative of the softmax function for the incorrect classes
                        row.append(-sample[i] * sample[j])

                jacobian.append(row)

            jacobian_matrix.append(jacobian)

        jacobian_matrix = np.array(jacobian_matrix)

        #apply chain rule
        self.derivatives = np.dot(jacobian_matrix.T, derivatives)
                        

            
