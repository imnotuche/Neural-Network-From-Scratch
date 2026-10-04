#this is the categorical cross entropy loss class

import numpy as np

class CategoricalCrossEntropyLoss:

    def calculate(self, output, y):
        #calculate individual losses into a list
        sample_losses = self.forward(output, y)
        #calculate the mean of those individual losses
        data_loss = np.mean(sample_losses)
        return data_loss

    def forward(self, y_pred, y_true):
        #y_pred are the predictions, y_true is the array 
        #specifying the index of the correct prediction
        samples = len(y_pred)
        #clip values to prevent overflow, invalid distribution
        #and invalid gradients
        y_pred_clipped = np.clip(y_pred, 1e-7, 1-1e-7)

        #if y_true is label encoded i.e [0, 1, 0, 2, 2] 
        #(each number is the index of the correct class)
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
        #if y_true is one hot encoded i.e [[1, 0, 0], [0, 1, 0]]
        #(each list contains a 1 for the correct class, 0 otherwise)
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(y_pred_clipped*y_true, axis=1)

        #calculate and return negative log
        negative_log_likelihood = -np.log(correct_confidences)
        return negative_log_likelihood