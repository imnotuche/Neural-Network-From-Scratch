#this is the categorical cross entropy loss class

import numpy as np
import numpy.typing as npt

class CategoricalCrossEntropyLoss:

    #declare the types of the attributes set in forward and backward
    inputs: npt.NDArray[np.float64]
    targets: npt.NDArray[np.int_]
    derivatives: npt.NDArray[np.float64]

    def forward(
        self, 
        y_pred: npt.NDArray[np.float64], 
        y_true: npt.NDArray[np.int_] | npt.NDArray[np.float64] #integer labels or one hot
    ) -> np.float64: #the loss is returned as a single float

        #y_pred are the predictions, y_true is the array 
        #specifying the index of the correct prediction
        samples: int = len(y_pred)
        #clip values to prevent overflow, invalid distribution
        #and invalid gradients
        y_pred_clipped: npt.NDArray[np.float64] = np.clip(y_pred, 1e-7, 1-1e-7)
        self.inputs = y_pred_clipped

        #declare the type once since both branches assign it
        correct_confidences: npt.NDArray[np.float64]

        #if y_true is label encoded i.e [0, 1, 0, 2, 2] 
        #(each number is the index of the correct class)
        if y_true.ndim == 1:
            #store the targets as integers so they can be used as indices
            self.targets = y_true.astype(np.int_)
            correct_confidences = y_pred_clipped[np.arange(samples), self.targets]
        #if y_true is one hot encoded i.e [[1, 0, 0], [0, 1, 0]]
        #(each list contains a 1 for the correct class, 0 otherwise)
        elif y_true.ndim == 2:
            #convert one hot to class indices for the backward pass
            self.targets = np.argmax(y_true, axis=1)
            correct_confidences = np.sum(y_pred_clipped*y_true, axis=1)
        #reject any other shape
        else:
            raise ValueError(f"y_true must be 1D or 2D, got {y_true.ndim}D")

        #calculate and return negative log of the predictions in a list
        negative_log_likelihood: npt.NDArray[np.float64] = -np.log(correct_confidences)

        #calculate the mean of those individual losses in the list
        data_loss: np.float64 = np.float64(np.mean(negative_log_likelihood))
        return data_loss

    def backward(self) -> None:
        #array to hold the derivatives of the loss with respect to the softmax probabilities
        #(starts as all zeros with the same shape as the inputs)
        self.derivatives = np.zeros_like(self.inputs)

        #iterate through number of samples
        for index, target in enumerate(self.targets):
            #calculate the derivative of the loss with respect to the inputs
            #only the correct class is non-zero, so no loop over classes is needed
            self.derivatives[index, target] = -1 / (len(self.targets) * self.inputs[index, target])