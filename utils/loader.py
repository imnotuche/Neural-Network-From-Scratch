import numpy as np

class DataLoader:

    #batch_size: number of samples per batch
    #input: data inputs
    #labels: true class labels of each sample
    #shuffle: choose to shuffle sample order
    def __init__(self, batch_size, input, labels, shuffle = True):
        self._batch_size = batch_size
        self._input = input
        self._labels = labels
        self._shuffle = shuffle

    def get_data(self, sample_number=None):
        #sample_number: how much samples of the input should the loader serve in total

        #if not specified, set sample number to the length of the data input array
        sample_number = len(self._input) if sample_number is None else sample_number

        #calculate the number of iterations needed to 
        #serve the specified number of samples in batches
        iterations = int(sample_number / self._batch_size)
        #add an extra iteration if theres an extra batch of samples 
        #that doesn't fill a full batch
        iterations += 1 if sample_number % self._batch_size > 0 else 0

        #create an array of sequential indices the length of the input data array, 
        #to be used for shuffling the data
        indices = np.arange(len(self._input))

        #shuffle the indices if the shuffle parameter is set to True
        if self._shuffle:
            np.random.shuffle(indices)

        #use the shuffled indices to shuffle the input data and labels
        x = self._input[indices]
        y = self._labels[indices]


        batch = []#array to hold the batches of data to be served
        last_index = 0

        #add the batches of data to the batch array 
        #until the specified number of samples has been served
        while iterations > 0:
            batch.append((
                x[last_index:last_index + self._batch_size],#inputs
                y[last_index:last_index + self._batch_size]#labels
            ))

            iterations -= 1
            last_index += self._batch_size #update the last index to the start of the next batch

        return batch