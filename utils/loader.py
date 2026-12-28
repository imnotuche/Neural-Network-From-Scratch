import numpy as np

class DataLoader:

    def __init__(
        self, 
        batch_size : int, #number of samples per batch
        input : np.ndarray, #data inputs
        labels : np.ndarray, #true class labels of each sample
        shuffle : bool = True #choose to shuffle sample order
    ):

        if batch_size < 1:
            raise ValueError(f"batch_size is {batch_size} (< 1)")

        if len(input) != len(labels):
            raise ValueError("input and labels must have the same length")

        self._batch_size = batch_size
        self._input = input
        self._labels = labels
        self._shuffle = shuffle

    def get_data (
        self, 
        sample_number : int = 0 #how much samples of the input should the loader serve in total
    ) -> list[tuple[np.ndarray, np.ndarray]] : 
    
        #if not specified, set sample number to the length of the data input array
        sample_number = len(self._input) if sample_number == 0 else sample_number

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

        #array to hold the batches of data to be served
        batch : list[tuple[np.ndarray, np.ndarray]] = []
        last_index = 0

        #add the batches of data to the batch array 
        #until the specified number of samples has been served
        while iterations > 0:
            #calculate the index to stop at
            end_index = min(last_index + self._batch_size, sample_number)
            
            batch.append((
                x[last_index:end_index],#inputs
                y[last_index:end_index]#labels
            ))

            iterations -= 1
            last_index += self._batch_size #update the last index to the start of the next batch

        return batch