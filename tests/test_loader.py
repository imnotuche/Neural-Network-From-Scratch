import numpy as np
import pytest

from utils.loader import DataLoader


@pytest.fixture
def dataset(): #return a test dataset
    x = np.arange(20).reshape(10, 2)
    y = np.arange(10)

    return x, y

#verify that the class splits the dataset into the correct number of batches
def test_batch_count(dataset : tuple[np.ndarray, np.ndarray]):
    x, y = dataset

    loader = DataLoader(3, x, y, shuffle=False)
    batches = loader.get_data()

    assert len(batches) == 4

#verify that the batch outputs have the right amount of data
def test_batch_shapes(dataset : tuple[np.ndarray, np.ndarray]):
    x, y = dataset

    loader = DataLoader(3, x, y, shuffle=False)
    batches = loader.get_data()

    assert [len(batch[0]) for batch in batches] == [3, 3, 3, 1]

#this checks that the shuffle in the class dosent separate data from their
#corresponding labels
def test_input_label_alignment(dataset : tuple[np.ndarray, np.ndarray]):
    x, y = dataset

    loader = DataLoader(3, x, y)
    batches = loader.get_data()

    for batch_x, batch_y in batches:
        for sample, label in zip(batch_x, batch_y):
            #dataset was built so the first value in each input is twicen that of its
            #label so we just check that its value/2 equals the label
            assert sample[0] // 2 == label 

#verify that the loader outputs batches that follow the original order
#of the dataset when shuffle is set to false
def test_shuffle_disabled(dataset : tuple[np.ndarray, np.ndarray]):
    x, y = dataset

    loader = DataLoader(3, x, y, shuffle=False)
    batches = loader.get_data()

    reconstructed_x = np.concatenate([b[0] for b in batches]) #concatenate all batch inputs
    reconstructed_y = np.concatenate([b[1] for b in batches]) #concatenate all batch labels

    #check that they still follow the same order as the original
    np.testing.assert_array_equal(reconstructed_x, x) 
    np.testing.assert_array_equal(reconstructed_y, y)

#verify that the number of inputs fetched by the get_data method corresponds to the 
#number of samples specified
def test_sample_number(dataset : tuple[np.ndarray, np.ndarray]):
    x, y = dataset

    loader = DataLoader(3, x, y, shuffle=False)
    batches = loader.get_data(sample_number=5)

    #sum the lengths of all the batches
    assert sum(len(b[0]) for b in batches) == 5

#check that an invalid batch size raises a value error
def test_invalid_batch_size(dataset : tuple[np.ndarray, np.ndarray]):
    x, y = dataset

    with pytest.raises(ValueError):
        DataLoader(0, x, y)