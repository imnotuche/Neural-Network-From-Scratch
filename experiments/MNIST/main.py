import gzip

import numpy as np
import numpy.typing as npt

from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
from utils.loader import DataLoader
from optimiser.adam_gd_optimizer import AdamGD
from utils.learning_rate_decay import LRDecay
from model.model import Model

#every layer/activation that takes a single input in forward()
Layer = Layer_Dense | ReLU | SoftMax

data_parent_path: str = "experiments/MNIST/data"


def main() -> None:

    #sequence of layers and activations
    layer1 = Layer_Dense(784, 128)
    relu_activation1 = ReLU()
    layer2 = Layer_Dense(128, 128)
    relu_activation2 = ReLU()
    layer3 = Layer_Dense(128, 10)
    softmax_activation = SoftMax()
    cce_loss = CategoricalCrossEntropyLoss()

    LR: float = 0.001 #learning rate
    epochs: int = 10 #number of passes over the training data

    data: npt.NDArray[np.uint8]

    #open the file containing the image matrix (train)
    with gzip.open(f"{data_parent_path}/train-images-idx3-ubyte.gz", "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    #load the image matrices, reshape to a vector and normalize to [0, 1]
    images: npt.NDArray[np.uint8] = data[16:].reshape(-1, 28, 28)
    x: npt.NDArray[np.float64] = images.reshape(-1, 784).astype(np.float64) / 255

    #open the file containing the labels for the images
    with gzip.open(f"{data_parent_path}/train-labels-idx1-ubyte.gz", "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    y: npt.NDArray[np.int_] = data[8:].astype(np.int_)

    #initialize dataloader class
    data_loader = DataLoader(batch_size=256, input=x, labels=y)

    #initialize decay class
    decay = LRDecay(lr=LR, rate=0.0001)

    #the loss stays in the sequence because the other classes expect it there
    sequence: list[Layer | CategoricalCrossEntropyLoss] = [
        layer1,
        relu_activation1,
        layer2,
        relu_activation2,
        layer3,
        softmax_activation,
        cce_loss
    ]

    #optimiser that will update the trainable parameters
    optimizer = AdamGD(
        lr=LR,
        sequence=sequence,
        decay=decay
    )

    #initialise class that will save the model
    model = Model()

    reversed_sequence: list[Layer | CategoricalCrossEntropyLoss] = sequence[::-1]

    for epoch in range(epochs):

        #call the get data function that organises the data into batches
        #(i put it in the loop so it reshuffles the data at the beginning of a new iteration)
        loader = data_loader.get_data()

        epoch_loss: float = 0.0
        correct_predictions: int = 0
        total_samples: int = 0

        #declare the batch types, the loader doesn't provide them
        batch_x: npt.NDArray[np.float64]
        batch_y: npt.NDArray[np.int_]

        #iterate through the batches
        for batch_x, batch_y in loader:

            #iterate through the sequence of layers and activations (forward pass)
            inputs: npt.NDArray[np.float64] = batch_x
            for layer in sequence:
                #the loss takes the labels as well, so it is called differently
                if isinstance(layer, CategoricalCrossEntropyLoss):
                    #accumulate loss per batch
                    batch_loss: np.float64 = layer.forward(softmax_activation.output, batch_y)
                    epoch_loss += float(batch_loss)
                else:
                    layer.forward(inputs)
                    inputs = layer.output

            predictions: npt.NDArray[np.intp] = np.argmax(softmax_activation.output, axis=1)
            correct_predictions += int(np.count_nonzero(predictions == batch_y))
            total_samples += len(batch_y)

            #iterate through the sequence in reverse (backward pass)
            for index, layer in enumerate(reversed_sequence):
                if isinstance(layer, CategoricalCrossEntropyLoss):
                    layer.backward() #Loss calculation layer
                else:
                    #index 0 is the loss, so index - 1 is always the step before
                    layer.backward(reversed_sequence[index - 1].derivatives)

            #calculates and updates parameters
            optimizer.update()

        #get the average loss of the full data (loader length is the number of batches)
        epoch_loss /= len(loader)

        #calculate accuracy
        accuracy: float = correct_predictions / total_samples
        print(f"Accuracy: {accuracy * 100:.2f}%")

        print(f"Epoch: {epoch + 1}, Loss: {epoch_loss:.6f}")

    #save the models weights and biases and the layer structure
    model.save(sequence=sequence, model_name="saved_models/MNIST/model")


if __name__ == "__main__":
    main()