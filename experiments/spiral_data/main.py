import numpy as np
import numpy.typing as npt
from typing import Any, cast
from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
from utils.loader import DataLoader
from optimiser.adam_gd_optimizer import AdamGD
from utils.learning_rate_decay import LRDecay
from model.model import Model
from nnfs.datasets import spiral_data  # type: ignore[import-untyped]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

def main() -> None:

    #sequence of layers and activations
    layer1: Layer_Dense = Layer_Dense(2, 64)
    relu_activation1: ReLU = ReLU()
    layer2: Layer_Dense = Layer_Dense(64, 64)
    relu_activation2: ReLU = ReLU()
    layer3: Layer_Dense = Layer_Dense(64, 3)
    softmax_activation: SoftMax = SoftMax()
    cce_loss: CategoricalCrossEntropyLoss = CategoricalCrossEntropyLoss()

    LR: float = 0.01 #learning rate
    epochs: int = 200 #number of training iterations

    x: FloatArray
    y: IntArray
    x, y = cast(tuple[FloatArray, IntArray], spiral_data(5000, 3))#synthetic data

    #initialize dataloader class
    data_loader: DataLoader = DataLoader(batch_size=256, input=x, labels=y)

    #initialize decay class
    decay: LRDecay = LRDecay(lr = LR)

    sequence: list[Any] = [
        layer1,
        relu_activation1,
        layer2,
        relu_activation2,
        layer3,
        softmax_activation,
        cce_loss
    ]

    #optimiser that will update the trainable parameters
    optimizer: AdamGD = AdamGD(
        lr = LR,
        sequence = sequence,
        decay = decay
    )

    #initialise class that will save the model
    model: Model = Model()

    reversed_sequence: list[Any] = sequence[::-1]

    for epoch in range(epochs):

        #call the get data function that organises the data into batches
        #(i put it in the loop so it reshuffles the data at the beginning of a new iteration)
        loader = data_loader.get_data()

        epoch_loss: float = 0
        correct_predictions: int = 0
        total_samples: int = 0

        batch_x: FloatArray
        batch_y: IntArray

        #iterate through the batches
        for batch_x, batch_y in loader:

            final: float = 0.0

            #iterate through the squence of layers and activations (forward pass)
            for index, layer in enumerate(sequence):

                #pass the input if its the first layer else the output of the
                #previous layer
                inputs = batch_x if index == 0 else sequence[index - 1].output

                if index == len(sequence) - 1:
                    final = layer.forward(inputs, batch_y)
                else:
                    layer.forward(inputs)

            #accumulate loss per batch
            epoch_loss += final

            predictions: npt.NDArray[np.intp] = np.argmax(softmax_activation.output, axis=1)
            correct_predictions += int(np.count_nonzero(predictions == batch_y))
            total_samples += len(batch_y)

            #iterate through the squence of layers and activations in reverse(backward pass)
            for index, layer in enumerate(reversed_sequence):

                if index == 0:
                    layer.backward() #Loss calculation layer
                else:
                    layer.backward(reversed_sequence[index - 1].derivatives)

            #calculates and updates parameters
            optimizer.update()

        #get the average loss of the full data (loader length is the number of batches)
        epoch_loss /= len(loader)

        #calculate accuracy
        accuracy = correct_predictions / total_samples
        print(f"Accuracy: {accuracy * 100:.2f}%")

        print(f"Epoch: {epoch + 1}, Loss: {epoch_loss:.6f}")

    #save the models weights and biases and the layer structure
    model.save(sequence = sequence, model_name = "saved_models/spiral_data/model")

main()