import numpy as np
from layer import Layer_Dense
from ReLU import ReLU
from softmax import SoftMax
from categorical_cross_entropy import CategoricalCrossEntropyLoss
from loader import DataLoader
from nnfs.datasets import spiral_data

def main():

    layer1 = Layer_Dense(2, 64)
    relu_activation1 = ReLU()
    layer2 = Layer_Dense(64, 64)
    relu_activation2 = ReLU()
    layer3 = Layer_Dense(64, 3)
    softmax_activation = SoftMax()
    cce_loss = CategoricalCrossEntropyLoss()

    LR = 0.05 #learning rate
    epochs = 2000 #number of training iterations

    x, y = spiral_data(5000, 3)

    data_loader = DataLoader(batch_size=256, input=x, labels=y)

    loader = data_loader.get_data()

    sequence = [
        layer1,
        relu_activation1,
        layer2,
        relu_activation2,
        layer3,
        softmax_activation,
        cce_loss
    ]

    reversed_sequence = sequence[::-1]

    for epoch in range(epochs):

        loader = data_loader.get_data()
        epoch_loss = 0

        for batch_x, batch_y in loader:

            for index, layer in enumerate(sequence):

                inputs = batch_x if index == 0 else sequence[index - 1].output

                if index == len(sequence) - 1:
                    final = layer.forward(inputs, batch_y)
                else:
                    layer.forward(inputs)

            #predictions = np.argmax(softmax_activation.output, axis=1)
            #accuracy = np.mean(predictions == batch_y)
            #print("Accuracy:", accuracy)

            epoch_loss += final

            for index, layer in enumerate(reversed_sequence):

                if index == 0:
                    layer.backward()
                else:
                    layer.backward(reversed_sequence[index - 1].derivatives)

            #print("Layer 1:", np.linalg.norm(layer1.weights_derivatives))
            #print("Layer 2:", np.linalg.norm(layer2.weights_derivatives))
            #print("Layer 3:", np.linalg.norm(layer3.weights_derivatives))

            for layer in sequence:
                if hasattr(layer, "update"):
                    layer.update(LR)

        epoch_loss /= len(loader)

        print(f"Epoch: {epoch + 1}, Loss: {epoch_loss:.6f}")

main()