import numpy as np
from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
from utils.loader import DataLoader
from optimiser.adam_gd_optimizer import AdamGD
from utils.learning_rate_decay import LRDecay
from model.model import Model
from nnfs.datasets import spiral_data

def main():

    #sequence of layers and activations
    layer1 = Layer_Dense(2, 64)
    relu_activation1 = ReLU()
    layer2 = Layer_Dense(64, 64)
    relu_activation2 = ReLU()
    layer3 = Layer_Dense(64, 3)
    softmax_activation = SoftMax()
    cce_loss = CategoricalCrossEntropyLoss()

    LR = 0.01 #learning rate
    epochs = 50 #number of training iterations

    x, y = spiral_data(5000, 3)#synthetic data

    #initialize dataloader class
    data_loader = DataLoader(batch_size=256, input=x, labels=y)

    #initialize decay class
    decay = LRDecay(lr = LR)

    sequence = [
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
        lr = LR,
        sequence = sequence,
        decay = decay
    )

    #initialise class that will save the model
    model = Model()

    reversed_sequence = sequence[::-1]

    for epoch in range(epochs):

        #call the get data function that organises the data into batches
        #(i put it in the loop so it reshuffles the data at the beginning of a new iteration)
        loader = data_loader.get_data()

        epoch_loss = 0
        correct_predictions = 0
        total_samples = 0

        #iterate through the batches
        for batch_x, batch_y in loader:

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

            predictions = np.argmax(softmax_activation.output, axis=1)
            correct_predictions += np.sum(predictions == batch_y)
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
    model.save(sequence = sequence, model_name = "saved_models/spiral_data/model.npz")

main()