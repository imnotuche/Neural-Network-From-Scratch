
from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
import numpy as np
import os

class Model():
    def __init__(self):
        self._sequence = [] #array to hold sequence of layers
        self._layers = {} #dictionary to hold each layer with its position in the network
        #dictionary to hold learnable parameters (weights and biases) 
        #with its position in the network
        self._parameters = {} 

    #function to find a unique pathname for the saved model
    @staticmethod
    def _get_unique_path(path):
        count = 1
        base, extension = os.path.splitext(path) #split name and extension

        #keep on incrementing and adding numbers to the pathname until theres a unique name
        while os.path.exists(path):
            path = f"{base}_{count}{extension}"
            count += 1

        return path

    #function to save the models parameters, layer types and parameters
    def save(self, sequence, model_name="model"):

        self._sequence = sequence

        #iterate through number of layers
        for index, layer in enumerate(self._sequence):
            #save the parameters of the weights and biases
            if hasattr(layer, "update"):#only layers with trainable parameters have an update function
                self._parameters[f"weights{index}"] = layer.weights
                self._parameters[f"biases{index}"] = layer.biases

            #save the name of the layer itself
            self._layers[f"layer{index}"] = type(layer).__name__

        #get a unique pathname for the model
        model_name = self._get_unique_path(model_name + ".npz")

        #create directory if it dosent exist
        os.makedirs(os.path.dirname(model_name), exist_ok=True)

        #save the parameters and the layer configurations
        np.savez(
            model_name,
            layers=np.array(list(self._layers.items())),
            **self._parameters
        )

    #this function loads the model
    def load(self, model):

        data = np.load(model)#load the model from path

        self._layers = dict(data["layers"])#layer configuration

        sequence = []#array to hold the layer objects in order

        for key, layer_name in self._layers.items():
            
            if layer_name == "Layer_Dense":
                index = int(key.replace("layer", ""))#get the index from the dictionary key

                #get the weights and biases of the particular layer by index
                weights = data[f"weights{index}"]
                biases = data[f"biases{index}"]

                #initialize the layer object
                layer = Layer_Dense(
                    weights.shape[0],
                    weights.shape[1]
                )

                #load the parameters into the object variables
                layer.weights = weights
                layer.biases = biases

            #initialize relu objects for relu layers
            elif layer_name == "ReLU":
                layer = ReLU()

            #initialize softmax objects for softmax layers
            elif layer_name == "SoftMax":
                layer = SoftMax()

            #append the layer to the sequence array
            sequence.append(layer)

        self._sequence = sequence

        data.close()

    #this function runs inference with the loaded parameters
    def predict(self, inputs):

        #iterate through the layer sequence
        for index, layer in enumerate(self._sequence):
            #pass input if its the first layer else pass the output of the previous layer
            layer_input = inputs if index == 0 else self._sequence[index - 1].output
            #forward pass
            layer.forward(layer_input)
        #return the softmax outputs (output of the second to last layer)
        return self._sequence[-2].output

