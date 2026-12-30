from collections.abc import Sequence
from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
import numpy as np
import numpy.typing as npt
import os

#type for layers and activations used in inference
type LayerInferenceSequenceObject = (
    Layer_Dense |
    ReLU |
    SoftMax
)

#type for layers, activations and loss
type LayerSequenceObject = (
    LayerInferenceSequenceObject |
    CategoricalCrossEntropyLoss
)

class Model():

    def __init__(self) -> None:
        self._sequence: list[LayerSequenceObject] = [] #array to hold sequence of layers
        self._inference_sequence: list[LayerInferenceSequenceObject] = [] #array to hold inference-compatible layers
        self._layers: dict[str, str] = {} #dictionary to hold each layer with its position in the network

        #dictionary to hold learnable parameters (weights and biases)
        #with its position in the network
        self._parameters: dict[str, npt.NDArray[np.float64]] = {}

    #function to find a unique pathname for the saved model
    @staticmethod
    def _get_unique_path(path: str) -> str:
        count: int = 1
        base, extension = os.path.splitext(path) #split name and extension

        #keep on incrementing and adding numbers to the pathname until theres a unique name
        while os.path.exists(path):
            path = f"{base}_{count}{extension}"
            count += 1

        return path

    #function to save the models parameters, layer types and parameters
    def save(
        self,
        sequence: Sequence[LayerSequenceObject],
        model_name: str = "model",
        overwrite: bool = False
    ) -> None:

        self._sequence = list(sequence)
        self._inference_sequence = []
        self._layers.clear()
        self._parameters.clear()

        #iterate through number of layers
        for index, layer in enumerate(self._sequence):

            #save the parameters of the weights and biases
            if isinstance(layer, Layer_Dense):
                self._parameters[f"weights{index}"] = layer.weights
                self._parameters[f"biases{index}"] = layer.biases
                self._inference_sequence.append(layer)

            elif isinstance(layer, (ReLU, SoftMax)):
                self._inference_sequence.append(layer)

            #save the name of the layer itself
            self._layers[f"layer{index}"] = type(layer).__name__

        #normalize extension
        model_name = model_name if model_name.endswith(".npz") else model_name + ".npz"

        #get a unique pathname for the model
        model_name = self._get_unique_path(model_name) if overwrite is False else model_name

        #create directory if it dosent exist
        directory: str = os.path.dirname(model_name)
        if directory:
            os.makedirs(directory, exist_ok=True)

        #save the parameters and the layer configurations
        np.savez(
            model_name,
            layers=np.array(list(self._layers.items())),
            **self._parameters  # type: ignore[arg-type]
        )

    #this function loads the model
    def load(
        self,
        model: str #model path
    ) -> None:

        sequence: list[LayerSequenceObject] = []
        inference_sequence: list[LayerInferenceSequenceObject] = []
        layer: LayerInferenceSequenceObject

        #load the model from path
        with np.load(model) as data:

            #layer configuration (convert numpy strings to python strings)
            layers: dict[str, str] = {
                str(key): str(value) for key, value in data["layers"]
            }

            for key, layer_name in layers.items():

                if layer_name == "Layer_Dense":
                    index: int = int(key.replace("layer", "")) #get the index from the dictionary key

                    #get the weights and biases of the particular layer by index
                    weights: npt.NDArray[np.float64] = data[f"weights{index}"]
                    biases: npt.NDArray[np.float64] = data[f"biases{index}"]

                    #initialize the layer object
                    layer = Layer_Dense(
                        weights.shape[0],
                        weights.shape[1]
                    )

                    #load the parameters into the object variables
                    layer.weights = weights
                    layer.biases = biases

                    sequence.append(layer)
                    inference_sequence.append(layer)

                #initialize relu objects for relu layers
                elif layer_name == "ReLU":
                    layer = ReLU()
                    sequence.append(layer)
                    inference_sequence.append(layer)

                #initialize softmax objects for softmax layers
                elif layer_name == "SoftMax":
                    layer = SoftMax()
                    sequence.append(layer)
                    inference_sequence.append(layer)

                #the loss object is not needed for inference
                elif layer_name == "CategoricalCrossEntropyLoss":
                    continue

                else:
                    raise ValueError(f"Unsupported layer type: {layer_name}")

        self._layers = layers
        self._sequence = sequence
        self._inference_sequence = inference_sequence

    #this function runs inference with the loaded parameters
    def predict(
        self,
        inputs: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:

        if not self._inference_sequence:
            raise ValueError("The model has no inference layers.")

        output: npt.NDArray[np.float64] = inputs

        #iterate through the inference layer sequence
        for layer in self._inference_sequence:

            #forward pass
            layer.forward(output)
            output = layer.output

        #return the output of the final inference layer
        return output