import numpy as np

class AdamGD:

    #lr: learning rate
    #sequence: array holding the order of layers and activations of the neural network
    #beta1: exponential decay rate for first moment
    #beta2: exponential decay rate for second moment
    #decay: independent learning rate decay class
    def __init__(self, lr, sequence, beta1=0.9, beta2=0.999, decay=None):
        self._learning_rate = lr
        self._sequence = sequence
        self._beta1 = beta1
        self._beta2 = beta2
        self._decay = decay

        #array to hold the weighted average of derivatives of the weights of all layers
        self._w_moment1_weighted_derivatives = [] 
        #array to hold the weighted average of derivatives of the biases of all layers
        self._b_moment1_weighted_derivatives = [] 
        #array to hold the weighted average of squared derivatives of the weights of all layers
        self._w_moment2_weighted_derivatives = []
        #array to hold the weighted average of squared derivatives of the biases of all layers
        self._b_moment2_weighted_derivatives = []

    def update(self):

        #array to store only those layer objects with updatable parameters (weights and biases)
        layers = []

        self._learning_rate = self._decay.forward() if self._decay else self._learning_rate

        #filter only those layer objects with updatable parameters (weights and biases)
        for layer in self._sequence:
            if hasattr(layer, "update"): #I wrote an update function to only those type of layers
                layers.append(layer)

        #iterate through those layer objects with updatable parameters (weights and biases)
        for index, layer in enumerate(layers):

            #check if all the weighted derivatives have been calculated for each layer
            #(if it is layers and self._w_moment1_weighted_derivatives will be of equal length)
            if len(layers) > len(self._w_moment1_weighted_derivatives):
                #just append the derivatives since the first 
                # element of the weighted avarage is the first derivative itself
                self._w_moment1_weighted_derivatives.append(
                    layer.weights_derivatives.copy() #create a copy so a change to the value does not affect what we store
                )
                self._b_moment1_weighted_derivatives.append(
                    layer.biases_derivatives.copy()
                )

                self._w_moment2_weighted_derivatives.append(
                    (layer.weights_derivatives ** 2).copy()
                )
                self._b_moment2_weighted_derivatives.append(
                    (layer.biases_derivatives ** 2).copy()
                )

                continue #skip to next iteration right after

            #calculate the first moment (exponential weighted average) of the weights gradient
            weights_moment1 = (
                self._beta1 * self._w_moment1_weighted_derivatives[index]
                + (1 - self._beta1) * layer.weights_derivatives
            )

            #calculate the first moment (exponential weighted average) of the bias gradient
            bias_moment1 = (
                self._beta1 * self._b_moment1_weighted_derivatives[index]
                + (1 - self._beta1) * layer.biases_derivatives
            )

            #calculate the second moment (exponential weighted average) of the squared weights gradient
            weights_moment2 = (
                self._beta2 * self._w_moment2_weighted_derivatives[index]
                + (1 - self._beta2) * (layer.weights_derivatives ** 2)
            )

            #calculate the second moment (exponential weighted average) of the squared bias gradient
            bias_moment2 = (
                self._beta2 * self._b_moment2_weighted_derivatives[index]
                + (1 - self._beta2) * (layer.biases_derivatives ** 2)
            )

            #update all the moments after all weights are calculated
            self._w_moment1_weighted_derivatives[index] = weights_moment1
            self._b_moment1_weighted_derivatives[index] = bias_moment1

            self._w_moment2_weighted_derivatives[index] = weights_moment2
            self._b_moment2_weighted_derivatives[index] = bias_moment2

            #calculate the updates
            weight_update = (
                self._learning_rate
                * weights_moment1
                / (np.sqrt(weights_moment2) + 1e-8)
            )

            bias_update = (
                self._learning_rate
                * bias_moment1
                / (np.sqrt(bias_moment2) + 1e-8)
            )

            #update the parameters
            layer.update(weight_update, bias_update)