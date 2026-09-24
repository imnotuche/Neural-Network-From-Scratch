#this is the ReLU activation function class

import numpy as np

class ReLU:
    
    def forward (self, inputs):
        self.outputs = np.max(0, inputs)