from nnfs.datasets import spiral_data
from model.model import Model
import numpy as np

# Generate unseen data
x_test, y_test = spiral_data(25000, 3)

# Load trained model
model = Model()
model.load("saved_models/spiral_data/model.npz")

# Inference
predictions = model.predict(x_test)

# Predicted classes
predicted_classes = np.argmax(predictions, axis=1)

# Accuracy against the test labels
accuracy = np.mean(predicted_classes == y_test)

print(f"Test Accuracy: {accuracy * 100:.2f}%")