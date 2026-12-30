from nnfs.datasets import spiral_data  # type: ignore[import-untyped]
from model.model import Model
import numpy as np
import numpy.typing as npt
from typing import cast

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

# Generate unseen data
x_test: FloatArray
y_test: IntArray
x_test, y_test = cast(tuple[FloatArray, IntArray], spiral_data(25000, 3))

# Load trained model
model: Model = Model()
model.load("saved_models/spiral_data/model.npz")

# Inference
predictions = model.predict(x_test)

# Predicted classes
predicted_classes = np.argmax(predictions, axis=1)

# Accuracy against the test labels
correct_predictions: int = int(np.count_nonzero(predicted_classes == y_test))
accuracy: float = correct_predictions / len(y_test)

print(f"Test Accuracy: {accuracy * 100:.2f}%")