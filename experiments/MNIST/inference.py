from model.model import Model
import numpy as np
import gzip


data_parent_path = "experiments/MNIST/data"

#open the file containing the image matrix (test)
with gzip.open(f"{data_parent_path}/t10k-images-idx3-ubyte.gz", "rb") as f:
    data = np.frombuffer(f.read(), dtype=np.uint8)
#load the image matrices, reshape to a vector and normailze to [0, 1]
images = data[16:].reshape(-1, 28, 28)
x_test = images.reshape(-1, 784).astype(np.float32) / 255.0
#open the file containing the labels for the images
with gzip.open(f"{data_parent_path}/t10k-labels-idx1-ubyte.gz", "rb") as f:
    data = np.frombuffer(f.read(), dtype=np.uint8)

y_test = data[8:]

# Load trained model
model = Model()
model.load("saved_models/MNIST/model.npz")

# Inference
predictions = model.predict(x_test)

# Predicted classes
predicted_classes = np.argmax(predictions, axis=1)

# Accuracy against the test labels
accuracy = np.mean(predicted_classes == y_test)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
