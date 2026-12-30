import gzip

import numpy as np
import numpy.typing as npt

from model.model import Model

data_parent_path: str = "experiments/MNIST/data"


def main() -> None:

    data: npt.NDArray[np.uint8]

    #open the file containing the image matrix (test)
    with gzip.open(f"{data_parent_path}/t10k-images-idx3-ubyte.gz", "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    #load the image matrices, reshape to a vector and normalize to [0, 1]
    images: npt.NDArray[np.uint8] = data[16:].reshape(-1, 28, 28)
    x_test: npt.NDArray[np.float64] = images.reshape(-1, 784).astype(np.float64) / 255

    #open the file containing the labels for the images
    with gzip.open(f"{data_parent_path}/t10k-labels-idx1-ubyte.gz", "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    y_test: npt.NDArray[np.int_] = data[8:].astype(np.int_)

    #load the trained model
    model = Model()
    model.load("saved_models/MNIST/model.npz")

    #run inference, the output is one row of class probabilities per image
    predictions: npt.NDArray[np.float64] = model.predict(x_test)

    #the predicted class is the one with the highest probability
    predicted_classes: npt.NDArray[np.intp] = np.argmax(predictions, axis=1)

    #accuracy against the test labels
    correct_predictions: int = int(np.count_nonzero(predicted_classes == y_test))
    accuracy: float = correct_predictions / len(y_test)

    print(f"Test Accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()