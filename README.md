# Neural Network From Scratch

`Neural-Network-From-Scratch` is an educational deep-learning project that implements the core mechanics of feed-forward neural networks using Python and NumPy. The project manually implements dense layers, activations, loss, backpropagation, optimization, data batching, and model persistence instead of relying on a framework such as PyTorch or TensorFlow.

This is an ongoing learning and engineering project. It is designed to make the relationship between vectorized operations, gradients, parameter updates, and training behavior explicit. NumPy is used for array operations, while the `nnfs` package is used to generate the spiral dataset and initialize reproducible notebook examples.

## Features and Implementations

| Component | Implementation | Responsibility |
|---|---|---|
| Dense layer | `layers/layer.py` — `Layer_Dense` | Computes \(Z = XW + b\), caches inputs, calculates weight/bias/input gradients, and applies parameter updates. |
| ReLU | `layers/ReLU.py` — `ReLU` | Applies element-wise `max(0, x)` and masks upstream gradients for negative or zero inputs. |
| Softmax | `layers/softmax.py` — `SoftMax` | Converts each row of logits into a stable class-probability distribution. |
| Categorical cross-entropy | `losses/categorical_cross_entropy.py` — `CategoricalCrossEntropyLoss` | Computes mean negative log-likelihood for integer or one-hot targets and exposes a gradient array. |
| Adam-style optimizer | `optimiser/adam_gd_optimizer.py` — `AdamGD` | Maintains first and second moments of weight and bias gradients and performs moment-based updates. |
| Learning-rate decay | `utils/learning_rate_decay.py` — `LRDecay` | Applies inverse learning-rate decay during optimizer updates. |
| Data batching | `utils/loader.py` — `DataLoader` | Optionally shuffles data and yields `(inputs, labels)` batches. |
| Model persistence | `model/model.py` — `Model` | Saves NumPy parameters and layer names, reconstructs supported layers, and performs inference. |

The project does not currently include convolutional layers, recurrent layers, dropout, normalization layers, generic regularization, an automated training abstraction, or a standalone gradient-descent optimizer.

## Repository Architecture

The network is a manually assembled sequence of layer and activation objects. A typical training sequence is:

```text
Dense -> ReLU -> Dense -> ReLU -> Dense -> SoftMax -> CCE Loss
```

The experiment loop controls the training process directly:

1. `DataLoader` creates shuffled, fixed-size batches.
2. Each object in the sequence performs a forward pass.
3. `CategoricalCrossEntropyLoss.forward(...)` calculates the mean batch loss.
4. Predictions are derived with `argmax` for batch accuracy reporting.
5. The sequence is reversed, and each object's backward pass receives the gradient from the next object toward the input.
6. `AdamGD.update()` collects and applies optimized weight and bias derivatives.
7. Dense parameters are updated after the gradient chain reaches the first trainable layer.

```mermaid
flowchart LR
    D[Input batch X] --> L1[Dense]
    L1 --> R1[ReLU]
    R1 --> L2[Dense]
    L2 --> R2[ReLU]
    R2 --> L3[Dense]
    L3 --> S[SoftMax]
    S --> CCE[Categorical cross-entropy]
    CCE -->|Loss derivative| S
    S -->|Gradient| L3
    L3 -->|Gradient| R2
    R2 -->|Gradient| L2
    L2 -->|Gradient| R1
    R1 -->|Gradient| L1
    L1 -->|AdamGD update| P[Weights and biases]
```

Trainable dense layers communicate through `.output`, `.derivatives`, `.weights_derivatives`, `.biases_derivatives`, and `.update(...)`. Activation objects derive their local gradients and pass an upstream gradient back through `.derivatives`.

## Mathematical Foundations

### Dense transformation

For a batch \(X \in \mathbb{R}^{m \times n}\), weights \(W \in \mathbb{R}^{n \times p}\), and biases \(b \in \mathbb{R}^{1 \times p}\):

\[
Z = XW + b
\]

The dense backward pass computes:

\[
\frac{\partial L}{\partial W} = X^T \frac{\partial L}{\partial Z},
\qquad
\frac{\partial L}{\partial b} = \sum_{i=1}^{m} \frac{\partial L}{\partial Z_i},
\qquad
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z}W^T
\]

Dense weights are initialized with He initialization:

\[
W \sim \mathcal{N}(0,1)\sqrt{\frac{2}{n_{\text{inputs}}}}
\]

Biases start as zeros.

### ReLU

\[
f(z)=\max(0,z)
\]

The implementation uses a derivative of `0` for \(z \leq 0\) and `1` for \(z > 0\). The upstream gradient is multiplied element-wise by this mask.

### Softmax

For row \(i\), logits are shifted by their maximum to improve numerical stability:

\[
\tilde{z}_{ik}=z_{ik}-\max_j z_{ij},
\qquad
p_{ik}=\frac{\exp(\tilde{z}_{ik})}{\sum_j \exp(\tilde{z}_{ij})}
\]

The implementation computes the full Jacobian for each sample during backpropagation:

\[
\frac{\partial p_i}{\partial z_j} =
\begin{cases}
p_i(1-p_i), & i=j \\
-p_i p_j, & i\neq j
\end{cases}
\]

This Jacobian is implemented intentionally as a learning-focused derivation of the softmax backward path. It makes the interaction between probabilities and class gradients explicit instead of replacing the matrix calculation with the commonly simplified combined softmax/categorical-cross-entropy formula.

### Categorical cross-entropy

Predicted probabilities are clipped to \([10^{-7},1-10^{-7}]\). For integer class labels:

\[
L=-\frac{1}{m}\sum_{i=1}^{m}\log(p_{i,y_i})
\]

For one-hot labels, the implementation sums the target-weighted clipped probabilities across each row before applying the negative logarithm.

The backward implementation applies a per-sample derivative with respect to the probability matrix. The experiments use integer labels.

## Optimizers

### Adam-style optimizer

`AdamGD` maintains separate first and second moment arrays for the weights and biases of each dense layer.

The moments are:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\]

The implementation applies bias correction to the accumulated moments:

\[
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
\]

The parameter update is:

\[
\theta_t=\theta_{t-1}-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+10^{-8}}
\]

The constructor defaults are `beta1=0.9`, `beta2=0.999`, and a caller-provided learning rate. Moment arrays for weight and bias gradients are initialized with zeros for every dense layer. The optimizer increments a shared iteration count after each call to `update(...)`, allowing bias correction to be applied consistently to all trainable layers.

The optimizer is passed the full layer sequence but filters dense layers by the presence of an `update(...)` method.

### Learning-rate decay

`LRDecay` implements inverse decay:

\[
\alpha_t=\frac{\alpha_0}{1+r t}
\]

Here, \(r\) is the decay rate and \(t\) is the iteration count. The default decay rate is `0.001`. The spiral experiment uses the default; the MNIST experiment uses `0.0001`.

An independent decay object is passed to `AdamGD`. `AdamGD.update()` reads `decay.forward()` when a decay object is configured.

## Datasets and Experiments

### MNIST

The MNIST experiment loads locally stored IDX gzip files rather than downloading them at runtime:

- Training images: `60,000 x 28 x 28`
- Test images: `10,000 x 28 x 28`
- Training and test labels: digit classes `0-9`
- Input preprocessing: reshape to 784 features and divide pixels by `255`
- Batch size: `256`
- Epochs: `50`
- Learning rate: `0.001`
- Decay rate: `0.0001`

Network:

```text
784 -> Dense(128) -> ReLU -> Dense(128) -> ReLU -> Dense(10) -> Softmax
```

The experiment reports training-batch accuracy before the optimizer updates parameters for that batch. The separate `inference.py` script loads the saved MNIST model and evaluates the complete 10,000-image test set.

Verified saved-model result:

- Test accuracy: **97.95%**

This is test accuracy from `experiments/MNIST/inference.py`; it should not be interpreted as the final logged training accuracy.

Run:

```bash
python experiments/MNIST/main.py
python experiments/MNIST/inference.py
```

### Spiral dataset

The spiral experiment uses `nnfs.datasets.spiral_data` to generate a synthetic three-class classification problem:

- Training generation: `5,000` samples, `3` classes
- Inference generation: `25,000` samples, `3` classes
- Features: `2`
- Batch size: `256`
- Epochs: `50`
- Learning rate: `0.01`
- Decay rate: default `0.001`

Network:

```text
2 -> Dense(64) -> ReLU -> Dense(64) -> ReLU -> Dense(3) -> Softmax
```

The training script reshuffles and batches the generated samples for 50 epochs. The separate inference script generates a fresh synthetic test set and compares predicted classes with those generated labels.

Verified saved-model result:

- Test accuracy: **90.47%**

The spiral test set is synthetic and freshly generated, so this accuracy may vary if NNFS randomization or the NumPy environment differs. No measured training history is stored in the repository.

Run:

```bash
python experiments/spiral_data/main.py
python experiments/spiral_data/inference.py
```

## Model Saving and Loading

`Model.save(...)`:

- Reads trainable dense layers and activation/loss type names from the supplied sequence.
- Stores weights and biases under `weights0`, `biases0`, `weights2`, and so on.
- Stores layer names under `layers`.
- Writes an `.npz` archive.
- Creates missing parent directories.
- Adds `_1`, `_2`, and subsequent suffixes if the requested file already exists.

```python
model.save(sequence=sequence, model_name="saved_models/MNIST/model")
```

The call writes `saved_models/MNIST/model.npz` unless that path already exists.

`Model.load(...)` reconstructs `Layer_Dense`, `ReLU`, and `SoftMax` objects from the archive. The loss object is not reconstructed because loading is intended for inference.

```python
model = Model()
model.load("saved_models/MNIST/model.npz")
predictions = model.predict(x_test)
predicted_classes = np.argmax(predictions, axis=1)
```

For the currently saved archives, `Model.predict(...)` should be treated as returning the output of the dense layer immediately before Softmax, **not** a final probability array. This occurs because the current implementation returns `_sequence[-2].output`. The `argmax` result is unaffected, but consumers requiring probabilities should note this limitation.

## Installation and Setup

Prerequisites:

- Python 3
- NumPy
- `nnfs`
- Jupyter is optional for notebook usage

The repository virtual environment is not required. A local environment is sufficient.

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` contains NumPy, NNFS, Jupyter/IPython support packages, and their transitive dependencies. The core runtime dependencies used by the source and experiments are NumPy and NNFS.

Run experiments from the repository root so relative dataset and model paths resolve correctly:

```bash
python experiments/MNIST/main.py
python experiments/MNIST/inference.py
python experiments/spiral_data/main.py
python experiments/spiral_data/inference.py
```

## Project Structure

```text
Neural-Network-From-Scratch/
├── experiments/
│   ├── MNIST/
│   │   ├── main.py
│   │   ├── inference.py
│   │   └── data/
│   └── spiral_data/
│       ├── main.py
│       └── inference.py
├── layers/
│   ├── layer.py
│   ├── ReLU.py
│   └── softmax.py
├── losses/
│   └── categorical_cross_entropy.py
├── model/
│   └── model.py
├── notebooks/
│   ├── ReLU_test.ipynb
│   ├── backpropagation_test.ipynb
│   ├── categorical_cross_entropy_test.ipynb
│   ├── layer_test.ipynb
│   ├── loader_test.ipynb
│   ├── nn_forward_test.ipynb
│   └── softmax_test.ipynb
├── optimiser/
│   └── adam_gd_optimizer.py
├── saved_models/
│   ├── MNIST/model.npz
│   └── spiral_data/model.npz
├── utils/
│   ├── loader.py
│   └── learning_rate_decay.py
└── requirements.txt
```

- `layers/`: dense and activation implementations.
- `losses/`: categorical loss implementation.
- `optimiser/`: Adam-style parameter updates.
- `utils/`: batching and learning-rate decay.
- `model/`: model serialization and reconstruction.
- `experiments/`: complete MNIST and spiral training/inference programs.
- `notebooks/`: exploratory component and backpropagation demonstrations.
- `saved_models/`: verified serialized parameter archives.

## Usage

The repository does not expose a high-level `.fit(...)`, `.evaluate(...)`, or `.compile(...)` API. Training is assembled directly from the component classes. The following minimal spiral example uses the implementation's real classes and update loop:

```python
import numpy as np

from nnfs.datasets import spiral_data

from layers.layer import Layer_Dense
from layers.ReLU import ReLU
from layers.softmax import SoftMax
from losses.categorical_cross_entropy import CategoricalCrossEntropyLoss
from optimiser.adam_gd_optimizer import AdamGD
from utils.learning_rate_decay import LRDecay
from utils.loader import DataLoader
from model.model import Model

x, y = spiral_data(5000, 3)

dense1 = Layer_Dense(2, 64)
relu1 = ReLU()
dense2 = Layer_Dense(64, 64)
relu2 = ReLU()
dense3 = Layer_Dense(64, 3)
softmax = SoftMax()
loss = CategoricalCrossEntropyLoss()

sequence = [
    dense1, relu1,
    dense2, relu2,
    dense3, softmax,
    loss,
]

loader = DataLoader(batch_size=256, input=x, labels=y)
decay = LRDecay(lr=0.01)
optimizer = AdamGD(lr=0.01, sequence=sequence, decay=decay)

for epoch in range(50):
    for batch_x, batch_y in loader.get_data():
        for index, layer in enumerate(sequence):
            inputs = batch_x if index == 0 else sequence[index - 1].output

            if index == len(sequence) - 1:
                batch_loss = layer.forward(inputs, batch_y)
            else:
                layer.forward(inputs)

        reversed_sequence = sequence[::-1]
        for index, layer in enumerate(reversed_sequence):
            if index == 0:
                layer.backward()
            else:
                layer.backward(reversed_sequence[index - 1].derivatives)

        optimizer.update()

model = Model()
model.save(sequence, model_name="saved_models/spiral_data/example")

loaded = Model()
loaded.load("saved_models/spiral_data/example.npz")

x_test, y_test = spiral_data(1000, 3)
outputs = loaded.predict(x_test)
predicted_classes = np.argmax(outputs, axis=1)
accuracy = np.mean(predicted_classes == y_test)
print(f"Accuracy: {accuracy * 100:.2f}%")
```

This example follows the repository's training loop exactly. It has no `.train(...)` convenience method.

## Limitations and Current State

### Implemented

- Dense feed-forward layers with He initialization.
- ReLU and softmax activations.
- Categorical cross-entropy for integer and one-hot forward passes.
- Backpropagation through dense, ReLU, softmax, and loss objects.
- Adam-style moments with learning-rate decay.
- Shuffled mini-batch data loading.
- NumPy-based `.npz` model serialization.
- MNIST and spiral training/inference experiments.
- Saved MNIST and spiral model archives.

### Known limitations

- There is no high-level `fit`, `evaluate`, or train/validation split API.
- Learning-rate decay should be reviewed and corrected to increment consistently from the start.
- The Categorical Cross-Entropy backward pass is written for integer targets; one-hot backward behavior is incomplete.
- `Model.predict(...)` is currently returning the penultimate dense layer's logits rather than softmax probabilities.
- The MNIST and spiral scripts hard-code data, model, and batch paths.
- There is no automated test suite; behavior is demonstrated through notebooks and scripts.
- There is no validation of dataset shapes, target ranges, sequence configuration, or optimizer compatibility.
- The CCE implementation uses a clip range but does not explicitly handle undefined targets or invalid class indices.
- No GPU acceleration or framework-level autograd is used.

### Potential future work

- Fix and unit-test integer/one-hot CCE backward passes.
- Correct `Model.predict(...)` to return actual softmax probabilities.
- Add a high-level `Model.fit(...)`, `.evaluate(...)`, and `.predict_proba(...)` interface.
- Add Sigmoid, Tanh, binary cross-entropy, and mean-squared error components.
- Add SGD and RMSProp implementations for optimizer comparison.
- Add dropout, L2 regularization, and normalization layers.
- Add mini-batch shuffling with a configurable random seed.
- Add train/validation/test split support and stored training metrics.
- Add gradient checks and a concise automated test suite.
- Add model metadata such as training configuration and input/output shapes.
- Add support for loading and saving custom sequences with loss objects and future layer types.

## Acknowledgements and References

This project follows educational concepts associated with **Neural Networks from Scratch (NNFS)** and is built around NumPy. The core neural-network operations, backpropagation, batching, optimization, serialization, and experiment code in this repository are implemented directly here rather than delegated to a neural-network framework.

- [NumPy documentation](https://numpy.org/doc/)
- [NNFS package and course](https://nnfs.io/)
- The `nnfs.datasets.spiral_data` utility provides the synthetic spiral dataset used in the spiral experiment and forward-pass notebooks.
- MNIST data is the canonical handwritten-digit dataset distributed in IDX format in this repository's `experiments/MNIST/data` directory.
