Dense transformation

For an input batch $X \in \mathbb{R}^{m \times n}$, weights $W \in \mathbb{R}^{n \times p}$, and biases $b \in \mathbb{R}^{1 \times p}$, the forward pass is:

$$
Z = XW + b
$$

During backpropagation, the dense layer calculates three gradients:

Weight gradient:

$$
\frac{\partial L}{\partial W}

X^T \frac{\partial L}{\partial Z}
$$

Bias gradient:

$$
\frac{\partial L}{\partial b}

\sum_{i=1}^{m}
\frac{\partial L}{\partial Z_i}
$$

Input gradient:

$$
\frac{\partial L}{\partial X}

\frac{\partial L}{\partial Z}W^T
$$

Dense weights use He initialization:

$$
W \sim \mathcal{N}\left(0,\frac{2}{n_{\text{inputs}}}\right)
$$

Biases are initialized to zero.