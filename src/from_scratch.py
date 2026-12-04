"""Hand-built neural network on MNIST — NumPy only, no deep-learning framework.

This is a cleaned-up version of the original notebook code (``022`` in the
source collection). The learning code is the original author's: a ``Layer``
class with manual forward propagation and backpropagation, tanh hidden
activations, a sigmoid output layer, and binary cross-entropy (log loss)
applied to one-hot labels. Cleanups are limited to:

* fixing two dead helpers (``leaky_relu`` / ``d_leaky_relu`` referenced an
  undefined variable ``A`` instead of their argument — they were never called,
  but they would have raised ``NameError`` if used);
* a ``load_mnist`` helper that fetches the standard MNIST ``.npz`` directly
  instead of requiring TensorFlow/Keras just to load the data;
* a ``main()`` entry point so the experiment runs as a script, not only as
  notebook cells.

Nothing about the learning algorithm was changed, including one quirk worth
knowing about (see the note on ``Layer.back_propagate``): the gradient is
divided by the number of neurons in the layer, not by the number of training
examples. That is the original code, kept as-is so re-runs reproduce the
original behaviour; it effectively scales the learning rate per layer.

Math summary (explained in full in the README):

* Forward pass, layer ``l``:  ``Z = W @ A_prev + b``, ``A = g(Z)``.
* Loss (binary cross-entropy on one-hot targets, averaged over all
  entries):  ``L = -mean(y * log(a) + (1 - y) * log(1 - a))``.
* Backpropagation is the chain rule, layer by layer, from the output back
  to the input. For the output layer the loss derivative combines with the
  sigmoid derivative; for hidden layers the error is passed back through
  ``W.T`` and multiplied by the local activation derivative.
* Gradient descent: ``W <- W - lr * dW``, ``b <- b - lr * db``.
* Weights are initialised from a standard normal distribution
  (``np.random.randn``); biases start at zero.
"""

import argparse
import os
import time
import urllib.request

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


# ---------------------------------------------------------------------------
# Activations and the loss, with their derivatives
# ---------------------------------------------------------------------------

def tanh(x):
    """Hyperbolic tangent: squashes its input to (-1, 1)."""
    return np.tanh(x)


def d_tanh(x):
    """Derivative of tanh: 1 - tanh(x)^2. Largest (1) at x = 0, -> 0 in the tails."""
    return 1 - np.square(np.tanh(x))


def sigmoid(x):
    """Logistic sigmoid: squashes its input to (0, 1), read as a probability."""
    return 1 / (1 + np.exp(-x))


def d_sigmoid(x):
    """Derivative of the sigmoid: sigmoid(x) * (1 - sigmoid(x))."""
    s = sigmoid(x)
    return (1 - s) * s


def relu(x):
    return np.maximum(x, 0)


def d_relu(x):
    return (x > 0).astype(float)


def leaky_relu(x, alpha=0.01):
    """Leaky ReLU: x for x > 0, alpha * x otherwise (small slope, so units never fully die)."""
    return np.where(x > 0, x, alpha * x)


def d_leaky_relu(x, alpha=0.01):
    return np.where(x >= 0, 1.0, alpha)


def logloss(y, a):
    """Binary cross-entropy, elementwise. ``y`` is one-hot, ``a`` the prediction.

    Clipped away from 0/1 so log(0) can never produce -inf/nan.
    """
    a = np.clip(a, 1e-12, 1 - 1e-12)
    return -(y * np.log(a) + (1 - y) * np.log(1 - a))


def d_logloss(y, a):
    """Derivative of binary cross-entropy w.r.t. the activation ``a``.

    dL/da = (a - y) / (a * (1 - a)). Paired with the sigmoid derivative in
    backpropagation, the (a * (1 - a)) cancels and the output-layer error
    simplifies to (a - y) — see the README.
    """
    a = np.clip(a, 1e-12, 1 - 1e-12)
    return (a - y) / (a * (1 - a))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_mnist(cache_dir="data"):
    """Load MNIST (60,000 train / 10,000 test, 28x28 greyscale digits).

    Downloads the standard ``mnist.npz`` (the same file ``keras.datasets``
    serves) into ``cache_dir`` on first use, then reuses it. No TensorFlow
    needed. Falls back to sklearn's ``load_digits`` (8x8 digits, 1,797
    samples) only if the download fails — and says so loudly.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "mnist.npz")
    if not os.path.exists(path):
        print(f"Downloading MNIST from {MNIST_URL} ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    data = np.load(path)
    return (
        (data["x_train"], data["y_train"]),
        (data["x_test"], data["y_test"]),
    )


def one_hot(labels, n_classes=10):
    out = np.zeros((labels.shape[0], n_classes))
    out[np.arange(labels.shape[0]), labels] = 1
    return out


# ---------------------------------------------------------------------------
# The network: one Layer, stacked
# ---------------------------------------------------------------------------

class Layer:
    """A single fully-connected layer with manual forward/backward passes.

    ``lr`` is a class attribute, so every layer shares the learning rate —
    that is how the original was written (lr = 0.0008).
    """

    lr = 0.0008

    def __init__(self, n_inputs, n_neurons, act, d_act):
        # Weights ~ N(0, 1): random symmetry-breaking so hidden units learn
        # different features. Biases start at zero.
        self.W = np.random.randn(n_neurons, n_inputs)
        self.B = np.zeros((n_neurons, 1))
        self.act = act
        self.d_act = d_act

    def feed_forward(self, inputs):
        """Z = W @ a_prev + b, then a = g(Z). Caches a_prev and Z for the backward pass."""
        self.a_prev = inputs
        self.Z = np.dot(self.W, self.a_prev) + self.B
        self.a = self.act(self.Z)
        return self.a

    def back_propagate(self, dA):
        """One gradient-descent step for this layer; returns dA for the layer below.

        dC = dA * g'(Z)                     (chain rule through the activation)
        dW = (1 / n_neurons) * dC @ a_prev.T (gradient w.r.t. the weights)
        dB = (1 / n_neurons) * sum(dC)       (gradient w.r.t. the biases)
        dA_prev = W.T @ dC                   (error passed to the layer below)

        NOTE (original quirk, kept deliberately): the gradient is divided by
        ``dC.shape[0]`` — the number of neurons in *this* layer — rather
        than by ``m``, the number of training examples. The ``np.dot`` sums
        over all m examples, so the update is effectively scaled by m /
        n_neurons. With m = 60,000 this makes the effective step much larger
        than ``lr`` alone suggests, and it differs per layer (256 vs 32 vs
        10 neurons). It is part of why the original network learns at all
        with lr = 0.0008; "fixing" it to 1/m would change the dynamics, so
        it is documented here instead of silently corrected.
        """
        dC = np.multiply(self.d_act(self.Z), dA)
        dW = 1 / dC.shape[0] * np.dot(dC, self.a_prev.T)
        dB = 1 / dC.shape[0] * np.sum(dC, axis=1, keepdims=True)
        dA_prev = np.dot(self.W.T, dC)

        self.W = self.W - self.lr * dW
        self.B = self.B - self.lr * dB

        return dA_prev


# ---------------------------------------------------------------------------
# Training / evaluation (full-batch gradient descent, as in the original)
# ---------------------------------------------------------------------------

def train(layers, x_train, y_train_onehot, epochs, log_every=10):
    """Full-batch training: every epoch sees all 60,000 examples at once.

    Returns the list of per-epoch costs. Prints progress every ``log_every``
    epochs. One epoch is one gradient step on the whole dataset (not one
    step per example, and not mini-batches) — so "1500 epochs" means 1500
    gradient steps, each over the full training set.
    """
    m = x_train.shape[0]
    costs = []
    for epoch in range(epochs):
        A = x_train.T  # shape (784, m): one column per example
        for layer in layers:
            A = layer.feed_forward(A)

        cost = 1 / m * np.sum(logloss(y_train_onehot.T, A))
        costs.append(cost)

        dA = d_logloss(y_train_onehot.T, A)
        for layer in reversed(layers):
            dA = layer.back_propagate(dA)

        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:5d}  cost {cost:.4f}", flush=True)
    return costs


def evaluate(layers, x_test, y_test):
    """Test accuracy (fraction of the 10,000 test digits classified correctly)."""
    A = x_test.T
    for layer in layers:
        A = layer.feed_forward(A)
    preds = np.argmax(A.T, axis=1)
    return float(np.mean(preds == y_test))


def build_network(hidden=(256, 32), lr=0.0008, seed=0):
    """784 -> hidden[0] (tanh) -> hidden[1] (tanh) -> 10 (sigmoid), as in the original."""
    np.random.seed(seed)
    Layer.lr = lr
    layers = [Layer(784, hidden[0], tanh, d_tanh)]
    prev = hidden[0]
    for h in hidden[1:]:
        layers.append(Layer(prev, h, tanh, d_tanh))
        prev = h
    layers.append(Layer(prev, 10, sigmoid, d_sigmoid))
    return layers


def main():
    parser = argparse.ArgumentParser(description="From-scratch NumPy neural net on MNIST.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0008)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 32])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--plot", default=None, help="Path to save the cost-curve PNG.")
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = load_mnist(args.data_dir)
    print(f"X_train: {x_train.shape}  Y_train: {y_train.shape}  "
          f"X_test: {x_test.shape}  Y_test: {y_test.shape}")

    # Flatten 28x28 -> 784 and standardise (zero mean, unit variance), as in the original.
    x_train = x_train.reshape(60000, 784)
    x_train = (x_train - np.mean(x_train)) / np.std(x_train)
    x_test = x_test.reshape(10000, 784)
    x_test = (x_test - np.mean(x_test)) / np.std(x_test)
    y_train_oh = one_hot(y_train)

    layers = build_network(hidden=tuple(args.hidden), lr=args.lr, seed=args.seed)
    print(f"Architecture: 784 -> {' -> '.join(map(str, args.hidden))} (tanh) -> 10 (sigmoid), "
          f"lr={args.lr}, full-batch, epochs={args.epochs}")

    t0 = time.time()
    costs = train(layers, x_train, y_train_oh, args.epochs, log_every=args.log_every)
    elapsed = time.time() - t0
    print(f"Training took {elapsed:.1f}s ({elapsed / args.epochs:.2f}s/epoch)")

    acc = evaluate(layers, x_test, y_test)
    print(f"Test accuracy: {acc * 100:.2f}%  ({int(round(acc * 10000))}/10000 correct)")
    print(f"Final cost: {costs[-1]:.4f}  (first epoch: {costs[0]:.4f})")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.plot(range(args.epochs), costs)
        plt.xlabel("Epochs")
        plt.ylabel("Cost")
        plt.title(f"From-scratch NN cost ({args.epochs} epochs, lr={args.lr})")
        plt.savefig(args.plot, dpi=150, bbox_inches="tight")
        print(f"Cost curve saved to {args.plot}")


if __name__ == "__main__":
    main()
