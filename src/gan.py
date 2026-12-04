"""MNIST GAN — generator vs. discriminator, modern Keras (TensorFlow 2.x).

Cleaned-up version of the original notebook code (``021`` in the source
collection). The architecture and training loop are the original author's;
the changes are:

* ``from keras.layers.advanced_activations import LeakyReLU`` — removed in
  modern Keras — replaced with ``from keras.layers import LeakyReLU``;
* ``keras`` imports replaced with ``tensorflow.keras`` (the maintained path);
* ``Adam(0.0002, 0.5)`` made explicit as ``Adam(learning_rate=0.0002,
  beta_1=0.5)`` (positional args were deprecated);
* ``save_imgs`` writes into a caller-chosen directory instead of the
  hardcoded Colab path ``/content/images/``;
* ``train()`` returns the per-epoch loss history and takes the models as
  arguments instead of relying on module-level globals;
* a ``main()`` entry point with ``--epochs`` / ``--batch-size`` /
  ``--save-interval`` so the run is reproducible from the command line.

The idea
--------
A GAN is a two-player minimax game. The generator G turns a random noise
vector z (100 numbers drawn from a standard normal) into a 28x28 image,
trying to make images the discriminator cannot tell from real MNIST digits.
The discriminator D is a binary classifier that scores each image with the
probability that it is real. Training alternates:

1. Train D on a half-batch of real digits (label 1) and a half-batch of
   generated digits (label 0), minimising binary cross-entropy.
2. Train G (D frozen) on fresh noise with label 1, so G learns to produce
   images D scores as real.

At equilibrium D is right about half the time (accuracy ~50%): it can no
longer tell real from generated. Both losses are binary cross-entropy, so
a loss near ln(2) ≈ 0.69 means the classifier is guessing — which, for a
GAN, is the *goal* for the discriminator. See the README for the full
minimax objective and why "D accuracy ~50%" is success, not failure.

A note on the training loop (why it uses GradientTape)
------------------------------------------------------
The original code used the classic TF1-era pattern: one shared Adam
optimizer, ``discriminator.train_on_batch`` for the D step, and a combined
model (G + frozen D) trained with ``combined.train_on_batch`` for the G
step. That pattern silently breaks under Keras 3 (TF 2.22, the version this
repo was verified against):

* setting ``discriminator.trainable = False`` for the combined model also
  freezes D's own ``train_on_batch`` step, so D never learns at all;
* re-using one optimizer instance across models whose trainable variables
  change raises ``ValueError: Unknown variable ... recreate a new optimizer
  instance``.

Measured on a 500-epoch run of the old pattern: D loss climbed 0.65 → 3.27,
D accuracy fell to 34% (worse than chance), G loss collapsed to 0.004, and
the final sample grid was pure static — the generator had learned only to
exploit a frozen discriminator. The loop below is the version-proof
equivalent: explicit ``GradientTape`` steps with a separate optimizer for
each network, applying D's gradients to D's weights only and G's gradients
to G's weights only. The game itself is unchanged.
"""

import argparse
import os

import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import (
    BatchNormalization,
    Dense,
    Flatten,
    Input,
    LeakyReLU,
    Reshape,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG_ROWS, IMG_COLS, CHANNELS = 28, 28, 1
IMG_SHAPE = (IMG_ROWS, IMG_COLS, CHANNELS)
LATENT_DIM = 100


def build_generator():
    """Noise vector (100,) -> 28x28x1 image in [-1, 1] (tanh output).

    Dense 256 -> 512 -> 1024 with LeakyReLU(0.2) + BatchNorm after each
    block, then a Dense layer with ``tanh`` sized to 784 pixels, reshaped
    to an image. LeakyReLU (small slope 0.2 for negative inputs) keeps
    gradients flowing where plain ReLU would go dead; BatchNorm stabilises
    the layer-input distributions as the weights move during training.
    """
    model = Sequential()
    model.add(Input(shape=(LATENT_DIM,)))
    model.add(Dense(256))
    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Dense(512))
    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Dense(1024))
    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Dense(np.prod(IMG_SHAPE), activation="tanh"))
    model.add(Reshape(IMG_SHAPE))

    noise = Input(shape=(LATENT_DIM,))
    img = model(noise)
    return Model(noise, img)


def build_discriminator():
    """28x28x1 image -> P(real), a single sigmoid output.

    Flatten -> Dense 512 -> Dense 256 (LeakyReLU 0.2) -> Dense(1, sigmoid).
    A plain MLP classifier: it outputs the discriminator's estimated
    probability that the input image came from the real MNIST data.
    """
    model = Sequential()
    model.add(Input(shape=IMG_SHAPE))
    model.add(Flatten())
    model.add(Dense(512))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dense(256))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dense(1, activation="sigmoid"))

    img = Input(shape=IMG_SHAPE)
    validity = model(img)
    return Model(img, validity)


def save_imgs(generator, epoch, out_dir, rows=5, cols=5, seed=0):
    """Save a rows x cols grid of generated digits as ``mnist_{epoch}.png``."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (rows * cols, LATENT_DIM))
    gen_imgs = generator.predict(noise, verbose=0)
    gen_imgs = 0.5 * gen_imgs + 0.5  # rescale [-1, 1] -> [0, 1]

    fig, axs = plt.subplots(rows, cols, figsize=(cols, rows))
    cnt = 0
    for i in range(rows):
        for j in range(cols):
            axs[i, j].imshow(gen_imgs[cnt, :, :, 0], cmap="gray")
            axs[i, j].axis("off")
            cnt += 1
    path = os.path.join(out_dir, f"mnist_{epoch}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def train(generator, discriminator, gen_optimizer, disc_optimizer,
          epochs, batch_size=32, save_interval=50, out_dir="images",
          verbose=True):
    """The GAN training loop, with explicit gradient steps. Returns history.

    Each epoch, two steps (see the module docstring for the game):

    1. Discriminator step -- binary cross-entropy on a half-batch of real
       digits (label 1) plus a half-batch of generated digits (label 0).
       Gradients flow to the discriminator's weights only.
    2. Generator step -- fresh noise through G, scored by D (whose weights
       are not touched here), with label 1: G is rewarded when D scores its
       images as real. Gradients flow to the generator's weights only.

    ``d_loss`` is the average of the real/fake losses; ``d_acc`` is the
    discriminator's accuracy over the combined real+fake half-batches.
    """
    (X_train, _), (_, _) = mnist.load_data()
    # Rescale pixels from [0, 255] to [-1, 1] to match the generator's tanh output.
    X_train = (X_train.astype(np.float32) - 127.5) / 127.5
    X_train = np.expand_dims(X_train, axis=3)
    bce = BinaryCrossentropy()

    half_batch = batch_size // 2
    history = []
    for epoch in range(epochs):
        # --- Train the discriminator: real vs. generated ---
        idx = np.random.randint(0, X_train.shape[0], half_batch)
        real_imgs = tf.convert_to_tensor(X_train[idx])
        noise = tf.random.normal((half_batch, LATENT_DIM))
        with tf.GradientTape() as tape:
            gen_imgs = generator(noise, training=True)
            d_real = discriminator(real_imgs, training=True)
            d_fake = discriminator(gen_imgs, training=True)
            d_loss_real = bce(tf.ones_like(d_real), d_real)
            d_loss_fake = bce(tf.zeros_like(d_fake), d_fake)
            d_loss = 0.5 * (d_loss_real + d_loss_fake)
        grads = tape.gradient(d_loss, discriminator.trainable_weights)
        disc_optimizer.apply_gradients(zip(grads, discriminator.trainable_weights))

        # Discriminator accuracy over this epoch's real + fake half-batches.
        d_pred = tf.concat([d_real, d_fake], axis=0)
        d_true = tf.concat([tf.ones_like(d_real), tf.zeros_like(d_fake)], axis=0)
        d_acc = float(tf.reduce_mean(
            tf.cast(tf.equal(d_true, tf.round(d_pred)), tf.float32)))

        # --- Train the generator (discriminator weights untouched) ---
        noise = tf.random.normal((batch_size, LATENT_DIM))
        with tf.GradientTape() as tape:
            gen_imgs = generator(noise, training=True)
            validity = discriminator(gen_imgs, training=False)
            g_loss = bce(tf.ones_like(validity), validity)
        grads = tape.gradient(g_loss, generator.trainable_weights)
        gen_optimizer.apply_gradients(zip(grads, generator.trainable_weights))

        history.append((epoch, float(d_loss), d_acc, float(g_loss)))
        if verbose:
            print(f"{epoch} [D loss: {float(d_loss):.6f}, acc.: {100 * d_acc:.2f}%] "
                  f"[G loss: {float(g_loss):.6f}]", flush=True)
        if epoch % save_interval == 0:
            save_imgs(generator, epoch, out_dir)
    return history


def build_models(lr=0.0002, beta_1=0.5):
    """Build G and D plus one Adam optimizer per network (separate instances).

    Separate optimizers are required: an optimizer in Keras 3 is bound to
    the variables it was first built with, so one shared optimizer cannot
    serve two networks. Returns (generator, discriminator, gen_opt, disc_opt).
    """
    generator = build_generator()
    discriminator = build_discriminator()
    gen_optimizer = Adam(learning_rate=lr, beta_1=beta_1)
    disc_optimizer = Adam(learning_rate=lr, beta_1=beta_1)
    return generator, discriminator, gen_optimizer, disc_optimizer


def main():
    parser = argparse.ArgumentParser(description="Train a GAN on MNIST (modern Keras).")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--out-dir", default="images")
    parser.add_argument("--history", default=None,
                        help="Optional CSV path to write the loss history.")
    args = parser.parse_args()

    generator, discriminator, gen_opt, disc_opt = build_models()
    generator.summary()
    discriminator.summary()

    history = train(generator, discriminator, gen_opt, disc_opt,
                    epochs=args.epochs,
                    batch_size=args.batch_size, save_interval=args.save_interval,
                    out_dir=args.out_dir)
    save_imgs(generator, args.epochs, args.out_dir)
    print(f"Done. Final epoch: D loss {history[-1][1]:.4f}, "
          f"D acc {100 * history[-1][2]:.1f}%, G loss {history[-1][3]:.4f}")
    if args.history:
        np.savetxt(args.history,
                   np.array(history),
                   delimiter=",", header="epoch,d_loss,d_acc,g_loss", comments="")
        print(f"Loss history written to {args.history}")


if __name__ == "__main__":
    main()
