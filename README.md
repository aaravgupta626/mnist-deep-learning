# MNIST Deep Learning

Two ways of learning handwritten digits from the MNIST dataset (60,000 training
+ 10,000 test images, 28×28 greyscale, digits 0–9):

1. **A GAN** (`src/gan.py`, `notebooks/01_mnist_gan.ipynb`) - a generator learns
   to draw digits from random noise while a discriminator learns to spot the
   fakes.
2. **A neural network built from scratch in pure NumPy** (`src/from_scratch.py`,
   `notebooks/02_from_scratch_neural_network.ipynb`) - no framework: the
   layers, forward pass, loss, and backpropagation are all written out by
   hand. This is the intellectual core of the repo.

## The question

Can I build the machinery of deep learning myself - not just call it - and
can two networks trained against each other learn to generate data? The
from-scratch network exists to answer the first half: if you can't derive
backpropagation and implement it, you don't yet understand what a framework
is doing for you. The GAN exists for the second: generation as a game, rather
than as curve-fitting.

## Method

### The GAN: a minimax game

The generator `G` maps a 100-dimensional noise vector `z ~ N(0, 1)` to a
28×28 image. The discriminator `D` maps an image to `P(real)`, a single
sigmoid output. Training alternates two steps per epoch:

1. Train `D` on real digits (label 1) and freshly generated digits (label 0).
2. Freeze `D` and train the combined model (noise → `G` → `D`) with label 1,
   so `G` is rewarded when `D` scores its images as real.

The objective is the minimax game

```
min_G max_D  E_x[log D(x)] + E_z[log(1 - D(G(z)))]
```

and both losses are binary cross-entropy. At the ideal equilibrium the
discriminator is guessing: accuracy ≈ 50% and both losses near ln(2) ≈ 0.69.
That is the signature to look for - a discriminator accuracy near 100% means
it is too strong and the generator gets almost no useful gradient; a collapse
to 0% with identical outputs is mode collapse, the classic GAN failure.

Architecture (unchanged from the original): generator Dense 256 → 512 → 1024
with LeakyReLU(0.2) + BatchNorm, then a `tanh` output reshaped to 28×28;
discriminator Flatten → Dense 512 → 256 with LeakyReLU, then a sigmoid.
LeakyReLU keeps a gradient flowing where plain ReLU would go dead;
BatchNorm stabilises training while the target moves (the discriminator keeps
improving); `tanh` bounds generator output to [-1, 1], matching the rescaled
real images. Optimizer: `Adam(lr=0.0002, beta_1=0.5)` - the low `beta_1` is
the standard GAN choice, keeping the optimizer from over-smoothing the noisy,
adversarial gradients.

### The from-scratch network: the maths, in full

Architecture: **784 → 256 (tanh) → 32 (tanh) → 10 (sigmoid)**, trained by
full-batch gradient descent - every epoch is a single gradient step over all
60,000 training examples at once - minimising binary cross-entropy on
one-hot labels.

**Forward propagation.** For one layer, with `a_prev` the incoming
activations (one column per example):

```
Z = W @ a_prev + b        # weighted sum
a = g(Z)                  # activation: tanh, or sigmoid at the output
```

Stacking layers composes these: the output of one layer is the input of the
next. Without the non-linear `g`, any stack would collapse into a single
linear map, and the network could only draw straight decision boundaries.

**The loss.** Binary cross-entropy, averaged over all outputs and examples:

```
L = -mean(y·log a + (1 - y)·log(1 - a))
```

It punishes confident wrong answers far more than mild ones: predicting 0.99
when the truth is 0 costs `-log(0.01) ≈ 4.6`, versus 0.69 for a coin-flip 0.5.

**Backpropagation is the chain rule.** Given `dA`, the gradient of the loss
with respect to a layer's output, the layer computes:

```
dC      = dA * g'(Z)               # chain rule through the activation
dW      = (1/n) * dC @ a_prev.T    # gradient w.r.t. the weights
dB      = (1/n) * sum(dC)          # gradient w.r.t. the biases
dA_prev = W.T @ dC                 # error handed to the layer below
```

and then **gradient descent** steps downhill: `W <- W - lr·dW`, `b <- b - lr·db`.
Two details matter:

- **The output layer simplifies.** The loss derivative is `(a - y)/(a·(1-a))`
  and the sigmoid derivative is `a·(1-a)`, so they cancel and the output
  error is just `(a - y)` - the plain prediction error. That cancellation is
  why sigmoid + cross-entropy is the standard pairing.
- **A quirk in the original code, kept deliberately:** the gradient is
  divided by the number of neurons in the layer, not by `m = 60,000`, the
  number of training examples. Since the weight gradient sums over all
  60,000 examples, the update is effectively scaled by `m / n_neurons`,
  which differs per layer (256 vs 32 vs 10). With lr = 0.0008 that scaling
  is a large part of why the network learns at all. "Fixing" it to `1/m`
  would change the training dynamics, so it is documented in
  `src/from_scratch.py` instead of silently corrected.

**Weight initialisation:** `W ~ N(0, 1)`, biases at 0. Random weights break
symmetry between hidden units - if every unit started identical, they would
receive identical gradients and learn identical features forever.

**Why it learns slowly.** One epoch is one gradient step on the whole
dataset, so 100 epochs means 100 steps, not 100 × 60,000 updates. That is
why the network needs hundreds of epochs to reach good accuracy, and why the
1500-epoch claim is expensive to check (see Verification).

## Verified results

### GAN - original saved training log (not re-run at full length)

Training was launched for 10,000 epochs (batch size 32). The saved log keeps
only the last 5,000 lines, covering **epochs 759–5758**, so the run is
verified to have reached at least epoch 5758; whether it completed all
10,000 is not recorded in the saved output. Over the visible window:

| | D loss | D accuracy | G loss |
|---|---|---|---|
| Epoch 763 | 0.578 | 68.75% | 0.720 |
| Window mean (epochs 759–5758) | 0.637 | 63.7% | 0.893 |
| Window range | 0.451 – 0.863 | 31.25 – 75% | 0.687 – 1.111 |

Read: the discriminator stayed well above chance (50%) through the whole
visible window, so the generator had not yet caught up when the log ends -
the game was still in the discriminator's favour. No generated-sample images
survive from the original run (it saved them to a Colab-only path), so the
`images/` grids here come from the short re-run below, labelled as such.

**Short re-run (this repo, TensorFlow 2.22 / Keras 3, 500 epochs, batch 32,
127 s on CPU).** A real GAN learning curve, in four phases:

| Epochs | D loss (mean) | D accuracy (mean) | G loss (mean) |
|---|---|---|---|
| 0–50 | 0.116 | 96.7% | 2.206 |
| 50–150 | 0.015 | 100.0% | 3.979 |
| 150–300 | 0.125 | 95.8% | 3.594 |
| 300–500 | 0.499 | 72.7% | 1.543 |

Final epoch (499): **D loss 0.678, D accuracy 46.88%, G loss 0.636** - both
losses essentially at ln(2) ≈ 0.69, i.e. the discriminator is guessing, the
equilibrium the original run was approaching at epoch 763 (D 0.578, 68.75%,
G 0.720). Early on the discriminator dominates completely (it spots noise
easily); the generator catches up only after ~300 epochs. The sample grids
in `images/` show the same story honestly: epoch 0 is pure noise, epoch 500
shows digit-shaped blobs (loops and curves you can read as 0s, 3s, 9s) that
are still grainy - 500 epochs gets the game to equilibrium but not crisp
digits; that takes the thousands of epochs the original ran. Full per-epoch
history: `images/gan_500ep_history.csv`.

Two things were learned while producing this re-run, and both are in the
code. First, the original `train_on_batch` + shared-optimizer +
`trainable = False` pattern **silently breaks under Keras 3**: the
discriminator freezes entirely, so a 500-epoch run of the unmodified pattern
gave D loss climbing 0.65 → 3.27, D accuracy falling to 34%, G loss
collapsing to 0.004, and a final grid of pure static - the generator had
learned only to exploit a frozen discriminator. Second, re-using one
optimizer across models raises `ValueError: Unknown variable` in Keras 3.
The training loop was therefore rewritten with explicit `GradientTape`
steps and one Adam optimizer per network (`src/gan.py`); the game, the
architecture, and the hyperparameters are unchanged.

### From-scratch network - re-runs on this machine

| Run | Cost (first → last epoch) | Test accuracy (10,000 digits) | Time |
|---|---|---|---|
| Original saved run | ~29 → ~3 over the saved epochs | **15.5%** (1,550/10,000) | - |
| Re-run, 100 epochs, lr 0.0008 | 20.04 → 1.53 | **71.88%** (7,188/10,000) | 852 s (8.5 s/epoch) |
| Re-run, 200 epochs, lr 0.0008 | 20.04 → 1.26 | **76.88%** (7,688/10,000) | 1,510 s (7.6 s/epoch) |

**About the original 15.5%.** It looks like a contradiction of the tuning
log, but it isn't one: the original notebook's saved training output prints
only epochs 0–9, and both saved cost curves span only epochs 0–9. The saved
run reached just 10 epochs (the code asked for 100) - at 10 epochs the
network has barely started learning, and 15.5% is exactly what a 10-epoch
network scores. The 15.5% is real, but it measures a 10-epoch network, not a
100-epoch one.

**About the 85.69% claim.** A tuning log in the original notebook claims
85.69% at 1,500 epochs, lr 0.0008 (with 72.13% at 100, 78.38% at 200, and
82.50% at 500 epochs). No saved output backs any of those numbers, so they
were treated as unverified - but both checked entries now reproduce closely:
**71.88% measured vs 72.13% claimed at 100 epochs** and **76.88% measured
vs 78.38% claimed at 200 epochs**. The log runs 0.25–1.5 points above the
seed-0 re-runs, consistent with random weight initialisation (the original
run was unseeded), so the log is credible as a record of real runs, not
invented numbers. The gains are slowing, though (+5.0 points from 100 →
200 epochs), so 1,500 epochs would plausibly land in the low-to-mid 80s.
**85.69% at 1,500 epochs therefore remains unverified**: at ~8 s/epoch a
full re-run would take ~3.5 hours on this machine, which was out of scope
for this build. It is quoted here as "from the original tuning log, not
re-verified", not as a result.

## How to run

```bash
pip install -r requirements.txt
```

From-scratch network (NumPy only - no TensorFlow needed):

```bash
python src/from_scratch.py --epochs 100 --lr 0.0008 --plot images/cost_curve_100ep.png
# options: --epochs, --lr, --hidden 256 32, --seed, --log-every, --data-dir
```

GAN (needs TensorFlow; the CPU build is enough for MNIST):

```bash
python src/gan.py --epochs 500 --batch-size 32 --save-interval 50 --out-dir images
# the original run used --epochs 10000; on CPU that is several hours
```

Or open the notebooks, which contain the same code with the full narrative:
`notebooks/01_mnist_gan.ipynb`, `notebooks/02_from_scratch_neural_network.ipynb`.

## Data

MNIST (LeCun et al.; 60,000 train / 10,000 test 28×28 greyscale digits),
fetched as the standard `mnist.npz` from
`https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz`
(the same file `keras.datasets` serves) and cached under `data/` (git-ignored).
The from-scratch code downloads it directly, so it runs without TensorFlow.
If the download ever fails, `sklearn.datasets.load_digits` (8×8 digits) is
the documented fallback - but the download works, and all results above use
the real MNIST.

## What changed from the originals

- **GAN:** `keras.layers.advanced_activations.LeakyReLU` (removed in modern
  Keras) → `tensorflow.keras.layers.LeakyReLU`; `Adam(0.0002, 0.5)` →
  `Adam(learning_rate=0.0002, beta_1=0.5)`; `input_shape=` kwargs →
  explicit `Input` first layers; sample images now save to a
  caller-chosen directory instead of the hardcoded Colab path
  `/content/images/`; **the training loop was rewritten with explicit
  `GradientTape` steps and one Adam optimizer per network** - the original
  `train_on_batch` + shared-optimizer + `trainable = False` pattern
  silently breaks under Keras 3 (measured: D loss 0.65 → 3.27, D accuracy
  34%, G loss 0.004, final grid pure static). Architecture, game, and
  hyperparameters unchanged.
- **From-scratch net:** two dead helpers (`leaky_relu` / `d_leaky_relu`)
  referenced an undefined variable `A` instead of their argument - fixed to
  use the argument (they were never called, but would have raised
  `NameError`); the loss is now clipped away from 0/1 so `log(0)` can never
  produce `inf`/`nan`; a `load_mnist` helper replaces the Keras-only data
  load; a CLI entry point was added. The `Layer` class, including the
  `1/n_neurons` gradient scaling quirk, is unchanged.
- **Both:** all narrative is new (the originals had no markdown cells at
  all); the tuning log is transcribed into the notebook as explicitly
  unverified rather than presented as results.

## What I'd do next

1. **Finish verifying the tuning log** - the 100- and 200-epoch entries
   check out (71.88% vs 72.13% claimed; 76.88% vs 78.38% claimed); a full
   1,500-epoch run (~3.5 h on this machine, minutes on a GPU or with
   mini-batches) would settle the 85.69% claim for good.
2. **Mini-batch gradient descent** for the from-scratch net: 60,000-example
   full-batch steps are the slowest possible way to train. Batches of 128
   would give 469 updates per epoch instead of 1, and almost certainly reach
   higher accuracy faster - at the cost of noisier gradients.
3. **Fix the gradient scaling properly** - divide by `m` (the honest average
   gradient) and re-tune the learning rate, rather than relying on the
   `m / n_neurons` accident. Compare the two directly.
4. **A convolutional discriminator/generator** for the GAN: the current
   models are plain MLPs that ignore the spatial structure of images. Even a
   small CNN would produce visibly better digits, and it would make the
   "discriminator still winning at epoch 5758" problem concrete.
5. **Longer GAN training with sample grids** - run the full 10,000 epochs on
   a GPU and track D accuracy drifting toward 50% as the generator catches
   up; save grids every 500 epochs to show the digits emerging.

## Repo layout

```
README.md
LICENSE (MIT)
requirements.txt
src/
  from_scratch.py   # hand-built NumPy network (Layer, activations, loss)
  gan.py            # modern-Keras GAN (generator, discriminator, training loop)
notebooks/
  01_mnist_gan.ipynb
  02_from_scratch_neural_network.ipynb
images/
  cost_curve_100ep.png              # re-run, 100 epochs (this repo)
  cost_curve_200ep.png              # re-run, 200 epochs (this repo)
  original_cost_curve_100ep_*.png   # original notebook's saved cost plots (~10 epochs)
  mnist_*.png                       # GAN sample grids, epochs 0-500 (this repo)
  gan_500ep_history.csv             # GAN per-epoch D/G loss + D accuracy (this repo)
data/               # MNIST download cache (git-ignored, created on first run)
```
