# PyTorch Labs

A personal learning project for getting hands-on with **PyTorch** and refreshing key deep learning concepts — tensors, datasets, data loaders, convolutional networks, and the training loop.

---

## Project Structure

```
pytorch-labs/
  data/
    dataset.py       # PyTorch Dataset class for HDF5 simulation files
    *.h5             # Simulation data files
  models/
    cnn.py           # Simple CNN architecture
  utils/             # Shared helpers (metrics, visualisation, etc.)
  load_data.py       # Runnable demo: load data and inspect tensors
  train.py           # Full training loop with loss, optimizer, and eval
  requirements.txt
  doc/
    README.pdf
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Scripts

### `load_data.py` — inspect the simulation dataset

This script loads all HDF5 files through `ParticleSimDataset`, wraps them in a
`DataLoader`, and prints the shape and dtype of every tensor in the first batch.
It is a quick sanity-check that the data pipeline is working end-to-end.

```bash
python load_data.py
```

Expected output:

```
Timesteps found: 1

--- Sample keys and tensor shapes ---
  Pos                            (1, 6580, 3)  dtype=torch.float32
  Vol                            (1, 6580, 1)  dtype=torch.float32
  disp                           (1, 6580, 3)  dtype=torch.float32
  ...
  edge_index                     (1, 2, 169266)  dtype=torch.int64
  CurrPos                        (1, 6580, 3)  dtype=torch.float32
  force                          (1, 6580, 3)  dtype=torch.float32
  wall_reaction                  (1, 6, 3)  dtype=torch.float32
```

The `(1, ...)` leading dimension is the batch size — add more `tc_*.h5` files to
the `data/` directory and the dataset length grows automatically.

---

### `models/cnn.py` — run a forward pass

There is no dedicated training script yet, but you can run the CNN interactively
from the project root to confirm the architecture and tensor flow:

```bash
python -c "
import torch
from models.cnn import SimpleCNN

model = SimpleCNN(in_channels=1, num_classes=10)
print(model)
print()

x = torch.randn(4, 1, 32, 32)   # batch of 4 grayscale 32x32 images
logits = model(x)                # forward pass

print('Input  shape:', tuple(x.shape))
print('Output shape:', tuple(logits.shape))
print('Total params:', sum(p.numel() for p in model.parameters()))
"
```

Expected output:

```
SimpleCNN(
  (block1): Sequential( Conv2d, BatchNorm2d, ReLU, MaxPool2d )
  (block2): Sequential( Conv2d, BatchNorm2d, ReLU, MaxPool2d )
  (classifier): Sequential( Dropout, Linear, ReLU, Dropout, Linear )
)

Input  shape: (4, 1, 32, 32)
Output shape: (4, 10)
Total params: 1,070,410
```

To use RGB images or a different number of classes, change the constructor arguments:

```python
model = SimpleCNN(in_channels=3, num_classes=100)  # RGB, 100 classes
```

---

## Loading Data

### What the data contains

The `data/` directory holds HDF5 files from a particle simulation:

| File | Role |
|---|---|
| `setup.h5` | One-time geometry and material properties for the particle body |
| `tc_NNNNN.h5` | Per-timestep state — positions, velocities, accelerations, forces |
| `wall_NNNNN.h5` | Per-timestep wall reaction forces (optional) |

Each particle body has **6 580 nodes** and a connectivity graph with ~170 000 edges.

---

### `ParticleSimDataset` — `data/dataset.py`

This class wraps the HDF5 files into a standard PyTorch `Dataset` so they integrate with `DataLoader`, batching, and shuffling out of the box.

#### How it works

```
Dataset.__init__
  - reads setup.h5 once  (shared geometry & scalars - loaded into memory)
  - discovers all tc_*.h5 files  (one item per timestep)

Dataset.__getitem__(i)
  - copies shared setup tensors
  - loads tc_NNNNN.h5  (node state for timestep i)
  - optionally loads wall_NNNNN.h5  (wall reactions)
  - returns a flat dict of torch.Tensors
```

#### Key tensors returned per sample

| Key | Shape | Description |
|---|---|---|
| `Pos` | `(N, 3)` | Initial node positions (x, y, z) from setup |
| `Vol` | `(N, 1)` | Node volumes from setup |
| `disp` | `(N, 3)` | Initial displacements from setup |
| `vel` | `(N, 3)` | Velocities (setup or overwritten by timestep) |
| `acc` | `(N, 3)` | Accelerations |
| `extforce` | `(N, 3)` | External forces |
| `edge_index` | `(2, E)` | Connectivity in COO format — compatible with PyTorch Geometric |
| `CurrPos` | `(N, 3)` | Current positions at this timestep |
| `force` | `(N, 3)` | Per-node internal forces at this timestep |
| `wall_reaction` | `(6, 3)` | Wall reaction force vectors *(if `load_wall=True`)* |
| Scalars | `()` | Material constants: `rho`, `delta`, `cnot`, `snot`, etc. |

*N = 6 580 nodes, E ~= 169 000 edges per timestep.*

#### Usage

```python
from torch.utils.data import DataLoader
from data.dataset import ParticleSimDataset

dataset = ParticleSimDataset("data", load_wall=True)
loader  = DataLoader(dataset, batch_size=4, shuffle=True)

for batch in loader:
    positions = batch["CurrPos"]   # (B, N, 3)
    forces    = batch["force"]     # (B, N, 3)
    edges     = batch["edge_index"]# (B, 2, E)
    ...
```

Run the quick inspection script to see all tensor shapes:

```bash
python load_data.py
```

---

### PyTorch concept: `Dataset` and `DataLoader`

- A **`Dataset`** only needs two methods: `__len__` (total items) and `__getitem__` (fetch one item by index). PyTorch does the rest.
- A **`DataLoader`** wraps a Dataset and handles batching, shuffling, and parallel data loading (`num_workers`). You never need to write a manual loop over mini-batches.

---

## Convolutional Neural Network

### `SimpleCNN` — `models/cnn.py`

A small, readable CNN designed to illustrate the core building blocks used in image classification. It takes a batch of images and outputs one score (logit) per class.

```
Input  (B, C, H, W)
  Conv Block 1  -->  (B, 32, H/2, W/2)
  Conv Block 2  -->  (B, 64, H/4, W/4)
  Flatten       -->  (B, 64 * H/4 * W/4)
  Classifier    -->  (B, num_classes)
```

*Default configuration: grayscale 32×32 input, 10 output classes, ~1 M parameters.*

---

### Part 1 — Convolutional Block 1

**Purpose:** Detect low-level visual features such as edges and textures.

```
Conv2d(in_channels → 32, kernel=3×3, padding=1)
BatchNorm2d(32)
ReLU
MaxPool2d(2×2)
```

| Layer | Input | Output | What it does |
|---|---|---|---|
| `Conv2d` | `(B, C, H, W)` | `(B, 32, H, W)` | Slides 32 learnable 3×3 filters across every spatial location. Each filter produces one feature map. `padding=1` keeps H and W unchanged. |
| `BatchNorm2d` | `(B, 32, H, W)` | `(B, 32, H, W)` | Normalises each feature map to zero mean and unit variance across the batch. Prevents training instability and allows higher learning rates. |
| `ReLU` | `(B, 32, H, W)` | `(B, 32, H, W)` | Replaces every negative value with 0 — `f(x) = max(0, x)`. Introduces the non-linearity that lets deep networks approximate complex functions. Without it, stacking layers is equivalent to a single linear transformation. |
| `MaxPool2d` | `(B, 32, H, W)` | `(B, 32, H/2, W/2)` | Divides the feature map into 2×2 windows and keeps only the maximum. Halves spatial size, making features tolerant to small translations. |

---

### Part 2 — Convolutional Block 2

**Purpose:** Combine low-level features into higher-level structures (corners, shapes, object parts).

```
Conv2d(32 → 64, kernel=3×3, padding=1)
BatchNorm2d(64)
ReLU
MaxPool2d(2×2)
```

| Layer | Input | Output | What it does |
|---|---|---|---|
| `Conv2d` | `(B, 32, H/2, W/2)` | `(B, 64, H/2, W/2)` | 64 filters now operate on the 32 feature maps from Block 1, learning combinations of those features. More filters = richer representation. |
| `BatchNorm2d` | `(B, 64, H/2, W/2)` | `(B, 64, H/2, W/2)` | Same normalisation as Block 1. |
| `ReLU` | `(B, 64, H/2, W/2)` | `(B, 64, H/2, W/2)` | Same non-linearity as Block 1. |
| `MaxPool2d` | `(B, 64, H/2, W/2)` | `(B, 64, H/4, W/4)` | Second spatial downsampling. After both MaxPool layers the map is H/4 × W/4. For a 32×32 input this gives 8×8. |

---

### Part 3 — Flatten

```python
x = x.flatten(1)   # (B, 64 * H/4 * W/4) → (B, 4096) for 32×32 input
```

Collapses all spatial dimensions into a single vector per sample. This bridges the convolutional feature extractor and the fully-connected classifier.

---

### Part 4 — Classifier Head

**Purpose:** Map the flattened feature vector to class scores.

```
Dropout(0.5)
Linear(4096 → 256)
ReLU
Dropout(0.3)
Linear(256 → num_classes)
```

| Layer | Input | Output | What it does |
|---|---|---|---|
| `Dropout(0.5)` | `(B, 4096)` | `(B, 4096)` | Randomly zeroes 50 % of neurons each forward pass during training. Forces the network to learn redundant representations — a powerful regulariser. Automatically disabled during `model.eval()`. |
| `Linear(4096 → 256)` | `(B, 4096)` | `(B, 256)` | Fully-connected layer. Every feature value is connected to every hidden neuron via a learnable weight. Compresses the spatial features into a compact 256-d embedding. |
| `ReLU` | `(B, 256)` | `(B, 256)` | Adds non-linearity between the two linear layers so they do not collapse into one. |
| `Dropout(0.3)` | `(B, 256)` | `(B, 256)` | Lighter dropout before the final projection. |
| `Linear(256 → num_classes)` | `(B, 256)` | `(B, num_classes)` | Final projection to one raw score (logit) per class. No activation — loss functions like `nn.CrossEntropyLoss` expect raw logits and apply softmax internally. |

---

### Instantiation and forward pass

```python
import torch
from models.cnn import SimpleCNN

model = SimpleCNN(in_channels=1, num_classes=10)  # grayscale, 10 classes

x      = torch.randn(4, 1, 32, 32)  # batch of 4 grayscale 32×32 images
logits = model(x)                   # (4, 10)

probs       = torch.softmax(logits, dim=1)   # probabilities
predictions = logits.argmax(dim=1)           # predicted class index per image
```

---

### PyTorch concepts illustrated by this model

| Concept | Where |
|---|---|
| `nn.Module` subclassing | `class SimpleCNN(nn.Module)` — base class for all models |
| `nn.Sequential` | Groups layers into a named block — cleaner than listing them individually in `forward` |
| Learnable parameters | `Conv2d` and `Linear` weights — updated by the optimiser during training |
| Non-learnable parameters | `BatchNorm` running mean/variance — tracked but not gradient-updated |
| `model.train()` / `model.eval()` | Toggles Dropout and BatchNorm between training and inference behaviour |

---

## Training Loop

### `train.py` — what it does

Trains `SimpleCNN` on **MNIST** (70 000 handwritten digit images, 10 classes).
torchvision downloads the dataset automatically on first run into `data/mnist/`.

```bash
python train.py                          # defaults: 10 epochs, lr=0.001, batch=64
python train.py --epochs 5 --lr 3e-4 --batch-size 128
```

After training, the best weights are saved to `best_model.pth`.

---

### Data transforms

Before images are fed to the model they go through a pipeline of transforms:

```
Raw PIL image  (28x28, pixel values 0-255)
    Resize(32, 32)
    ToTensor()          --> float tensor (1, 32, 32), values in [0, 1]
    Normalize(mean, std) --> values centred around 0
```

| Transform | Deep learning concept |
|---|---|
| `Resize(32, 32)` | MNIST is 28x28; after two MaxPool2d(2x2) layers that gives 7x7, but the classifier head expects 8x8. Resizing to 32x32 fixes the mismatch. |
| `ToTensor()` | Converts pixel values from integers [0, 255] to floats [0.0, 1.0]. Neural networks work poorly with large integer inputs — normalised floats keep activations in a stable range. |
| `Normalize(0.1307, 0.3081)` | Subtracts the dataset mean and divides by the standard deviation: `(x - mean) / std`. Centres the input distribution around zero, which prevents one input dimension dominating the gradients and speeds up convergence. |

---

### Loss function — `nn.CrossEntropyLoss`

For a classification problem, the network outputs one raw score (logit) per class.
`CrossEntropyLoss` converts those into a single scalar that measures how wrong the
prediction is:

```
logits  --> log_softmax --> negative log-likelihood of the correct class
```

**Softmax** turns raw scores into probabilities that sum to 1.
**Negative log-likelihood** penalises confident wrong answers very heavily and
rewards confident correct answers — it goes to 0 when the model is perfectly
certain and correct, and to infinity when it is certain and wrong.

PyTorch combines both steps in `CrossEntropyLoss` for numerical stability.
You pass raw logits — **never** apply softmax before the loss function.

```python
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, labels)  # logits: (B, 10), labels: (B,) integer class indices
```

---

### Optimizer — `torch.optim.Adam`

After computing the loss, we need to adjust the model weights to reduce it.
This is done by the optimizer using the gradients computed by `loss.backward()`.

**Gradient Descent** is the foundation: move each parameter a small step in the
direction that reduces the loss — opposite to its gradient:

```
weight = weight - learning_rate * gradient
```

**Adam** (Adaptive Moment Estimation) improves on plain gradient descent by
maintaining two running statistics per parameter:

| Statistic | What it tracks | Effect |
|---|---|---|
| 1st moment (mean) | Average direction of recent gradients | Smooths out noisy gradient updates |
| 2nd moment (variance) | Average magnitude of recent gradients | Scales the step size per parameter — large gradients get smaller steps, small gradients get larger steps |

The result: Adam converges faster than plain SGD, requires less learning rate
tuning, and handles sparse gradients well.

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

`model.parameters()` gives Adam a reference to every learnable tensor in the
model so it knows what to update.

---

### The training loop — step by step

Each iteration over a mini-batch follows the same five steps:

```python
# 1. Forward pass — run input through the model
logits = model(images)

# 2. Compute loss — measure how wrong the prediction is
loss = loss_fn(logits, labels)

# 3. Zero gradients — PyTorch accumulates gradients by default;
#    clear them so the previous batch does not interfere
optimizer.zero_grad()

# 4. Backward pass — compute d(loss)/d(weight) for every parameter
#    via the chain rule (backpropagation)
loss.backward()

# 5. Update weights — Adam adjusts every parameter using its gradient
optimizer.step()
```

**Why zero_grad first?**
PyTorch accumulates gradients into `.grad` on every `backward()` call.
Without zeroing, gradients from all previous batches pile up and the
update is wrong. Calling `zero_grad()` before `backward()` ensures each
update reflects only the current batch.

**What is backpropagation?**
It is an efficient application of the chain rule from calculus. The loss
is a composition of many functions (layers). Backprop walks backwards
through the computation graph, computing the gradient of the loss with
respect to each parameter one layer at a time. PyTorch builds this graph
automatically during the forward pass — you never write the gradient math
yourself.

---

### Evaluation — `torch.no_grad()` and `model.eval()`

Two things must change when evaluating on the test set:

```python
model.eval()
with torch.no_grad():
    logits = model(images)
```

| Call | What it changes |
|---|---|
| `model.eval()` | Disables Dropout (all neurons active). Switches BatchNorm from batch statistics to the running mean/variance accumulated during training. |
| `torch.no_grad()` | Stops PyTorch from recording operations for the computation graph. Saves memory and makes inference faster — gradients are not needed when weights are not being updated. |

Not calling these is a common bug: Dropout randomly drops neurons, so the model
gives a different answer every time, and test loss appears unstable.

---

### Reading the training output

```
Epoch  Train Loss  Train Acc  Test Loss  Test Acc
-------------------------------------------------------
    1      0.2162    93.23%     0.0515   98.41%
```

| Column | Meaning |
|---|---|
| Train Loss | Average CrossEntropyLoss over all training batches. Should decrease each epoch. |
| Train Acc | Fraction of training images classified correctly. |
| Test Loss | Loss on the held-out test set — a lower number than train loss means the model generalises well. |
| Test Acc | Fraction of test images classified correctly. This is the real measure of performance. |

A large gap between Train Acc and Test Acc is a sign of **overfitting** — the
model has memorised the training data instead of learning general patterns.
Dropout and data augmentation are common remedies.

---

### Saving and loading weights

```python
# Save — state_dict() is an OrderedDict of all parameter tensors
torch.save(model.state_dict(), "best_model.pth")

# Load
model = SimpleCNN(in_channels=1, num_classes=10)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()
```

`state_dict()` only saves the weights, not the architecture. You must
re-create the model object with the same architecture before loading.
