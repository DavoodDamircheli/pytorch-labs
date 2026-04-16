# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The virtual environment is at `.venv/`. Always use `.venv/bin/python` / `.venv/bin/pip` when running commands directly.

## Common Commands

```bash
# Inspect loaded data tensors and their shapes
python load_data.py

# Run a quick CNN forward-pass smoke test
python -c "
import torch
from models.cnn import SimpleCNN
model = SimpleCNN(in_channels=1, num_classes=10)
print(model)
x = torch.randn(4, 1, 32, 32)
print('Output shape:', model(x).shape)
print('Params:', sum(p.numel() for p in model.parameters()))
"

# Train the CNN on MNIST (downloads dataset automatically on first run)
python train.py
python train.py --epochs 5 --lr 3e-4 --batch-size 128

# Regenerate the PDF docs from README.md
pandoc README.md -o doc/README.pdf --pdf-engine=pdflatex \
  -V geometry:margin=2.5cm -V fontsize=11pt \
  -V colorlinks=true --highlight-style=tango
```

## Project Structure

This is a PyTorch learning project. Each directory is a Python package with an `__init__.py`.

- **`data/dataset.py`** — `ParticleSimDataset(Dataset)`: wraps HDF5 simulation files into a PyTorch Dataset. Reads `setup.h5` once at init (shared geometry + material scalars), then loads one `tc_NNNNN.h5` timestep per `__getitem__`. Optionally loads matching `wall_NNNNN.h5` reaction forces.
- **`models/cnn.py`** — `SimpleCNN(nn.Module)`: two convolutional blocks (Conv2d → BatchNorm → ReLU → MaxPool) followed by a fully-connected classifier head with Dropout. Expects input `(B, C, H, W)`, outputs logits `(B, num_classes)`. Default: grayscale 32×32, 10 classes.
- **`train.py`** — full training loop for `SimpleCNN` on MNIST. Covers: data transforms, `CrossEntropyLoss`, Adam optimizer, `zero_grad` / `backward` / `step` cycle, `model.eval()` + `torch.no_grad()` for evaluation, and saving the best weights to `best_model.pth`.
- **`utils/`** — shared helpers (empty, to be filled as the project grows).
- **`load_data.py`** — standalone script that instantiates `ParticleSimDataset`, wraps it in a `DataLoader`, and prints all tensor shapes for the first batch.
- **`doc/README.pdf`** — PDF export of README.md, generated with pandoc + pdflatex.

## Dependencies

- `torch` — core PyTorch
- `torchvision` — datasets, transforms, pretrained models
- `h5py` — reading HDF5 simulation files
