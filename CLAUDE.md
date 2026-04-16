# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure

This is a PyTorch learning project organized into three packages:

- **`models/`** — neural network architecture definitions
- **`data/`** — dataset classes, data loading, and preprocessing
- **`utils/`** — shared helpers (e.g. training loops, metrics, visualization)

Each directory is a Python package with an `__init__.py`.

## Dependencies

- `torch` — core PyTorch library
- `torchvision` — datasets, transforms, and pretrained models
