"""
train.py
========
Full training loop for SimpleCNN on the MNIST dataset.

MNIST is a collection of 70 000 handwritten digit images (28x28 grayscale),
split into 60 000 training and 10 000 test samples across 10 classes (0-9).
torchvision downloads it automatically on first run into data/mnist/.

Run:
    python train.py
    python train.py --epochs 5 --lr 0.001 --batch-size 64
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.cnn import SimpleCNN


# ---------------------------------------------------------------------------
# Hyperparameters (overridable via CLI arguments)
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser(description="Train SimpleCNN on MNIST")
    parser.add_argument("--epochs",     type=int,   default=10)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Adam learning rate")
    parser.add_argument("--device",     type=str,   default="auto",
                        help="'cpu', 'cuda', or 'auto'")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_dataloaders(batch_size: int):
    # transforms.Compose chains multiple transforms into one callable.
    # Every image goes through each transform in order.
    transform = transforms.Compose([
        # MNIST images are 28x28; resize to 32x32 so that after two
        # MaxPool2d(2x2) layers the spatial size is exactly 8x8, matching
        # the 64*8*8 = 4096 input expected by the classifier head.
        transforms.Resize((32, 32)),

        # Convert a PIL image (H, W) to a float tensor (C, H, W) and
        # rescale pixel values from [0, 255] to [0.0, 1.0].
        transforms.ToTensor(),

        # Normalise with MNIST's precomputed mean and std.
        # Each pixel becomes  (pixel - mean) / std, centring the data
        # around zero. This helps gradient descent converge faster.
        transforms.Normalize(mean=(0.1307,), std=(0.3081,)),
    ])

    # torchvision.datasets.MNIST downloads and caches the dataset locally.
    # train=True → 60 000 training images; train=False → 10 000 test images.
    train_dataset = datasets.MNIST(
        root="data/mnist", train=True,  download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="data/mnist", train=False, download=True, transform=transform
    )

    # DataLoader handles:
    #   - splitting the dataset into mini-batches (batch_size)
    #   - shuffling the training set each epoch (shuffle=True)
    #   - loading batches in parallel background workers (num_workers)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# One training epoch
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """Run a single pass over the entire training set.

    Returns
    -------
    avg_loss : float   mean loss over all batches
    accuracy : float   fraction of correctly classified samples
    """
    # model.train() turns ON dropout and sets BatchNorm to use the batch
    # statistics rather than the running statistics accumulated during eval.
    model.train()

    total_loss   = 0.0
    correct      = 0
    total        = 0

    for images, labels in loader:
        # Move tensors to the target device (CPU or GPU).
        images = images.to(device)   # (B, 1, 32, 32)
        labels = labels.to(device)   # (B,)

        # --- Forward pass ---
        logits = model(images)       # (B, 10) — raw scores, not probabilities

        # CrossEntropyLoss = log-softmax + negative log-likelihood in one step.
        # It expects raw logits (not softmax output) and integer class indices.
        loss = loss_fn(logits, labels)

        # --- Backward pass ---
        # Zero out gradients from the previous batch.  PyTorch accumulates
        # gradients by default, so this must be called before each backward().
        optimizer.zero_grad()

        # Compute gradients of the loss with respect to every learnable
        # parameter via the chain rule (backpropagation).
        loss.backward()

        # Update parameters: θ ← θ - lr * gradient  (Adam variant).
        # Adam adapts the learning rate per parameter using first and second
        # moment estimates of the gradient, making it robust to sparse or
        # noisy gradients.
        optimizer.step()

        # --- Metrics ---
        total_loss += loss.item() * images.size(0)  # un-average the mean loss
        predicted   = logits.argmax(dim=1)          # class with highest score
        correct    += (predicted == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Evaluation (no gradient computation)
# ---------------------------------------------------------------------------

def evaluate(model, loader, loss_fn, device):
    """Run inference over the test set without updating weights.

    Returns
    -------
    avg_loss : float
    accuracy : float
    """
    # model.eval() turns OFF dropout and switches BatchNorm to use the running
    # statistics (stable estimates built up during training).
    model.eval()

    total_loss = 0.0
    correct    = 0
    total      = 0

    # torch.no_grad() disables gradient tracking for all operations inside
    # the block. This saves memory and speeds up inference — we do not need
    # gradients when we are not updating weights.
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss   = loss_fn(logits, labels)

            total_loss += loss.item() * images.size(0)
            predicted   = logits.argmax(dim=1)
            correct    += (predicted == labels).sum().item()
            total      += labels.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = get_args()

    # --- Device ---
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}\n")

    # --- Data ---
    train_loader, test_loader = get_dataloaders(args.batch_size)
    print(
        f"Training samples : {len(train_loader.dataset):,}\n"
        f"Test samples     : {len(test_loader.dataset):,}\n"
        f"Batch size       : {args.batch_size}\n"
    )

    # --- Model ---
    # in_channels=1 for grayscale MNIST; num_classes=10 for digits 0-9.
    model = SimpleCNN(in_channels=1, num_classes=10).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters : {total_params:,}\n")

    # --- Loss function ---
    # nn.CrossEntropyLoss combines log-softmax and NLL loss.  It is the
    # standard choice for multi-class classification.
    loss_fn = nn.CrossEntropyLoss()

    # --- Optimizer ---
    # torch.optim.Adam updates each parameter with an adaptive learning rate.
    # model.parameters() passes all learnable tensors to the optimizer so it
    # knows which parameters to update during optimizer.step().
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- Training loop ---
    print(f"{'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  {'Test Loss':>9}  {'Test Acc':>8}")
    print("-" * 55)

    best_test_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, loss_fn, device
        )

        print(
            f"{epoch:>5}  {train_loss:>10.4f}  {train_acc:>8.2%}  "
            f"{test_loss:>9.4f}  {test_acc:>7.2%}"
        )

        # Save the model weights whenever test accuracy improves.
        # state_dict() returns a dict of all learnable parameter tensors.
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), "best_model.pth")

    print(f"\nBest test accuracy: {best_test_acc:.2%}")
    print("Weights saved to best_model.pth")


if __name__ == "__main__":
    main()
