"""
Quick demo: load simulation data from data/ and inspect the first sample.
Run with:  python load_data.py
"""

from torch.utils.data import DataLoader
from data.dataset import ParticleSimDataset

DATA_DIR = "data"

dataset = ParticleSimDataset(DATA_DIR, load_wall=True)
print(f"Timesteps found: {len(dataset)}")

loader = DataLoader(dataset, batch_size=1, shuffle=False)

sample = next(iter(loader))

print("\n--- Sample keys and tensor shapes ---")
for key, val in sample.items():
    if hasattr(val, "shape"):
        print(f"  {key:30s} {tuple(val.shape)}  dtype={val.dtype}")
    else:
        print(f"  {key:30s} {val}")
