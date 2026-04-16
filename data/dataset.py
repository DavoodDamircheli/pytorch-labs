"""
ParticleSimDataset
==================
Loads particle simulation data from HDF5 files produced by the pytorch-labs
simulation pipeline.

File roles
----------
setup.h5    – one-time geometry & material properties for each particle group
tc_NNNNN.h5 – per-timestep state  (CurrPos, vel, acc, force, Connectivity)
wall_NNNNN.h5 – per-timestep wall reaction forces  (optional)

Each dataset item is a dict of torch.Tensors representing a single timestep.
"""

import os
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


# Node-level features to pull from setup.h5 (shape: [N, *])
_SETUP_NODE_FIELDS = ["Pos", "Vol", "disp", "vel", "acc", "extforce"]

# Node-level state fields present in every tc_NNNNN.h5
_STATE_NODE_FIELDS = ["CurrPos", "vel", "acc", "force"]


class ParticleSimDataset(Dataset):
    """Dataset over timestep snapshots of a particle simulation.

    Parameters
    ----------
    data_dir : str | Path
        Directory that contains setup.h5 and one or more tc_NNNNN.h5 files.
    particle_group : str
        HDF5 group name for the particle body (default: "P_00000").
    load_wall : bool
        If True, also load wall reaction forces from wall_NNNNN.h5 when
        a matching file exists alongside each tc file.
    """

    def __init__(
        self,
        data_dir: str | Path,
        particle_group: str = "P_00000",
        load_wall: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.group = particle_group
        self.load_wall = load_wall

        # Discover all timestep files, sorted by step number
        self.tc_files = sorted(self.data_dir.glob("tc_*.h5"))
        if not self.tc_files:
            raise FileNotFoundError(f"No tc_*.h5 files found in {self.data_dir}")

        # Load setup once — shared across all timesteps
        setup_path = self.data_dir / "setup.h5"
        if not setup_path.exists():
            raise FileNotFoundError(f"setup.h5 not found in {self.data_dir}")
        self.setup = self._load_setup(setup_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_setup(self, path: Path) -> dict[str, torch.Tensor]:
        """Read geometry and material scalars from setup.h5."""
        out = {}
        with h5py.File(path, "r") as f:
            grp = f[self.group]

            # Node features
            for field in _SETUP_NODE_FIELDS:
                if field in grp:
                    out[field] = torch.tensor(grp[field][:], dtype=torch.float32)

            # Connectivity / edge index  [2, E]
            if "Connectivity" in grp:
                conn = torch.tensor(grp["Connectivity"][:], dtype=torch.long)
                out["edge_index"] = conn.t().contiguous()  # [2, E]

            # Scalar material properties  (shape (1,1) → scalar)
            scalar_keys = [
                k for k, v in grp.items()
                if isinstance(v, h5py.Dataset) and v.shape in [(1, 1), (1,)]
            ]
            for k in scalar_keys:
                out[k] = torch.tensor(grp[k][()].item(), dtype=torch.float32)

        return out

    def _load_timestep(self, tc_path: Path) -> dict[str, torch.Tensor]:
        """Read per-timestep node states from tc_NNNNN.h5."""
        out = {}
        with h5py.File(tc_path, "r") as f:
            grp = f[self.group]
            for field in _STATE_NODE_FIELDS:
                if field in grp:
                    out[field] = torch.tensor(grp[field][:], dtype=torch.float32)

            if "Connectivity" in grp:
                conn = torch.tensor(grp["Connectivity"][:], dtype=torch.long)
                out["edge_index"] = conn.t().contiguous()

        return out

    def _load_wall(self, wall_path: Path) -> dict[str, torch.Tensor]:
        """Read wall reaction data from wall_NNNNN.h5."""
        with h5py.File(wall_path, "r") as f:
            return {
                "wall_reaction": torch.tensor(f["reaction"][:], dtype=torch.float32),
                "wall_info": torch.tensor(f["wall_info"][:], dtype=torch.float32),
            }

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.tc_files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tc_path = self.tc_files[idx]

        sample = {**self.setup}           # shared geometry / material props
        sample.update(self._load_timestep(tc_path))
        sample["timestep_file"] = str(tc_path.name)

        if self.load_wall:
            wall_path = tc_path.parent / tc_path.name.replace("tc_", "wall_")
            if wall_path.exists():
                sample.update(self._load_wall(wall_path))

        return sample
