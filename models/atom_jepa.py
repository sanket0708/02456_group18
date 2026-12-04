"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    def __init__(self, frame, folder, targets):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f"{self.frame.iloc[i].key}.npz") as d:
            return {
                "atomic_numbers": torch.tensor(d["z"], dtype=torch.long),
                "node_coordinates": torch.tensor(d["pos"], dtype=torch.float32),
                "y": torch.tensor(self.y[i]),
            }


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / "conformers"
        self.encoder = AtomJEPA.from_pretrained(
            cfg.checkpoint, device=device, precision=cfg.precision, cuequivariance=False
        )
        if cfg.freeze_encoder and cfg.unfreeze_epoch is not None:
            raise ValueError(
                "Cannot use permanent freezing and progressive unfreezing together"
            )
        self.encoder_frozen = bool(cfg.freeze_encoder or cfg.unfreeze_epoch is not None)
        self.encoder.set_grad_checkpointing(not self.encoder_frozen)
        self.encoder.requires_grad_(not self.encoder_frozen)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(
            self.encoder.device
        )

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def set_encoder_trainable(self, trainable: bool):
        self.encoder_frozen = not trainable
        self.encoder.requires_grad_(trainable)
        self.encoder.set_grad_checkpointing(trainable)
        self.encoder.train(self.training and trainable)

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(
            Conformers(frame, self.folder, targets),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.encoder.collate,
            num_workers=0,
        )

    def param_groups(self):
        groups = [
            {"params": list(self.readout.parameters()), "lr": self.cfg.readout_lr}
        ]
        if not self.cfg.freeze_encoder:
            groups.append(
                {"params": list(self.encoder.parameters()), "lr": self.cfg.encoder_lr}
            )
        return groups

    def forward(self, batch):
        return self.readout(
            self.encoder(batch)
        )  # Differentiable forward; do NOT use encoder.embed().
