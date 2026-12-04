import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from models.baselines import Features
from models.readouts import build_readout


class MolJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()

        self.cfg = cfg
        path = data_dir / "features" / cfg.cache

        with np.load(path, allow_pickle=False) as cache:
            metadata = json.loads(cache["metadata"].item())

            keys = cache["keys"]
            self.smiles = cache["smiles"]
            self.splits = cache["splits"]

            if cfg.representation == "cls":
                self.X = cache["cls"]

            elif cfg.representation == "mean_predictions":
                self.X = cache["predictions"].mean(axis=1)

            elif cfg.representation == "predictions":
                self.X = cache["predictions"]

            elif cfg.representation == "cls_predictions":
                self.X = np.concatenate(
                    (cache["cls"][:, None, :], cache["predictions"]), axis=1
                )

            else:
                raise ValueError(f"Unknown representation: {cfg.representation}")

        for name, expected in metadata["split_sha256"].items():
            actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()

            if actual != expected:
                raise ValueError(f"Embedding cache is outdated: {name}")

        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate keys in Mol-JEPA cache")

        shapes = {"predictions": (12, 512), "cls_predictions": (13, 512)}
        if self.X.shape != (len(keys), *shapes.get(cfg.representation, (512,))):
            raise ValueError(f"Invalid feature shape: {self.X.shape}")
        if not np.isfinite(self.X).all():
            raise ValueError("Nonfinite Mol-JEPA features")

        self.index = {key: i for i, key in enumerate(keys)}

        self.readout = build_readout(readout, self.X.shape[-1], n_targets).to(device)
        self.normalization = cfg.get("normalization", "none")

        if self.normalization not in ("none", "l2", "standard"):
            raise ValueError(f"Unknown normalization: {self.normalization}")

        if self.normalization == "standard":
            shape = self.X.shape[1:]

            self.register_buffer("feature_mean", torch.zeros(shape, device=device))

            self.register_buffer("feature_std", torch.ones(shape, device=device))

        print(f"Mol-JEPA: {len(keys)} molecules, {cfg.representation}, {metadata['revision']}")

    @property
    def device(self):
        return next(self.parameters()).device

    def fit_preprocessing(self, train):
        if self.normalization != "standard":
            return

        if train.empty or not train["split"].eq("train").all():
            raise ValueError("Standardization requires training molecules only")

        X = self.features(train.drop_duplicates(subset="key"))

        mean = X.mean(axis=0, dtype=np.float64)
        std = np.maximum(X.std(axis=0, dtype=np.float64), 1e-6)
        self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feature_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def features(self, frame):
        indices = np.array([self.index[key] for key in frame.key], dtype=np.int64)

        if not np.array_equal(self.smiles[indices], frame.SMILES.to_numpy()):
            raise ValueError("SMILES do not match cached embeddings")

        if not np.array_equal(self.splits[indices], frame.split.to_numpy()):
            raise ValueError("Molecule split does not match cache")

        return self.X[indices]

    def loader(self, frame, targets, batch_size, shuffle=False):
        X = self.features(frame)

        y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

        return DataLoader(Features(X, y), batch_size=batch_size, shuffle=shuffle)

    def param_groups(self):
        return [{"params": list(self.readout.parameters()), "lr": self.cfg.readout_lr}]

    def forward(self, batch):
        x = batch["features"].to(self.device)

        if self.normalization == "l2":
            x = nn.functional.normalize(x, p=2, dim=-1, eps=1e-6)

        elif self.normalization == "standard":
            x = (x - self.feature_mean) / self.feature_std

        return self.readout(x)
