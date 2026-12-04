"""E5: Atom-JEPA embeddings + 2D molecular features."""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from omegaconf import OmegaConf

from models.atom_jepa import AtomJEPAModel, Conformers
from models.baselines import FEATURIZERS, load_features
from models.readouts import build_readout


class HybridConformers(Dataset):
    def __init__(self, frame, folder, targets, X):
        self.structures = Conformers(frame, folder, targets)
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        if len(self.structures) != len(self.X):
            raise ValueError("Feature/conformer mismatch")

    def __len__(self):
        return len(self.structures)

    def __getitem__(self, i):
        item = self.structures[i]
        item["features"] = self.X[i]
        return item


class HybridAtomJEPAModel(AtomJEPAModel):
    """Trainable Atom-JEPA encoder with a fused readout."""

    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__(cfg, readout, n_targets, data_dir, device)
        self.feature_folder = data_dir / "features"

        options = {
            "rdkit": ("rdkit",),
            "morgan": ("morgan",),
            "both": ("morgan", "rdkit"),
        }
        if cfg.feature_sources not in options:
            raise ValueError(f"Invalid feature_sources: {cfg.feature_sources!r}")
        self.sources = options[cfg.feature_sources]
        self.kwargs = {
            n: OmegaConf.to_container(cfg[n]) if n in cfg else {} for n in self.sources
        }
        self.feature_dim = sum(
            len(FEATURIZERS[n]("C", **self.kwargs[n])) for n in self.sources
        )
        self.readout = build_readout(
            readout,
            self.encoder.embedding_dim + self.feature_dim,
            n_targets,
        ).to(self.device)
        print(
            "Hybrid feature dimensions:",
            self.encoder.embedding_dim,
            "+",
            self.feature_dim,
            flush=True,
        )

    def features(self, frame):
        blocks = []
        for name in self.sources:
            x = load_features(
                frame,
                name,
                self.kwargs[name],
                self.feature_folder,
                self.cfg.feature_workers,
            )

            # RDKit descriptors are already normalized.
            # Log-transform Morgan counts to reduce scale.
            if name == "morgan":
                x = np.log1p(x)

            blocks.append(np.asarray(x, dtype=np.float32))

        X = np.concatenate(blocks, axis=1)
        if not np.isfinite(X).all():
            raise ValueError("Nonfinite molecular features")
        return X

    def loader(self, frame, targets, batch_size, shuffle=False):
        X = self.features(frame)

        dataset = HybridConformers(frame, self.folder, targets, X)

        def collate(samples):
            structural = [
                {k: v for k, v in sample.items() if k != "features"}
                for sample in samples
            ]

            batch = self.encoder.collate(structural)

            batch["features"] = torch.stack([sample["features"] for sample in samples])

            return batch
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=0,
        )

    def forward(self, batch):
        structural = {k: v for k, v in batch.items() if k != "features"}

        embedding = self.encoder(structural)

        features = batch["features"].to(self.device)

        fused = torch.cat(
            [embedding.float(), features.float()],
            dim=-1,
        )
        return self.readout(fused)
