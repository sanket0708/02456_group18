"""Pretrained MoLFormer SMILES encoder with a CYP prediction readout."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from models.readouts import build_readout


class SMILESDataset(Dataset):
    def __init__(self, frame, targets):
        self.smiles = frame['canonical_smiles'].astype(str).tolist()
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        return {'smiles': self.smiles[i],
                'y': torch.tensor(self.y[i], dtype=torch.float32)}


class MoLFormerModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self._device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.checkpoint,
            trust_remote_code=True
        )
        self.encoder = AutoModel.from_pretrained(
            cfg.checkpoint,
            trust_remote_code=True
        ).to(self._device)

        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(
            readout, 768, n_targets
        ).to(self._device)

    @property
    def device(self):
        return self._device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def collate(self, samples):
        encoded = self.tokenizer(
            [sample['smiles'] for sample in samples],
            padding=True,
            truncation=True,
            max_length=self.cfg.max_length,
            return_tensors='pt'
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        encoded['y'] = torch.stack(
            [sample['y'] for sample in samples]
        )
        return encoded

    def loader(self, frame, targets, batch_size, shuffle=False):
        dataset = SMILESDataset(frame, targets)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate,
            num_workers=0
        )

    def param_groups(self):
        groups = [
            {'params': list(self.readout.parameters()),
             'lr': self.cfg.readout_lr}
        ]
        if not self.cfg.freeze_encoder:
            groups.append({
                'params': list(self.encoder.parameters()),
                'lr': self.cfg.encoder_lr
            })
        return groups

    def forward(self, batch):
        inputs = {
            key: value for key, value in batch.items()
            if key != 'y'
        }
        outputs = self.encoder(**inputs)
        return self.readout(outputs.pooler_output)
