"""Readout heads: map molecule embeddings [batch, in_dim] to predictions [batch, n_targets].

To add a head, write a class taking (in_dim, n_targets, **options), register it in
READOUTS and add conf/readout/<name>.yaml. Use it with e.g. readout=<name>."""

import torch
from torch import nn


class LinearReadout(nn.Module):
    def __init__(self, in_dim, n_targets):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_targets)

    def forward(self, x):
        return self.linear(x)


class MLPReadout(nn.Module):
    """num_layers Linear layers (including the output layer) with ReLU and dropout."""

    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], n_targets))

    def forward(self, x):
        return self.mlp(x)


class AttentionReadout(nn.Module):
    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        self.attention = nn.Linear(in_dim, 1, bias=False)
        nn.init.zeros_(self.attention.weight)
        self.mlp = MLPReadout(in_dim, n_targets, hidden_dim, num_layers, dropout)

    def forward(self, x):
        weights = self.attention(x).softmax(dim=1)
        x = (x * weights).sum(dim=1)
        return self.mlp(x)


class TransformerReadout(nn.Module):
    def __init__(
        self,
        in_dim,
        n_targets,
        hidden_dim=512,
        num_layers=3,
        dropout=0.1,
        nhead=4,
        transformer_layers=1,
        dim_feedforward=512,
    ):
        super().__init__()

        layer = nn.TransformerEncoderLayer(
            d_model=in_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.mlp = MLPReadout(in_dim, n_targets, hidden_dim, num_layers, dropout)

    def forward(self, x):
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.mlp(x)


class FusionReadout(nn.Module):
    def __init__(
        self,
        in_dim,
        n_targets,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3,
        pooling="attention",
    ):
        super().__init__()
        self.pooling = pooling
        if pooling == "attention":
            self.attention = nn.Linear(in_dim, 1, bias=False)
            nn.init.zeros_(self.attention.weight)
        elif pooling != "mean":
            raise ValueError(f"Unknown pooling: {pooling}")
        self.mlp = MLPReadout(in_dim * 2, n_targets, hidden_dim, num_layers, dropout)

    def forward(self, x):
        cls = x[:, 0, :]
        modalities = x[:, 1:, :]
        if self.pooling == "attention":
            weights = self.attention(modalities).softmax(dim=1)
            pooled = (modalities * weights).sum(dim=1)
        else:
            pooled = modalities.mean(dim=1)

        x = torch.cat((cls, pooled), dim=1)
        return self.mlp(x)


READOUTS = {
    "linear": LinearReadout,
    "mlp": MLPReadout,
    "attention": AttentionReadout,
    "transformer": TransformerReadout,
    "fusion": FusionReadout,
}


def build_readout(cfg, in_dim, n_targets):
    options = {k: v for k, v in cfg.items() if k != "type"}
    return READOUTS[cfg.type](in_dim, n_targets, **options)
