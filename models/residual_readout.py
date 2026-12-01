from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.layers(x))


class ResidualMLPReadout(nn.Module):
    def __init__(self, in_dim, n_targets, hidden_dim=512,
                 num_layers=2, dropout=0.1):
        super().__init__()

        self.input_projection = nn.Linear(in_dim, hidden_dim)

        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout)
              for _ in range(num_layers)]
        )

        self.output = nn.Linear(hidden_dim, n_targets)

    def forward(self, x):
        x = self.input_projection(x)
        x = self.blocks(x)
        return self.output(x)
