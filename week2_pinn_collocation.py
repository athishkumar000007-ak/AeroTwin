import numpy as np
import torch
import torch.nn as nn


def sample_collocation_points(
    n_points: int = 2000,
    bounds: tuple[tuple[float, float], ...] = (
        (0.0, 1.0),
        (0.0, 0.4),
        (0.0, 0.2),
        (0.0, 10.0),
    ),
    seed: int = 101,
) -> torch.Tensor:
    """Sample interior (x, y, z, t) collocation points for physics enforcement."""
    rng = np.random.default_rng(seed)
    cols = [rng.uniform(low, high, (n_points, 1)) for (low, high) in bounds]
    pts = np.hstack(cols).astype(np.float32)
    return torch.tensor(pts, dtype=torch.float32, requires_grad=True)


class PINNHeatNet(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coords_xyt: torch.Tensor) -> torch.Tensor:
        return self.net(coords_xyt)


if __name__ == "__main__":
    colloc = sample_collocation_points(n_points=2000)
    model = PINNHeatNet(hidden_dim=64, num_layers=4)
    pred_temp = model(colloc)

    print("Collocation shape:", tuple(colloc.shape))
    print("Predicted T shape:", tuple(pred_temp.shape))
    print(
        "Sample T range:",
        float(pred_temp.min().item()),
        "to",
        float(pred_temp.max().item()),
    )