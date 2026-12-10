import numpy as np
import torch
import torch.nn as nn


def normalize_coords(coords: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Scale values into [-1, 1] for stable neural network training."""
    span = np.where((maxs - mins) == 0, 1.0, maxs - mins)
    return 2.0 * (coords - mins) / span - 1.0


class HeatBaseNet(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        return self.net(xyt)


def make_week1_dummy_data(n_points: int = 500):
    """Create temporary (x, y, z, t) points and smooth sample temperatures for Week 1 testing."""
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, (n_points, 1))
    y = rng.uniform(0.0, 0.4, (n_points, 1))
    z = rng.uniform(0.0, 0.2, (n_points, 1))
    t = rng.uniform(0.0, 10.0, (n_points, 1))

    raw_inputs = np.hstack([x, y, z, t])
    mins = raw_inputs.min(axis=0)
    maxs = raw_inputs.max(axis=0)

    norm_inputs = normalize_coords(raw_inputs, mins, maxs)
    # Sample smooth thermal gradient: hotter near x=1 and as t increases
    temp = 300.0 + 450.0 * x * (1.0 - np.exp(-0.3 * t)) - 50.0 * y

    return (
        torch.tensor(norm_inputs, dtype=torch.float32),
        torch.tensor(temp, dtype=torch.float32),
        mins,
        maxs,
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, t_train, mins, maxs = make_week1_dummy_data()
    x_train, t_train = x_train.to(device), t_train.to(device)

    model = HeatBaseNet(hidden_dim=64, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(1, 501):
        optimizer.zero_grad()
        pred = model(x_train)
        loss = loss_fn(pred, t_train)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch:3d} | MSE Loss: {loss.item():.2f}")