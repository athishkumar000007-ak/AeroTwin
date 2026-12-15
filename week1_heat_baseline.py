from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def normalize_coords(coords: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Scale values into [-1, 1] for stable neural network training."""
    span = np.where((maxs - mins) == 0, 1.0, maxs - mins)
    return 2.0 * (coords - mins) / span - 1.0


def scale_temperature(temp: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    """Scale temperature values into [0, 1] for balanced loss gradients."""
    span = max(t_max - t_min, 1e-8)
    return (temp - t_min) / span


def unscale_temperature(temp_scaled: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    """Convert scaled [0, 1] temperature predictions back to Kelvin."""
    span = max(t_max - t_min, 1e-8)
    return temp_scaled * span + t_min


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
    """Create normalized (x, y, z, t) inputs and scaled sample temperatures."""
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, (n_points, 1))
    y = rng.uniform(0.0, 0.4, (n_points, 1))
    z = rng.uniform(0.0, 0.2, (n_points, 1))
    t = rng.uniform(0.0, 10.0, (n_points, 1))

    raw_inputs = np.hstack([x, y, z, t])
    mins = raw_inputs.min(axis=0)
    maxs = raw_inputs.max(axis=0)
    # Normalize all features (x, y, z, t) to [-1, 1] for stable neural network training
    norm_inputs = normalize_coords(raw_inputs, mins, maxs)

    # Smooth thermal gradient: hotter near x=1 and as t increases
    temp_kelvin = 300.0 + 450.0 * x * (1.0 - np.exp(-0.3 * t)) - 50.0 * y
    t_min = float(temp_kelvin.min())
    t_max = float(temp_kelvin.max())
    temp_scaled = scale_temperature(temp_kelvin, t_min, t_max)

    return {
        "x_train": torch.tensor(norm_inputs, dtype=torch.float32),
        "t_train": torch.tensor(temp_scaled, dtype=torch.float32),
        "t_raw_kelvin": temp_kelvin,
        "mins": mins,
        "maxs": maxs,
        "t_min": t_min,
        "t_max": t_max,
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = make_week1_dummy_data()

    x_train = data["x_train"].to(device)
    t_train = data["t_train"].to(device)

    model = HeatBaseNet(hidden_dim=64, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    checkpoint_path = Path("best_heat_baseline.pt")

    for epoch in range(1, 501):
        model.train()
        optimizer.zero_grad()
        pred_scaled = model(x_train)
        loss = loss_fn(pred_scaled, t_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        current_loss = float(loss.item())
        if current_loss < best_loss:
            best_loss = current_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "t_min": data["t_min"],
                    "t_max": data["t_max"],
                    "mins": data["mins"],
                    "maxs": data["maxs"],
                },
                checkpoint_path,
            )

        if epoch % 100 == 0:
            with torch.no_grad():
                pred_kelvin = unscale_temperature(
                    pred_scaled.detach().cpu().numpy(), data["t_min"], data["t_max"]
                )
                mae_kelvin = float(np.mean(np.abs(pred_kelvin - data["t_raw_kelvin"])))

            print(
                f"Epoch {epoch:3d} | Scaled MSE: {current_loss:.6f} | "
                f"Train MAE: {mae_kelvin:.2f} K"
            )

    print(f"Saved best checkpoint -> {checkpoint_path.resolve()} (Best Scaled MSE: {best_loss:.6f})")