import numpy as np
import torch
import torch.nn as nn


def sample_boundary_initial_points(
    n_points: int = 400,
    t_max: float = 10.0,
    t_ambient: float = 300.0,
    t_gas: float = 950.0,
    seed: int = 202,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Sample initial (t=0), root (x=0), and hot tip (x=1) boundary conditions."""
    rng = np.random.default_rng(seed)

    # 1. Initial condition at t = 0 across interior blade volume
    x_ic = rng.uniform(0.0, 1.0, (n_points, 1))
    y_ic = rng.uniform(0.0, 0.4, (n_points, 1))
    z_ic = rng.uniform(0.0, 0.2, (n_points, 1))
    t_ic = np.zeros((n_points, 1))
    ic_pts = torch.tensor(np.hstack([x_ic, y_ic, z_ic, t_ic]), dtype=torch.float32)
    ic_temp = torch.full((n_points, 1), t_ambient, dtype=torch.float32)

    # 2. Cooler root boundary at x = 0
    x_root = np.zeros((n_points, 1))
    y_root = rng.uniform(0.0, 0.4, (n_points, 1))
    z_root = rng.uniform(0.0, 0.2, (n_points, 1))
    t_root = rng.uniform(0.0, t_max, (n_points, 1))
    root_pts = torch.tensor(np.hstack([x_root, y_root, z_root, t_root]), dtype=torch.float32)
    root_temp = torch.full((n_points, 1), t_ambient, dtype=torch.float32)

    # 3. Hot gas-exposed tip boundary at x = 1
    x_tip = np.ones((n_points, 1))
    y_tip = rng.uniform(0.0, 0.4, (n_points, 1))
    z_tip = rng.uniform(0.0, 0.2, (n_points, 1))
    t_tip = rng.uniform(0.0, t_max, (n_points, 1))
    tip_pts = torch.tensor(np.hstack([x_tip, y_tip, z_tip, t_tip]), dtype=torch.float32)
    tip_temp = torch.full((n_points, 1), t_gas, dtype=torch.float32)

    return {
        "ic": (ic_pts, ic_temp),
        "root": (root_pts, root_temp),
        "tip": (tip_pts, tip_temp),
    }


def compute_bc_ic_loss(
    model: nn.Module,
    bc_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute MSE loss for initial condition, root boundary, and hot tip boundary."""
    mse = nn.MSELoss()
    breakdown: dict[str, float] = {}
    total_bc_loss = torch.tensor(0.0, device=device)

    for name, (pts, target_temp) in bc_data.items():
        pts = pts.to(device)
        target_temp = target_temp.to(device)
        pred_temp = model(pts)
        loss = mse(pred_temp, target_temp)
        total_bc_loss = total_bc_loss + loss
        breakdown[name] = float(loss.item())

    return total_bc_loss, breakdown


if __name__ == "__main__":
    from week2_pinn_collocation import PINNHeatNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNHeatNet(hidden_dim=64, num_layers=4).to(device)
    bc_data = sample_boundary_initial_points(n_points=400)
    bc_loss, breakdown = compute_bc_ic_loss(model, bc_data, device)

    print("BC/IC Total Loss:", float(bc_loss.item()))
    print("Breakdown:", breakdown)