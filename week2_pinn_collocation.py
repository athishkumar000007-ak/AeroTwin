from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from boundary_conditions import compute_bc_ic_loss, sample_boundary_initial_points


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


def compute_heat_derivatives(
    model: nn.Module,
    coords_xyt: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute dT/dt and second spatial derivatives (d2T/dx2, d2T/dy2, d2T/dz2)."""
    temp = model(coords_xyt)

    grads = torch.autograd.grad(
        outputs=temp,
        inputs=coords_xyt,
        grad_outputs=torch.ones_like(temp),
        create_graph=True,
        retain_graph=True,
    )[0]

    dT_dx = grads[:, 0:1]
    dT_dy = grads[:, 1:2]
    dT_dz = grads[:, 2:3]
    dT_dt = grads[:, 3:4]

    d2T_dx2 = torch.autograd.grad(
        outputs=dT_dx,
        inputs=coords_xyt,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True,
        retain_graph=True,
    )[0][:, 0:1]

    d2T_dy2 = torch.autograd.grad(
        outputs=dT_dy,
        inputs=coords_xyt,
        grad_outputs=torch.ones_like(dT_dy),
        create_graph=True,
        retain_graph=True,
    )[0][:, 1:2]

    d2T_dz2 = torch.autograd.grad(
        outputs=dT_dz,
        inputs=coords_xyt,
        grad_outputs=torch.ones_like(dT_dz),
        create_graph=True,
        retain_graph=True,
    )[0][:, 2:3]

    return {
        "temp": temp,
        "dT_dt": dT_dt,
        "d2T_dx2": d2T_dx2,
        "d2T_dy2": d2T_dy2,
        "d2T_dz2": d2T_dz2,
    }


def compute_heat_pde_loss(
    model: nn.Module,
    coords_xyt: torch.Tensor,
    alpha: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PDE residual tensor and mean squared physics loss."""
    derivs = compute_heat_derivatives(model, coords_xyt)
    laplacian = derivs["d2T_dx2"] + derivs["d2T_dy2"] + derivs["d2T_dz2"]
    residual = derivs["dT_dt"] - alpha * laplacian
    pde_loss = torch.mean(residual**2)
    return residual, pde_loss


def train_pinn(
    epochs: int = 500,
    lr: float = 1e-3,
    alpha: float = 0.05,
    bc_weight: float = 1e-3,
    checkpoint_path: Path = Path("pinn_heat_week2.pt"),
) -> PINNHeatNet:
    """Train PINNHeatNet using combined PDE residual loss and BC/IC losses."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNHeatNet(hidden_dim=64, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    colloc_pts = sample_collocation_points(n_points=1500).to(device)
    bc_data = sample_boundary_initial_points(n_points=300)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        residual, pde_loss = compute_heat_pde_loss(model, colloc_pts, alpha=alpha)
        bc_loss, breakdown = compute_bc_ic_loss(model, bc_data, device)

        total_loss = pde_loss + bc_weight * bc_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % 100 == 0 or epoch == 1:
            mean_abs_res = float(residual.abs().mean().item())
            print(
                f"Epoch {epoch:3d}/{epochs} | Total: {total_loss.item():.4f} | "
                f"PDE: {pde_loss.item():.6f} | BC/IC: {bc_loss.item():.2f} | "
                f"|res|: {mean_abs_res:.4f} | parts: {breakdown}"
            )

    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved checkpoint -> {checkpoint_path.resolve()}")
    return model


if __name__ == "__main__":
    train_pinn(epochs=500, lr=1e-3, alpha=0.05, bc_weight=1e-3)