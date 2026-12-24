import json
from pathlib import Path
import numpy as np
import torch

from week2_pinn_collocation import PINNHeatNet


def build_blade_grid(
    nx: int = 16,
    ny: int = 8,
    nz: int = 6,
    t_eval: float = 10.0,
) -> np.ndarray:
    """Create (x, y, z, t) evaluation points across the turbine blade volume."""
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 0.4, ny)
    zs = np.linspace(0.0, 0.2, nz)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    tt = np.full_like(xx, t_eval)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel(), tt.ravel()]).astype(np.float32)


def export_heatmap_json(
    checkpoint_path: Path = Path("pinn_heat_week2.pt"),
    output_path: Path = Path("heatmap_data.json"),
    t_eval: float = 10.0,
) -> None:
    """Load trained PINN checkpoint and export predicted temperature heatmap JSON."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path.resolve()}. Run week2_pinn_collocation.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNHeatNet(hidden_dim=64, num_layers=4).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    grid_pts = build_blade_grid(t_eval=t_eval)
    with torch.no_grad():
        coords_tensor = torch.tensor(grid_pts, device=device)
        preds = model(coords_tensor).cpu().numpy().ravel()

    temp_min = float(preds.min())
    temp_max = float(preds.max())
    span = max(temp_max - temp_min, 1e-6)

    points = [
        {
            "x": float(grid_pts[i, 0]),
            "y": float(grid_pts[i, 1]),
            "z": float(grid_pts[i, 2]),
            "t": float(grid_pts[i, 3]),
            "temperature": float(preds[i]),
            "normalized": float((preds[i] - temp_min) / span),
        }
        for i in range(len(preds))
    ]

    payload = {
        "time": float(t_eval),
        "count": len(points),
        "temp_min": temp_min,
        "temp_max": temp_max,
        "points": points,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {len(points)} grid points -> {output_path.resolve()}")
    print(f"Predicted T range: {temp_min:.2f} to {temp_max:.2f}")


if __name__ == "__main__":
    export_heatmap_json()