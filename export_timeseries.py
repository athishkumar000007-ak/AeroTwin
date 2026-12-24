import json
from pathlib import Path
import numpy as np
import torch

from week2_pinn_collocation import PINNHeatNet


def build_blade_grid(
    nx: int = 16,
    ny: int = 8,
    nz: int = 6,
    t_eval: float = 0.0,
) -> np.ndarray:
    """Create (x, y, z, t) evaluation grid for a single time snapshot."""
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 0.4, ny)
    zs = np.linspace(0.0, 0.2, nz)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    tt = np.full_like(xx, t_eval)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel(), tt.ravel()]).astype(np.float32)


def export_timeseries_json(
    checkpoint_path: Path = Path("pinn_heat_week2.pt"),
    output_path: Path = Path("heatmap_timeseries.json"),
    time_steps: list[float] | None = None,
) -> None:
    """Export predicted 3D temperature snapshots across multiple time steps."""
    if time_steps is None:
        time_steps = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path.resolve()}. Run week2_pinn_collocation.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNHeatNet(hidden_dim=64, num_layers=4).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    all_frames = []
    global_min = float("inf")
    global_max = float("-inf")

    for t_val in time_steps:
        grid_pts = build_blade_grid(t_eval=t_val)
        with torch.no_grad():
            preds = model(torch.tensor(grid_pts, device=device)).cpu().numpy().ravel()

        global_min = min(global_min, float(preds.min()))
        global_max = max(global_max, float(preds.max()))
        all_frames.append((t_val, grid_pts, preds))

    span = max(global_max - global_min, 1e-6)
    frames_payload = []

    for t_val, grid_pts, preds in all_frames:
        points = [
            {
                "x": float(grid_pts[i, 0]),
                "y": float(grid_pts[i, 1]),
                "z": float(grid_pts[i, 2]),
                "temperature": float(preds[i]),
                "normalized": float((preds[i] - global_min) / span),
            }
            for i in range(len(preds))
        ]
        frames_payload.append({"time": float(t_val), "points": points})

    payload = {
        "time_steps": [float(t) for t in time_steps],
        "temp_min": global_min,
        "temp_max": global_max,
        "frames": frames_payload,
    }

    output_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Exported {len(time_steps)} time steps -> {output_path.resolve()}")
    print(f"Global T range: {global_min:.2f} to {global_max:.2f}")


if __name__ == "__main__":
    export_timeseries_json()