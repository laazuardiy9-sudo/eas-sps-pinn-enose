"""
Bagian 3 — P2: Inverse Problem — Concentration Estimation with Physics Residual (UCI 322)

Tasks (PDF Section 5.3):
  3.1 Implement MOXArray.residual and `part3(...)`. Labels sampled as sequential 200 s blocks
      from training range (last 20% of training range reserved as validation; NEVER touch test labels).
  3.2 Run grid: label_fraction in {1.0, 0.1, 0.03} x lambda in {0, 1e-3, 1e-2, 1e-1, 1} x 3 seeds (2026, 2027, 2028).
  3.3 Compare against 2 baselines: (a) pointwise physics-only inversion, (b) data-only network (lambda=0).
  3.4 Metrics on test set: RMSE (ppm), R^2 per gas, and effective lag (s) via cross-correlation peak.

Output schema (Lampiran A):
  results/part3_results.json:
  {
    "<frac>_<lambda>": {
      "rmse_ppm": [CO, C2H4],
      "r2": [CO, C2H4],
      "lag_s": [CO, C2H4],
      "seeds": [2026, 2027, 2028]
    },
    "physics_only": {...}
  }
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from eas_data import cache_322
from eas_physics import MOXArray
from enose_sps import dsp

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEEDS = [2026, 2027, 2028]


class ConcentrationEstimator(nn.Module):
    """Windowed MLP/1D estimator mapping (2H + 1) s sensor window -> [c_X, c_E] >= 0."""

    def __init__(self, n_sensors: int = 15, half_win: int = 15, hidden: int = 128) -> None:
        super().__init__()
        in_dim = (2 * half_win + 1) * n_sensors
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
            nn.Softplus(),
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        return self.net(x_win.reshape(x_win.shape[0], -1))


def part3(
    mixture: str = "ethylene_CO",
    half_win: int = 15,
    save_json: bool = True,
) -> Dict[str, Any]:
    """
    Starter framework for Bagian 3 (P2 Inverse Problem).
    Anggota UCI 322 melengkapi grid training {1, 0.1, 0.03} x {0, 1e-3, 1e-2, 1e-1, 1} x 3 seeds,
    validasi 20% akhir data latih, baseline pointwise physics_only, dan evaluasi RMSE/R^2/lag_s.
    """
    cached = cache_322(mixture=mixture)
    t = cached["time"]
    cond = cached["conductance"]
    good_idx = [i for i in range(16) if not ("co" in mixture.lower() and i == 1)]
    y_all = np.log(np.maximum(cond[:, good_idx], 1e-6))

    # Compute Savitzky-Golay derivative dy_i/dt per sensor for residual Eq. (5)
    dy_all = np.column_stack(
        [dsp.savgol_filter(y_all[:, j], window_length=15, polyorder=2, deriv=1, delta=1.0) for j in range(y_all.shape[1])]
    )

    # TODO (Anggota UCI 322):
    # 1. Load frozen Bagian 2 MOXArray parameters.
    # 2. Split [1200, 24000) into 80% train and 20% validation; keep [24000, end] strictly for test evaluation.
    # 3. Sample contiguous 200 s label blocks for label fractions {1.0, 0.1, 0.03}.
    # 4. Run 3 seeds [2026, 2027, 2028] across lambda in [0, 1e-3, 1e-2, 1e-1, 1] + pointwise physics_only baseline.
    # 5. Populate results/part3_results.json matching Lampiran A schema.
    results: Dict[str, Any] = {
        "status": "starter_ready_todo_grid_and_baseline",
        "n_samples": int(t.size),
        "n_sensors": len(good_idx),
        "dy_shape": list(dy_all.shape),
        "seeds": SEEDS,
    }

    if save_json:
        out_path = ROOT / "results" / "part3_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    part3()
