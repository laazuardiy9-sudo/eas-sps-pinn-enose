"""
Bagian 2 — P1: System Identification via Differentiable ODE Simulation (UCI 322)

Tasks (PDF Section 5.2):
  2.1 Use chamber_response (Eq. 2) and MOXArray.simulate (Eq. 3).
  2.2 Train {g0, kX, kE, beta, tau+, tau-} per sensor with multiple shooting:
      random windows of length W seconds in [1200, 24000) s; test ONLY in [24000, end] s.
  2.3 Report R^2 per sensor on train & test (free-run reinitialized every 1000 s).
  2.4 Ablations: (a) symmetric vs asymmetric tau, (b) with vs without chamber, (c) two W values.
  2.5 Plot 1000 s test slice and diagnose sensors with low test R^2.

Output schema (Lampiran A):
  results/part2_metrics.json:
  {
    "channels": [...],
    "r2_train": [...],
    "r2_test": [...],
    "tau_up": [...],
    "tau_down": [...],
    "beta": [...],
    "ablation": {"symmetric": {...}, "no_chamber": {...}, "W": {...}}
  }
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import numpy as np
import torch

from eas_data import cache_322
from eas_physics import MOXArray, chamber_response

ROOT = pathlib.Path(__file__).resolve().parents[2]


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def run_part2(
    mixture: str = "ethylene_CO",
    window_w: int = 300,
    steps: int = 600,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Starter pipeline for Bagian 2 (P1 System Identification).
    Anggota UCI 322 melengkapi loop multiple shooting, evaluasi 1000 s free-run, dan ablasi.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    cached = cache_322(mixture=mixture)
    t = cached["time"]
    sp = cached["setpoint"]
    cond = cached["conductance"]

    # Exclude faulty channel 2 (0-based index 1) on ethylene_CO
    good_idx = [i for i in range(16) if not ("co" in mixture.lower() and i == 1)]
    channels = [f"ch{i + 1}" for i in good_idx]
    y_all = np.log(np.maximum(cond[:, good_idx], 1e-6))

    train_mask = (t >= 1200.0) & (t < 24000.0)
    test_mask = t >= 24000.0

    # Prepare chamber concentration on train segment
    c_in_train = torch.tensor(sp[train_mask], dtype=torch.float32)
    y_train = torch.tensor(y_all[train_mask], dtype=torch.float32)

    with torch.no_grad():
        c_ch_train = chamber_response(c_in_train, tau_c=12.0, td=0.0, ts=1.0)

    model = MOXArray(n_sensors=len(good_idx), tau_min=2.0, asymmetric_tau=True)
    opt = torch.optim.Adam(model.parameters(), lr=5e-2)

    n_train = y_train.shape[0]
    batch_size = 16
    for _ in range(steps):
        opt.zero_grad()
        starts = np.random.randint(0, max(1, n_train - window_w), size=batch_size)
        c_x_b = torch.stack([c_ch_train[s : s + window_w, 0] for s in starts])
        c_e_b = torch.stack([c_ch_train[s : s + window_w, 1] for s in starts])
        y_gt_b = torch.stack([y_train[s : s + window_w, :] for s in starts])
        y_pred_b = model.simulate(c_x_b, c_e_b, y_gt_b[:, 0, :], ts=1.0)
        loss = torch.mean((y_pred_b - y_gt_b) ** 2)
        loss.backward()
        opt.step()

    # Evaluate free-run reinitialized every 1000 s on train & test
    def eval_freerun(sp_seg: np.ndarray, y_seg: np.ndarray) -> List[float]:
        with torch.no_grad():
            c_ch = chamber_response(torch.tensor(sp_seg, dtype=torch.float32), tau_c=12.0, td=0.0, ts=1.0)
            preds = np.zeros_like(y_seg)
            for s0 in range(0, y_seg.shape[0], 1000):
                s1 = min(y_seg.shape[0], s0 + 1000)
                y0 = torch.tensor(y_seg[s0], dtype=torch.float32)
                p = model.simulate(c_ch[s0:s1, 0], c_ch[s0:s1, 1], y0, ts=1.0)
                preds[s0:s1] = p.cpu().numpy()
        return [r2_score_np(y_seg[:, i], preds[:, i]) for i in range(y_seg.shape[1])]

    r2_train = eval_freerun(sp[train_mask], y_all[train_mask])
    r2_test = eval_freerun(sp[test_mask], y_all[test_mask])

    with torch.no_grad():
        metrics = {
            "channels": channels,
            "r2_train": r2_train,
            "r2_test": r2_test,
            "tau_up": model.tau_up.cpu().numpy().tolist(),
            "tau_down": model.tau_down.cpu().numpy().tolist(),
            "beta": model.beta.cpu().numpy().tolist(),
            # TODO (Anggota UCI 322): run & populate ablations: symmetric, no_chamber, W
            "ablation": {"symmetric": {}, "no_chamber": {}, "W": {}},
        }

    out_path = ROOT / "results" / "part2_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    run_part2()
