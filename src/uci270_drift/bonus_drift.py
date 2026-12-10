"""
Bagian Bonus — Drift UCI 270 (Dataset #2):
  B.1 Derive tau(alpha) = -Ts / ln(1 - alpha) for alpha in {0.001, 0.01, 0.1}.
      Explain which EMA feature is closest to steady state (Delta R) and why.
  B.2 Build per-gas ln(c) regression with physics decoder:
        ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat)
      with smooth inter-batch drift offset delta_s(b) (batch 1 = 0 reference).
      Train with labels ONLY from batches 1–2; batches 3–10 provide features only.
  B.3 Compare relative RMSE per batch against data-only regression.
      Analyze batches that worsen and explain drift-vs-concentration ambiguity.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

import numpy as np

from eas_data import load_uci270
from eas_physics import ema_tau_from_alpha

ROOT = pathlib.Path(__file__).resolve().parents[2]


def summarize_ema_time_constants(ts: float = 1.0) -> Dict[str, float]:
    """B.1: Compute equivalent time constant tau(alpha) in sample/second units."""
    alphas = [0.001, 0.01, 0.1]
    return {str(a): float(ema_tau_from_alpha(a, ts=ts)) for a in alphas}


def verify_metadata_mapping(ds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reproduce Section 3.3 metadata check: sample counts per class ID (1..6)
    and observed min/max concentration (ppmv) per gas.
    """
    cls = ds["class_id"]
    conc = ds["conc_ppmv"]
    names = ds["class_names"]
    report = {}
    for cid, cname in names.items():
        mask = cls == cid
        c_sub = conc[mask]
        c_valid = c_sub[np.isfinite(c_sub)]
        report[cname] = {
            "class_id": cid,
            "count": int(np.sum(mask)),
            "conc_min_ppmv": float(np.min(c_valid)) if c_valid.size else None,
            "conc_max_ppmv": float(np.max(c_valid)) if c_valid.size else None,
        }
    return report


def run_bonus(save_json: bool = True) -> Dict[str, Any]:
    """
    Starter pipeline for Bagian Bonus (UCI 270).
    Anggota pengolah Dataset #2 (UCI 270) melengkapi model regresi B.2 dan
    komparasi RMSE per batch B.3 di fungsi ini.
    """
    ds = load_uci270()
    taus = summarize_ema_time_constants(ts=1.0)
    meta = verify_metadata_mapping(ds)

    # TODO (Anggota UCI 270):
    # 1. Extract steady-state feature Delta R (feature index 0, 8, 16, ..., 120) per sensor.
    # 2. Train data-only baseline regressor on batches 1..2 to predict ln(c) per gas.
    # 3. Train physics-guided decoder ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat)
    #    with delta_s(1) = 0 and smoothness penalty on delta_s(b) - delta_s(b-1) using unlabeled batches 3..10.
    # 4. Evaluate relative RMSE per batch (1..10) and analyze drift-concentration ambiguity.

    summary = {
        "ema_tau_samples": taus,
        "metadata_verification": meta,
        "status": "starter_ready_todo_b2_b3",
    }

    if save_json:
        out_path = ROOT / "results" / "bonus_uci270_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    print(json.dumps(run_bonus(), indent=2))
