"""
Bagian 2 — P1: System Identification via Differentiable ODE Simulation (UCI 322)

Tasks:
  2.1 Use chamber_response (Eq. 2) and MOXArray.simulate (Eq. 3).
  2.2 Train {g0, kX, kE, beta, tau+, tau-} per sensor with multiple shooting:
      random windows of length W seconds strictly in [1200, 24000) s; test ONLY in [24000, end] s.
  2.3 Report R^2 per sensor on train & test (free-run reinitialized every 1000 s),
      compare tau against Bagian 1.5, plot a 1000 s test slice, and diagnose low-R^2 sensors.
  2.4 Complete 3 ablations: (a) symmetric vs asymmetric tau, (b) with vs without chamber_response,
      (c) two values of W (plus W=300 baseline).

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
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eas_data import cache_322
from eas_physics import MOXArray, chamber_response

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results" / "figures"


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _train_and_eval_p1(
    sp_train: np.ndarray,
    y_train_np: np.ndarray,
    sp_test: np.ndarray,
    y_test_np: np.ndarray,
    window_w: int = 300,
    steps: int = 400,
    batch_size: int = 24,
    asymmetric_tau: bool = True,
    use_chamber: bool = True,
    tau_c: float = 12.0,
    td: float = 10.0,
    seed: int = 2026,
) -> Tuple[MOXArray, Dict[str, Any], np.ndarray, np.ndarray]:
    """Fit MOXArray via multiple shooting on [1200, 24000) s and evaluate 1000 s free-run."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_sensors = y_train_np.shape[1]
    c_in_tr = torch.tensor(sp_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train_np, dtype=torch.float32)

    with torch.no_grad():
        c_ch_tr = chamber_response(c_in_tr, tau_c=tau_c, td=td, ts=1.0) if use_chamber else c_in_tr

    # Physics-informed initialization strictly from training range [1200, 24000) s
    zero_mask = (sp_train[:, 0] == 0.0) & (sp_train[:, 1] == 0.0)
    g0_init = np.median(y_train_np[zero_mask], axis=0) if np.any(zero_mask) else np.min(y_train_np, axis=0)

    model = MOXArray(n_sensors=n_sensors, tau_min=2.0, asymmetric_tau=asymmetric_tau)
    with torch.no_grad():
        model.g0.copy_(torch.tensor(g0_init, dtype=torch.float32))
        model.raw_tau_up.fill_(np.log(12.0))
        model.raw_tau_down.fill_(np.log(23.0))
        model.raw_beta.fill_(np.log(0.4))
        model.raw_kX.fill_(np.log(0.02))
        model.raw_kE.fill_(np.log(0.2))

    # Pre-fit equilibrium parameters on quasi-steady training points (constant setpoint >= 60 s)
    sp_chg = np.any(np.diff(sp_train, axis=0) != 0, axis=1)
    steady = np.zeros(sp_train.shape[0], dtype=bool)
    cnt = 0
    for i in range(sp_train.shape[0]):
        cnt = 0 if (i > 0 and sp_chg[i - 1]) else cnt + 1
        if cnt >= 60:
            steady[i] = True
    if np.sum(steady) > 50:
        cx_s = c_ch_tr[steady, 0]
        ce_s = c_ch_tr[steady, 1]
        y_s = y_tr[steady]
        opt_eq = torch.optim.Adam([model.g0, model.raw_beta, model.raw_kX, model.raw_kE], lr=5e-2)
        for _ in range(250):
            opt_eq.zero_grad()
            loss_eq = torch.mean((model.equilibrium(cx_s, ce_s) - y_s) ** 2)
            loss_eq.backward()
            opt_eq.step()

    # Multiple shooting training on random windows of length W
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-3)
    n_train = y_tr.shape[0]
    hi = max(1, n_train - window_w)

    for _ in range(steps):
        opt.zero_grad()
        starts = np.random.randint(0, hi, size=batch_size)
        c_x_b = torch.stack([c_ch_tr[s : s + window_w, 0] for s in starts])
        c_e_b = torch.stack([c_ch_tr[s : s + window_w, 1] for s in starts])
        y_gt_b = torch.stack([y_tr[s : s + window_w, :] for s in starts])
        y_pred_b = model.simulate(c_x_b, c_e_b, y_gt_b[:, 0, :], ts=1.0)
        loss = torch.mean((y_pred_b - y_gt_b) ** 2)
        loss.backward()
        opt.step()
        sched.step()

    def _eval_freerun(sp_seg: np.ndarray, y_seg: np.ndarray) -> Tuple[List[float], np.ndarray]:
        with torch.no_grad():
            c_in = torch.tensor(sp_seg, dtype=torch.float32)
            c_ch = chamber_response(c_in, tau_c=tau_c, td=td, ts=1.0) if use_chamber else c_in
            preds = np.zeros_like(y_seg)
            for s0 in range(0, y_seg.shape[0], 1000):
                s1 = min(y_seg.shape[0], s0 + 1000)
                y0 = torch.tensor(y_seg[s0], dtype=torch.float32)
                p = model.simulate(c_ch[s0:s1, 0], c_ch[s0:s1, 1], y0, ts=1.0)
                preds[s0:s1] = p.cpu().numpy()
        r2s = [r2_score_np(y_seg[:, i], preds[:, i]) for i in range(y_seg.shape[1])]
        return r2s, preds

    r2_train, pred_train = _eval_freerun(sp_train, y_train_np)
    r2_test, pred_test = _eval_freerun(sp_test, y_test_np)

    with torch.no_grad():
        res = {
            "r2_train": [round(v, 5) for v in r2_train],
            "r2_test": [round(v, 5) for v in r2_test],
            "r2_train_mean": round(float(np.mean(r2_train)), 5),
            "r2_test_mean": round(float(np.mean(r2_test)), 5),
            "g0": [round(float(v), 5) for v in model.g0.cpu().numpy()],
            "k_X": [round(float(v), 6) for v in model.k_X.cpu().numpy()],
            "k_E": [round(float(v), 6) for v in model.k_E.cpu().numpy()],
            "beta": [round(float(v), 5) for v in model.beta.cpu().numpy()],
            "tau_up": [round(float(v), 4) for v in model.tau_up.cpu().numpy()],
            "tau_down": [round(float(v), 4) for v in model.tau_down.cpu().numpy()],
        }
    return model, res, pred_train, pred_test


def _make_part2_figures(
    t_test: np.ndarray,
    sp_test: np.ndarray,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    channels: List[str],
    base_res: Dict[str, Any],
    abl_sym: Dict[str, Any],
    abl_noch: Dict[str, Any],
    abl_w60: Dict[str, Any],
    abl_w600: Dict[str, Any],
    part1_step_summary: List[Dict[str, Any]] | None,
) -> Dict[str, str]:
    """Generate mandatory Part 2 figures: 1000 s test free-run slice and R^2/tau/ablation summary."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # Figure 2.1: One 1000 s free-run test slice (t in [25000, 26000) s with dynamic CO and C2H4 steps)
    s0 = 1000 if t_test.size > 2000 else 0
    s1 = min(s0 + 1000, t_test.size)
    ts = t_test[s0:s1]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.8), dpi=160, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.45, 1.45]})

    ax = axes[0]
    ax.plot(ts, sp_test[s0:s1, 0], color="#1f77b4", lw=1.4, label="CO setpoint (ppm)")
    ax2 = ax.twinx()
    ax2.plot(ts, sp_test[s0:s1, 1], color="#d62728", lw=1.4, ls="--", label="Ethylene setpoint (ppm)")
    ax.set_ylabel("CO (ppm)", color="#1f77b4")
    ax2.set_ylabel("C2H4 (ppm)", color="#d62728")
    ax.set_title(f"Bagian 2 (P1) — Test Free-Run Reinitialized at t = {int(round(ts[0]))} s (1000 s Slice)")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    ax = axes[1]
    vals_hi = []
    for ch_name, col in [("ch1", "#1f77b4"), ("ch3", "#2ca02c"), ("ch7", "#9467bd")]:
        idx = channels.index(ch_name)
        r2_v = base_res["r2_test"][idx]
        ax.plot(ts, y_test[s0:s1, idx], color=col, lw=1.5, alpha=0.85, label=f"{ch_name} measured")
        ax.plot(ts, pred_test[s0:s1, idx], color=col, lw=1.3, ls="--", label=f"{ch_name} sim (R2={r2_v:.3f})")
        vals_hi.append(y_test[s0:s1, idx])
        vals_hi.append(pred_test[s0:s1, idx])
    y_lo, y_hi = float(np.min(vals_hi)), float(np.max(vals_hi))
    ax.set_ylim(y_lo - 0.1 * (y_hi - y_lo), y_hi + 0.35 * (y_hi - y_lo))
    ax.set_ylabel("y = ln(G)")
    ax.set_title("High-Accuracy Sensors (ch1, ch3, ch7)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8, loc="upper right")

    ax = axes[2]
    vals_dr = []
    for ch_name, col in [("ch9", "#d62728"), ("ch13", "#ff7f0e")]:
        idx = channels.index(ch_name)
        r2_v = base_res["r2_test"][idx]
        ax.plot(ts, y_test[s0:s1, idx], color=col, lw=1.5, alpha=0.85, label=f"{ch_name} measured")
        ax.plot(ts, pred_test[s0:s1, idx], color=col, lw=1.3, ls="--", label=f"{ch_name} sim (R2={r2_v:.3f})")
        vals_dr.append(y_test[s0:s1, idx])
        vals_dr.append(pred_test[s0:s1, idx])
    y_lo2, y_hi2 = float(np.min(vals_dr)), float(np.max(vals_dr))
    ax.set_ylim(y_lo2 - 0.1 * (y_hi2 - y_lo2), y_hi2 + 0.32 * (y_hi2 - y_lo2))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("y = ln(G)")
    ax.set_title("Drifted / Low-Test-R^2 Sensors (ch9 upward drift + loss of C2H4 sensitivity; ch13 downward drift)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8, loc="upper right")

    fig.tight_layout()
    p1 = FIG_DIR / "fig2_1_uci322_freerun_test_1000s.png"
    fig.savefig(p1)
    plt.close(fig)
    paths["freerun_test_1000s"] = str(p1.relative_to(ROOT))

    # Figure 2.2: R^2 per sensor, tau comparison vs Part 1.5, and Ablation summary
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    x_pos = np.arange(len(channels))

    ax = axes[0]
    w = 0.38
    ax.bar(x_pos - w / 2, base_res["r2_train"], width=w, color="#1f77b4", label="Train [1200, 24000) s")
    ax.bar(x_pos + w / 2, base_res["r2_test"], width=w, color="#d62728", label="Test [24000, end] s")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(channels, rotation=45, fontsize=7.5)
    ax.set_ylim(-0.4, 1.08)
    ax.set_ylabel("R^2 (1000 s free-run)")
    ax.set_title("Per-Sensor Train vs Test R^2")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    # Plot tau+ and tau- for non-drifted channels (plus Part 1.5 overlay)
    p2_tup = np.minimum(np.array(base_res["tau_up"]), 80.0)
    p2_tdn = np.minimum(np.array(base_res["tau_down"]), 80.0)
    ax.plot(x_pos, p2_tup, "o-", color="#1f77b4", lw=1.4, label="Part 2 tau+ (clipped 80s)")
    ax.plot(x_pos, p2_tdn, "s-", color="#d62728", lw=1.4, label="Part 2 tau- (clipped 80s)")
    if part1_step_summary is not None:
        p1_map = {r["channel"]: r for r in part1_step_summary}
        p1_tup = [p1_map[ch]["tau_up_median_s"] if ch in p1_map else np.nan for ch in channels]
        p1_tdn = [p1_map[ch]["tau_down_median_s"] if ch in p1_map else np.nan for ch in channels]
        ax.plot(x_pos, p1_tup, "^--", color="#6baed6", lw=1.2, label="Part 1.5 step tau+")
        ax.plot(x_pos, p1_tdn, "v--", color="#fb6a4a", lw=1.2, label="Part 1.5 step tau-")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(channels, rotation=45, fontsize=7.5)
    ax.set_ylabel("Time constant (s)")
    ax.set_title("Learned tau+, tau- vs Part 1.5 Step Medians")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    ax = axes[2]
    non_drift_idx = [i for i, ch in enumerate(channels) if ch not in ("ch9", "ch10", "ch13")]
    cfg_labels = ["Base\n(W=300)", "Sym\ntau", "No\nChamber", "W=60", "W=600"]
    cfgs = [base_res, abl_sym, abl_noch, abl_w60, abl_w600]
    r2_all_te = [c["r2_test_mean"] for c in cfgs]
    r2_nd_te = [float(np.mean([c["r2_test"][i] for i in non_drift_idx])) for c in cfgs]
    xp = np.arange(len(cfg_labels))
    ax.bar(xp - 0.19, r2_all_te, width=0.38, color="#ff7f0e", label="Mean Test R^2 (all 15)")
    ax.bar(xp + 0.19, r2_nd_te, width=0.38, color="#2ca02c", label="Mean Test R^2 (12 non-drifted)")
    ax.set_xticks(xp)
    ax.set_xticklabels(cfg_labels, fontsize=8)
    ax.set_ylim(0.55, 0.98)
    ax.set_ylabel("Mean Test R^2")
    ax.set_title("Ablation Study Comparison")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    p2 = FIG_DIR / "fig2_2_uci322_part2_r2_tau_ablation.png"
    fig.savefig(p2)
    plt.close(fig)
    paths["r2_tau_ablation"] = str(p2.relative_to(ROOT))
    return paths


def run_part2(
    mixture: str = "ethylene_CO",
    window_w: int = 300,
    steps: int = 400,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Full Bagian 2 (P1 System Identification) pipeline:
      - Trains asymmetric MOXArray + chamber_response(tau_c=12, td=10) on [1200, 24000) s.
      - Evaluates free-run reinitialized every 1000 s on train & [24000, end] s test.
      - Runs 3 ablations: symmetric tau, no_chamber, and window lengths W in {60, 300, 600}.
      - Exports results/part2_metrics.json (Lampiran A schema) + results/part2_frozen_params.json + figures.
    """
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

    sp_tr, y_tr = sp[train_mask], y_all[train_mask]
    sp_te, y_te = sp[test_mask], y_all[test_mask]
    t_te = t[test_mask]

    tau_c = 12.0
    td_chamber = 10.0

    # Baseline full model: asymmetric tau + chamber_response(tau_c=12, td=10) + W=300
    base_model, base_res, _, pred_test = _train_and_eval_p1(
        sp_tr, y_tr, sp_te, y_te,
        window_w=window_w, steps=steps, asymmetric_tau=True, use_chamber=True,
        tau_c=tau_c, td=td_chamber, seed=seed,
    )

    # Ablation (a): Symmetric tau (tau+ == tau-)
    _, abl_sym, _, _ = _train_and_eval_p1(
        sp_tr, y_tr, sp_te, y_te,
        window_w=window_w, steps=steps, asymmetric_tau=False, use_chamber=True,
        tau_c=tau_c, td=td_chamber, seed=seed,
    )

    # Ablation (b): Without chamber_response
    _, abl_noch, _, _ = _train_and_eval_p1(
        sp_tr, y_tr, sp_te, y_te,
        window_w=window_w, steps=steps, asymmetric_tau=True, use_chamber=False,
        tau_c=tau_c, td=0.0, seed=seed,
    )

    # Ablation (c): Two alternative W values (W=60 and W=600 alongside baseline W=300)
    _, abl_w60, _, _ = _train_and_eval_p1(
        sp_tr, y_tr, sp_te, y_te,
        window_w=60, steps=steps, asymmetric_tau=True, use_chamber=True,
        tau_c=tau_c, td=td_chamber, seed=seed,
    )
    _, abl_w600, _, _ = _train_and_eval_p1(
        sp_tr, y_tr, sp_te, y_te,
        window_w=600, steps=steps, asymmetric_tau=True, use_chamber=True,
        tau_c=tau_c, td=td_chamber, seed=seed,
    )

    # Load Part 1.5 step-response table if present for tau comparison
    p1_path = ROOT / "results" / "part1_metrics.json"
    part1_steps = None
    if p1_path.exists():
        try:
            p1_data = json.loads(p1_path.read_text(encoding="utf-8"))
            part1_steps = p1_data.get("step_response_and_lag", {}).get("per_sensor")
        except Exception:
            part1_steps = None

    fig_paths = _make_part2_figures(
        t_te, sp_te, y_te, pred_test, channels, base_res,
        abl_sym, abl_noch, abl_w60, abl_w600, part1_steps,
    )

    non_drift_idx = [i for i, ch in enumerate(channels) if ch not in ("ch9", "ch10", "ch13")]

    def _compact_abl(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "r2_train": r["r2_train"],
            "r2_test": r["r2_test"],
            "r2_train_mean": r["r2_train_mean"],
            "r2_test_mean": r["r2_test_mean"],
            "r2_test_mean_non_drifted_12ch": round(float(np.mean([r["r2_test"][i] for i in non_drift_idx])), 5),
            "tau_up_median": round(float(np.median(r["tau_up"])), 4),
            "tau_down_median": round(float(np.median(r["tau_down"])), 4),
            "tau_up": r["tau_up"],
            "tau_down": r["tau_down"],
        }

    # Exact Lampiran A top-level schema for results/part2_metrics.json
    metrics = {
        "channels": channels,
        "r2_train": base_res["r2_train"],
        "r2_test": base_res["r2_test"],
        "tau_up": base_res["tau_up"],
        "tau_down": base_res["tau_down"],
        "beta": base_res["beta"],
        "ablation": {
            "symmetric": _compact_abl(abl_sym),
            "no_chamber": _compact_abl(abl_noch),
            "W": {
                "W_60": _compact_abl(abl_w60),
                f"W_{window_w}": _compact_abl(base_res),
                "W_600": _compact_abl(abl_w600),
            },
        },
    }

    out_path = ROOT / "results" / "part2_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save frozen MOXArray state & physical diagnostics for Part 3 & report tables
    with torch.no_grad():
        frozen_payload = {
            "mixture": mixture,
            "seed": seed,
            "window_w": window_w,
            "steps": steps,
            "tau_c": tau_c,
            "td_chamber": td_chamber,
            "good_idx_0based": good_idx,
            "channels": channels,
            "state_dict": {k: v.cpu().numpy().tolist() for k, v in base_model.state_dict().items()},
            "physical_params": {
                "g0": base_res["g0"],
                "k_X": base_res["k_X"],
                "k_E": base_res["k_E"],
                "beta": base_res["beta"],
                "tau_up": base_res["tau_up"],
                "tau_down": base_res["tau_down"],
            },
            "summary": {
                "r2_train_mean": base_res["r2_train_mean"],
                "r2_test_mean": base_res["r2_test_mean"],
                "r2_test_mean_non_drifted_12ch": round(float(np.mean([base_res["r2_test"][i] for i in non_drift_idx])), 5),
            },
            "low_r2_diagnosis": {
                "ch9_ch10": (
                    "Long-term monotonic upward baseline drift (~+1.0 log-unit from t=1200s to test, >2.7x conductance) "
                    "plus collapse of ethylene sensitivity in [24000, end] s; static g0 causes negative test R^2 and inflated tau."
                ),
                "ch13_ch14": (
                    "Monotonic downward baseline drift (-0.11 log-unit shift from train to test) combined with small chemical dynamic range "
                    "(std ~0.13-0.15), giving low signal-to-drift ratio and systematic overprediction in test."
                ),
                "nonlinearity_note": (
                    "ch1 shows slight negative ethylene cross-response (dEth ~ -0.04) whereas MOXArray enforces k_E > 0 and linear "
                    "competitive sum 1 + k_X c_X + k_E c_E without cross-poisoning terms."
                ),
            },
            "figures": fig_paths,
        }
    frozen_path = ROOT / "results" / "part2_frozen_params.json"
    frozen_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    print(json.dumps(run_part2(), indent=2))
