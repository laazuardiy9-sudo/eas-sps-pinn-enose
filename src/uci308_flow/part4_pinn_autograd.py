"""
Bagian 4 — P3: Continuous-Time PINN with torch.autograd (UCI 308 Flow Modulation)

Tasks (PDF Section 5.4):
  4.1 Anti-alias and decimate one UCI 308 measurement to 5 Hz, normalize each sensor.
  4.2 Build t -> [y_hat_1, ..., y_hat_16, u] (FourierNet). Compute Eq. (4) residual
      with torch.autograd.grad on random collocation points at every iteration.
  4.3 Handle scale & fastest-sensor ambiguities:
        u = softplus(.) >= 0, scale max(u) = 1, tau_i >= tau_min.
      Include sensitivity study across tau_min choices.
  4.4 Report tau_i, u(t), and data fit y_hat_i (R^2 per sensor).
  4.5 Frequency validation: from high-pass DFT on exposure window [40, 170] s,
      compare |Y_i(f_b)| / (K_i |U(f_b)|) against 1 / sqrt(1 + (2*pi*f_b*tau_i)^2).
  4.6 Repeat for >= 3 samples from different classes, report CV of tau_i across samples.

Output schema (Lampiran A):
  results/part4_results.json:
  {
    "<sample_label>": {
      "tau": [...16],
      "K": [...16],
      "fb": 0.075,
      "ratio_measured": [...16],
      "ratio_theory": [...16]
    }
  }
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch >= 2.2 is required for Bagian 4. Install with `pip install torch>=2.2.0`."
    ) from exc

from eas_data import load_uci308
from enose_sps import dsp

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 2026


class FourierNet(nn.Module):
    """
    Time-continuous PINN network t_norm in [0, 1] -> [y_hat_1..16, u(t)].
    Combines low-frequency envelope modes and breathing-band Fourier embeddings
    so the network smoothly tracks both slow adsorption (~0.005 Hz) and ~0.075 Hz modulation.
    """

    def __init__(
        self,
        n_sensors: int = 16,
        hidden_dim: int = 128,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        low_freqs = torch.linspace(0.5, 8.0, 16)
        mid_freqs = 22.5 + 8.0 * torch.randn(16, generator=gen)  # centered near 0.075 Hz * 300 s = 22.5
        harm_freqs = 45.0 + 15.0 * torch.randn(16, generator=gen)
        B = torch.cat([low_freqs, mid_freqs, harm_freqs], dim=0)
        self.register_buffer("B", B)

        in_dim = 1 + 2 * B.numel()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_sensors + 1),
        )

    def forward(self, t_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = 2.0 * math.pi * t_norm * self.B.unsqueeze(0)
        emb = torch.cat([t_norm, torch.sin(angles), torch.cos(angles)], dim=-1)
        out = self.net(emb)
        y_hat = out[:, :-1]
        u = F.softplus(out[:, -1])
        return y_hat, u


class LatentFlowPINN(nn.Module):
    """
    Eq. (4): tau_i * dy_i/dt = K_i * u(t) - y_i
    Ambiguity constraints:
      - u(t) = softplus(.) >= 0, anchored to max(u) = 1
      - tau_i = tau_min + exp(raw_tau_i) >= tau_min
      - K_i = exp(raw_K_i) > 0
    """

    def __init__(
        self,
        n_sensors: int = 16,
        tau_min: float = 0.5,
        tau_init: float = 8.0,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.tau_min = float(tau_min)

        self.field = FourierNet(n_sensors=self.n_sensors, seed=seed)
        init_theta = math.log(max(tau_init - self.tau_min, 0.2))
        self.raw_tau = nn.Parameter(torch.full((self.n_sensors,), init_theta))
        self.raw_K = nn.Parameter(torch.zeros(self.n_sensors))

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_min + torch.exp(self.raw_tau)

    @property
    def K(self) -> torch.Tensor:
        return torch.exp(self.raw_K)


def decimate_to_5hz_and_normalize(raw_25hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4.1: Median spike filter + anti-aliasing FIR decimation 25 Hz -> 5 Hz (q=5) + per-sensor normalization."""
    cols = []
    for ch in range(raw_25hz.shape[1]):
        clean = dsp.median_filter(raw_25hz[:, ch], k=5)
        y5, _ = dsp.decimate_fir(clean, q=5, numtaps=51, win="hamming", cutoff_ratio=0.8)
        y5 = y5 - float(np.mean(y5[:25]))
        scale = float(np.max(np.abs(y5))) or 1.0
        cols.append(y5 / scale)
    y_norm = np.column_stack(cols)
    t_5hz = np.arange(y_norm.shape[0], dtype=np.float64) / 5.0
    return t_5hz, y_norm


def r2_per_sensor(y_true: np.ndarray, y_pred: np.ndarray) -> List[float]:
    out = []
    for j in range(y_true.shape[1]):
        ss_res = float(np.sum((y_true[:, j] - y_pred[:, j]) ** 2))
        ss_tot = float(np.sum((y_true[:, j] - np.mean(y_true[:, j])) ** 2))
        out.append(1.0 - ss_res / max(ss_tot, 1e-12))
    return out


def train_part4_sample(
    sample_25hz: np.ndarray,
    sample_label: str,
    fb_hz: float = 0.075,
    tau_min: float = 1.0,
    steps: int = 2500,
    n_colloc: int = 512,
    lambda_phys: float = 0.5,
    seed: int = SEED,
    return_series: bool = False,
) -> Dict[str, Any]:
    """Train continuous-time PINN for one UCI 308 sample and validate frequency response."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_s, y_norm = decimate_to_5hz_and_normalize(sample_25hz)
    t_max = float(t_s[-1])

    t_data = torch.tensor(t_s / t_max, dtype=torch.float32).unsqueeze(-1)
    y_data = torch.tensor(y_norm, dtype=torch.float32)

    model = LatentFlowPINN(n_sensors=y_norm.shape[1], tau_min=tau_min, tau_init=10.0, seed=seed)
    opt = torch.optim.Adam([
        {"params": model.field.parameters(), "lr": 2e-3},
        {"params": [model.raw_tau, model.raw_K], "lr": 1e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)

    init_losses: Dict[str, float] = {}
    final_losses: Dict[str, float] = {}

    for step in range(steps):
        opt.zero_grad()

        # Data term
        y_pred_d, u_d = model.field(t_data)
        loss_data = torch.mean((y_pred_d - y_data) ** 2)

        # Fresh random collocation points at every iteration (Lampiran C)
        t_col = torch.rand((n_colloc, 1), dtype=torch.float32, requires_grad=True)
        y_col, u_col = model.field(t_col)

        dy_dt_list = []
        for i in range(model.n_sensors):
            grad_i = torch.autograd.grad(
                y_col[:, i].sum(),
                t_col,
                create_graph=True,
                retain_graph=True,
            )[0]
            dy_dt_list.append(grad_i.squeeze(-1) / t_max)
        dy_dt = torch.stack(dy_dt_list, dim=-1)

        # Balanced Eq. (4) residual: tau_i * dy_i/dt + y_i - K_i * u(t) = 0
        tau = model.tau
        K = model.K
        res = tau * dy_dt + y_col - K * u_col.unsqueeze(-1)
        loss_phys = torch.mean(res ** 2)

        # Scale anchor: max(u) = 1
        loss_scale = (torch.max(u_d) - 1.0) ** 2
        loss = loss_data + lambda_phys * loss_phys + 0.1 * loss_scale

        if step == 0:
            init_losses = {
                "L_data": float(loss_data.item()),
                "L_phys": float(loss_phys.item()),
                "L_scale": float(loss_scale.item()),
            }
        if step == steps - 1:
            final_losses = {
                "L_data": float(loss_data.item()),
                "L_phys": float(loss_phys.item()),
                "L_scale": float(loss_scale.item()),
            }

        loss.backward()
        opt.step()
        scheduler.step()

    with torch.no_grad():
        y_fit, u_fit = model.field(t_data)
        tau_est = model.tau.cpu().numpy()
        K_raw = model.K.cpu().numpy()
        u_raw = u_fit.cpu().numpy()
        # Enforce exact max(u) = 1 scaling invariance: K_i * u = (K_i * u_max) * (u / u_max)
        u_max = float(np.max(u_raw)) or 1.0
        u_np = u_raw / u_max
        K_est = K_raw * u_max
        y_fit_np = y_fit.cpu().numpy()

    r2_list = r2_per_sensor(y_norm, y_fit_np)

    # 4.5 Frequency validation on exposure window [40, 170] s
    fs = 5.0
    mask = (t_s >= 40.0) & (t_s <= 170.0)
    b_hp, a_hp = dsp.butter(3, 0.05, fs=fs, kind="highpass")
    u_hp = dsp.filtfilt(b_hp, a_hp, u_np)[mask]
    freqs, p_u = dsp.periodogram(u_hp, fs=fs, win="hann", detrend="linear", scaling="spectrum")
    band = (freqs >= 0.05) & (freqs <= 0.11)
    idx_fb = int(np.where(band)[0][np.argmax(p_u[band])])
    fb_actual = float(freqs[idx_fb])
    u_fb = float(math.sqrt(max(p_u[idx_fb], 1e-24)))

    ratio_measured: List[float] = []
    for i in range(y_norm.shape[1]):
        yi_hp = dsp.filtfilt(b_hp, a_hp, y_norm[:, i])[mask]
        _, p_yi = dsp.periodogram(yi_hp, fs=fs, win="hann", detrend="linear", scaling="spectrum")
        ratio_measured.append(float(math.sqrt(max(p_yi[idx_fb], 0.0)) / (K_est[i] * u_fb)))

    ratio_theory = [
        float(1.0 / math.sqrt(1.0 + (2.0 * math.pi * fb_actual * ti) ** 2))
        for ti in tau_est
    ]

    out: Dict[str, Any] = {
        "tau": [float(v) for v in tau_est],
        "K": [float(v) for v in K_est],
        "fb": fb_actual,
        "ratio_measured": ratio_measured,
        "ratio_theory": ratio_theory,
        "fit_mse": float(np.mean((y_fit_np - y_norm) ** 2)),
        "r2_per_sensor": [round(r, 5) for r in r2_list],
        "mean_r2": round(float(np.mean(r2_list)), 5),
        "tau_min": float(tau_min),
        "init_losses": init_losses,
        "final_losses": final_losses,
    }
    if return_series:
        out["_t_s"] = t_s
        out["_y_norm"] = y_norm
        out["_y_fit"] = y_fit_np
        out["_u"] = u_np
    return out


def plot_part4_figures(
    primary_label: str,
    primary_res: Dict[str, Any],
    all_results: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Generate Bagian 4 required figures: (1) u(t) + sensor fits, (2) frequency validation."""
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # Figure 4a: Latent u(t) and measured vs PINN fit for representative sensors
    t_s = primary_res["_t_s"]
    y_norm = primary_res["_y_norm"]
    y_fit = primary_res["_y_fit"]
    u_np = primary_res["_u"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), dpi=160, sharex=True)
    ax = axes[0]
    ax.plot(t_s, u_np, color="#111827", lw=1.8, label="Latent chamber input u(t)")
    ax.fill_between(t_s, 0.0, u_np, color="#60a5fa", alpha=0.25)
    ax.set_title(f"Bagian 4 PINN ({primary_label}): Shared Latent Input u(t) & Sensor Fit")
    ax.set_ylabel("u(t) [normalized, max=1]")
    ax.set_ylim(-0.05, 1.12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    ax = axes[1]
    colors = ["#d62728", "#2ca02c", "#1f77b4", "#9467bd"]
    for idx_plot, ch in enumerate([0, 3, 9, 14]):
        c = colors[idx_plot]
        ax.plot(t_s, y_norm[:, ch], color=c, alpha=0.45, lw=1.2, label=f"S{ch+1} data")
        ax.plot(t_s, y_fit[:, ch], "--", color=c, lw=1.5, label=f"S{ch+1} PINN (R2={primary_res['r2_per_sensor'][ch]:.3f}, tau={primary_res['tau'][ch]:.1f}s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Sensor Response y_i(t)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    fig.tight_layout()
    p1 = fig_dir / "fig4_1_latent_u_and_sensor_fit.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1.relative_to(ROOT)))

    # Figure 4b: Frequency-domain validation across all 3 class samples
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    ax = axes[0]
    tau_grid = np.linspace(0.5, 45.0, 200)
    fb_ref = primary_res["fb"]
    ax.plot(tau_grid, 1.0 / np.sqrt(1.0 + (2.0 * np.pi * fb_ref * tau_grid) ** 2), "k-", lw=2.0, label="Theory 1 / sqrt(1 + (2*pi*fb*tau)^2)")
    sample_colors = ["#d62728", "#2563eb", "#059669"]
    for idx_s, (lbl, r) in enumerate(all_results.items()):
        ax.scatter(
            r["tau"],
            r["ratio_measured"],
            color=sample_colors[idx_s % len(sample_colors)],
            s=42,
            alpha=0.85,
            label=f"{lbl} (fb={r['fb']:.4f} Hz)",
        )
    ax.set_title("Frequency-Domain Validation at Breathing Frequency f_b")
    ax.set_xlabel("Estimated Time Constant tau_i (s)")
    ax.set_ylabel("|Y_i(f_b)| / (K_i |U(f_b)|)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (b): Sensor-wise tau_i across the 3 samples + CV
    ax = axes[1]
    sensors = np.arange(1, 17)
    tau_mat = np.vstack([r["tau"] for r in all_results.values()])
    tau_mean = np.mean(tau_mat, axis=0)
    tau_std = np.std(tau_mat, axis=0, ddof=1) if tau_mat.shape[0] > 1 else np.zeros(16)
    ax.bar(sensors, tau_mean, yerr=tau_std, capsize=3, color="#3b82f6", alpha=0.8, edgecolor="#1e3a8a")
    ax.set_title("Identified tau_i Across 3 Classes (Mean +/- SD)")
    ax.set_xlabel("Sensor Index (S1..S16)")
    ax.set_ylabel("tau_i (s)")
    ax.set_xticks(sensors)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = fig_dir / "fig4_2_frequency_validation_and_tau_stability.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2.relative_to(ROOT)))
    return saved


def run_part4(
    sample_indices: List[int] | None = None,
    steps: int = 2200,
    tau_min: float = 1.0,
) -> Dict[str, Any]:
    """
    Run Bagian 4 across >= 3 distinct classes:
      idx=2  (`eth-1` - pure ethanol)
      idx=6  (`ace-1` - pure acetone)
      idx=36 (`ace-0.1-eth-1` - binary mixture)
    Export Lampiran A schema to `results/part4_results.json`, plus auxiliary analysis
    (tau_min sensitivity, CV table) to `results/part4_analysis.json`.
    """
    if sample_indices is None:
        sample_indices = [2, 6, 36]

    ds = load_uci308()
    series = ds["series"]
    meta_list = ds["sample_meta"]

    schema_results: Dict[str, Any] = {}
    full_results: Dict[str, Any] = {}

    for pos, idx in enumerate(sample_indices):
        sample_25hz = series[idx].T
        meta = meta_list[idx]
        label = f"{meta['lab']}_exp{meta['exp']}"
        print(f"[Part 4] Training {pos+1}/{len(sample_indices)}: {label} (steps={steps}, tau_min={tau_min}) ...", flush=True)
        res = train_part4_sample(
            sample_25hz,
            sample_label=label,
            tau_min=tau_min,
            steps=steps,
            seed=SEED,
            return_series=(pos == 0),
        )
        full_results[label] = res
        # Exact Lampiran A JSON schema keys
        schema_results[label] = {
            "tau": res["tau"],
            "K": res["K"],
            "fb": res["fb"],
            "ratio_measured": res["ratio_measured"],
            "ratio_theory": res["ratio_theory"],
        }

    # Sensitivity check on primary sample for tau_min in [0.2, 0.5, 1.5, 3.0]
    primary_label = next(iter(full_results.keys()))
    primary_25hz = series[sample_indices[0]].T
    tau_min_study = {}
    for tm in [0.2, 1.0, 2.5, 5.0]:
        if abs(tm - tau_min) < 1e-9:
            r_tm = full_results[primary_label]
        else:
            r_tm = train_part4_sample(
                primary_25hz,
                sample_label=f"{primary_label}_tmin{tm}",
                tau_min=tm,
                steps=1000,
                seed=SEED,
            )
        tau_min_study[str(tm)] = {
            "min_tau_est": round(float(min(r_tm["tau"])), 4),
            "median_tau_est": round(float(np.median(r_tm["tau"])), 4),
            "mean_r2": r_tm["mean_r2"],
            "fit_mse": round(r_tm["fit_mse"], 6),
        }

    # Cross-sample stability (Coefficient of Variation per sensor)
    tau_mat = np.vstack([r["tau"] for r in full_results.values()])
    tau_mean = np.mean(tau_mat, axis=0)
    tau_std = np.std(tau_mat, axis=0, ddof=1)
    tau_cv = tau_std / np.maximum(tau_mean, 1e-8)

    fig_paths = plot_part4_figures(primary_label, full_results[primary_label], full_results)

    out_path = ROOT / "results" / "part4_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema_results, indent=2), encoding="utf-8")

    analysis = {
        "samples": {
            lbl: {
                "mean_r2": r["mean_r2"],
                "fit_mse": r["fit_mse"],
                "r2_per_sensor": r["r2_per_sensor"],
                "init_losses": r["init_losses"],
                "final_losses": r["final_losses"],
            }
            for lbl, r in full_results.items()
        },
        "tau_stability_across_samples": {
            "tau_mean_per_sensor": [round(float(v), 4) for v in tau_mean],
            "tau_std_per_sensor": [round(float(v), 4) for v in tau_std],
            "tau_cv_per_sensor": [round(float(v), 4) for v in tau_cv],
            "median_cv": round(float(np.median(tau_cv)), 4),
        },
        "tau_min_sensitivity": tau_min_study,
        "figures": fig_paths,
    }
    analysis_path = ROOT / "results" / "part4_analysis.json"
    analysis_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    return schema_results


if __name__ == "__main__":
    run_part4()
