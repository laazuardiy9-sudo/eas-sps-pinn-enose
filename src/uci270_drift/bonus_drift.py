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
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from eas_data import load_uci270
from eas_physics import ema_iir, ema_tau_from_alpha

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 2026
EMA_ALPHAS = [0.001, 0.01, 0.1]


def summarize_ema_time_constants(ts: float = 1.0) -> Dict[str, float]:
    """B.1: Compute equivalent time constant tau(alpha) in sample/second units."""
    return {str(a): float(ema_tau_from_alpha(a, ts=ts)) for a in EMA_ALPHAS}


def verify_metadata_mapping(ds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reproduce Section 3.3 metadata check: sample counts per class ID (1..6),
    per-batch counts, and observed min/max concentration (ppmv) per gas.
    """
    cls = ds["class_id"]
    conc = ds["conc_ppmv"]
    batch = ds["batch"]
    names = ds["class_names"]

    per_gas: Dict[str, Any] = {}
    for cid, cname in names.items():
        mask = cls == cid
        c_sub = conc[mask]
        c_valid = c_sub[np.isfinite(c_sub)]
        batch_counts = {f"batch_{b}": int(np.sum(mask & (batch == b))) for b in range(1, 11)}
        per_gas[cname] = {
            "class_id": int(cid),
            "count": int(np.sum(mask)),
            "conc_min_ppmv": float(np.min(c_valid)) if c_valid.size else None,
            "conc_max_ppmv": float(np.max(c_valid)) if c_valid.size else None,
            "batch_counts": batch_counts,
        }

    batch_totals = {f"batch_{b}": int(np.sum(batch == b)) for b in range(1, 11)}
    return {
        "total_samples": int(cls.size),
        "n_features": int(ds["X"].shape[1]),
        "per_gas": per_gas,
        "batch_totals": batch_totals,
    }


def extract_steady_state_features(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract steady-state resistance change Delta R (feature indices 0, 8, 16, ..., 120)
    for all 16 sensors, compute log(Delta R) on positive values, and impute rare
    non-positive sensor glitches using per-sample median across valid sensors.
    """
    dr = X[:, 0::8].astype(np.float64)
    valid_s = dr > 0.0
    any_valid = np.any(valid_s, axis=1)
    log_dr = np.where(valid_s, np.log(np.maximum(dr, 1e-6)), 0.0)

    log_dr_imp = log_dr.copy()
    for i in range(log_dr.shape[0]):
        v = valid_s[i]
        if np.all(v):
            continue
        if np.any(v):
            log_dr_imp[i, ~v] = float(np.median(log_dr[i, v]))
        else:
            log_dr_imp[i, :] = 0.0

    return dr, log_dr, log_dr_imp, valid_s


def analyze_ema_vs_steady_state(ds: Dict[str, Any]) -> Dict[str, Any]:
    """
    B.1: Evaluate synthetic step-response behavior of `ema_iir` and compute
    empirical Pearson correlations in UCI 270 between Delta R (f0) and the
    EMA rising/decaying features (f2..f7) across all 16 sensors.
    """
    X = ds["X"]
    dr = X[:, 0::8]

    # Empirical Pearson correlation across 16 sensors (using positive Delta R)
    feature_labels = {
        1: "norm_dR_R0",
        2: "ema_rise_0.001",
        3: "ema_rise_0.01",
        4: "ema_rise_0.1",
        5: "ema_decay_0.001",
        6: "ema_decay_0.01",
        7: "ema_decay_0.1",
    }
    corr_summary: Dict[str, Dict[str, float]] = {}
    for f_idx, fname in feature_labels.items():
        corrs = []
        for s in range(16):
            x0 = dr[:, s]
            xf = X[:, 8 * s + f_idx]
            m = x0 > 0.0
            if np.sum(m) > 2:
                corrs.append(float(np.corrcoef(x0[m], xf[m])[0, 1]))
        corr_summary[fname] = {
            "mean_pearson_r": float(np.mean(corrs)),
            "median_pearson_r": float(np.median(corrs)),
            "abs_mean_r": float(np.mean(np.abs(corrs))),
        }

    # Synthetic step + purge response with ema_iir (first-order sensor tau=50 samples)
    t = np.arange(800, dtype=np.float64)
    r_synth = np.zeros_like(t)
    r_synth[50:400] = 1.0 - np.exp(-(t[50:400] - 50.0) / 50.0)
    r_synth[400:] = r_synth[399] * np.exp(-(t[400:] - 400.0) / 80.0)
    ema_curves = {str(a): ema_iir(r_synth, alpha=a) for a in EMA_ALPHAS}

    return {
        "tau_samples_ts1": summarize_ema_time_constants(ts=1.0),
        "tau_seconds_100hz": summarize_ema_time_constants(ts=0.01),
        "empirical_corr_vs_deltaR": corr_summary,
        "closest_feature_to_steady_state": "ema_rise_0.001 / ema_decay_0.001 (alpha=0.001)",
        "synthetic_t": t,
        "synthetic_r": r_synth,
        "synthetic_ema": ema_curves,
    }


def _relative_rmse(c_true: np.ndarray, c_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((c_pred - c_true) / c_true) ** 2)))


def _log_rmse(c_true: np.ndarray, c_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.log(c_pred) - np.log(c_true)) ** 2)))


class GasPhysicsDecoder(nn.Module):
    """
    Per-gas physics-guided concentration regressor and drift decoder:
      - Encoder: f_theta(ln(Delta R) - delta(b) - alpha) -> ln(c_hat)
      - Decoder: ln(Delta R_s)_hat = alpha_s + delta_s(b) + beta_s * ln(c_hat)
    with reference constraint delta_s(batch=1) = 0.
    """

    def __init__(self, n_sensors: int = 16, n_batches: int = 10, hidden: int = 32) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(n_sensors))
        self.beta = nn.Parameter(torch.full((n_sensors,), 0.5))
        self.delta_rest = nn.Parameter(torch.zeros(n_batches - 1, n_sensors))
        self.encoder = nn.Sequential(
            nn.Linear(n_sensors, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def get_delta(self) -> torch.Tensor:
        z0 = torch.zeros(1, self.alpha.shape[0], device=self.alpha.device, dtype=self.alpha.dtype)
        return torch.cat([z0, self.delta_rest], dim=0)

    def forward(
        self, x_log_dr: torch.Tensor, batch_idx0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta_all = self.get_delta()
        d_b = delta_all[batch_idx0]
        x_corr = (x_log_dr - d_b - self.alpha) / 5.0
        z_hat = self.encoder(x_corr).squeeze(-1)
        y_rec = self.alpha + d_b + self.beta * z_hat.unsqueeze(-1)
        return z_hat, y_rec, delta_all


def fit_data_only_baselines(
    log_dr_imp: np.ndarray,
    cls: np.ndarray,
    conc: np.ndarray,
    batch: np.ndarray,
    any_valid: np.ndarray,
    seed: int = SEED,
    steps: int = 800,
) -> Dict[str, np.ndarray]:
    """
    B.3 Baselines: Train per-gas data-only regressors (Ridge + MLP with matching
    encoder capacity) strictly on labeled samples from batches 1–2.
    """
    pred_ridge = np.zeros_like(conc, dtype=np.float64)
    pred_mlp = np.zeros_like(conc, dtype=np.float64)
    log_min, log_max = float(np.log(0.1)), float(np.log(5000.0))

    torch.manual_seed(seed)
    np.random.seed(seed)

    for cid in range(1, 7):
        m_gas = (cls == cid) & any_valid
        idx_gas = np.where(m_gas)[0]
        m12_local = batch[idx_gas] <= 2

        # 1. Ridge baseline (linear in log Delta R)
        reg = Ridge(alpha=1.0)
        reg.fit(log_dr_imp[idx_gas[m12_local]], np.log(conc[idx_gas[m12_local]]))
        z_ridge = np.clip(reg.predict(log_dr_imp[cls == cid]), log_min, log_max)
        pred_ridge[cls == cid] = np.exp(z_ridge)

        # 2. MLP baseline (same 16 -> 32 -> 1 architecture as decoder encoder)
        x_gas = torch.tensor(log_dr_imp[idx_gas], dtype=torch.float32)
        mu_x = x_gas[m12_local].mean(dim=0, keepdim=True)
        y_true_12 = torch.tensor(np.log(conc[idx_gas[m12_local]]), dtype=torch.float32)

        enc = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))
        opt = torch.optim.Adam(enc.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            z = enc((x_gas[m12_local] - mu_x) / 5.0).squeeze(-1)
            loss = torch.mean((z - y_true_12) ** 2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_all = enc((x_gas - mu_x) / 5.0).squeeze(-1).numpy()
            pred_mlp[idx_gas] = np.exp(np.clip(z_all, log_min, log_max))

        # Fallback for rare samples with all 16 sensors <= 0
        m_all_bad = (cls == cid) & (~any_valid)
        if np.any(m_all_bad):
            pred_mlp[m_all_bad] = float(np.median(conc[idx_gas[m12_local]]))

    return {"ridge": pred_ridge, "mlp": pred_mlp}


def fit_physics_decoder(
    log_dr: np.ndarray,
    log_dr_imp: np.ndarray,
    valid_s: np.ndarray,
    cls: np.ndarray,
    conc: np.ndarray,
    batch: np.ndarray,
    class_names: Dict[int, str],
    lambda_rec: float = 1.0,
    lambda_smooth: float = 1.0,
    steps: int = 800,
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    B.2 Physics-Guided Decoder:
      Train per gas using concentration labels ONLY from batches 1–2 (`batch <= 2`).
      Batches 3–10 contribute unlabeled sensor features ONLY via physics reconstruction
      ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat) with delta_s(1) = 0
      and inter-batch smoothness penalty sum_b ||delta_s(b) - delta_s(b-1)||^2.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    any_valid = np.any(valid_s, axis=1)
    pred_phys = np.zeros_like(conc, dtype=np.float64)
    log_min, log_max = float(np.log(0.1)), float(np.log(5000.0))

    params_per_gas: Dict[str, Dict[str, Any]] = {}
    for cid, cname in class_names.items():
        m_gas = (cls == cid) & any_valid
        idx_gas = np.where(m_gas)[0]
        b_gas = batch[idx_gas] - 1
        m12_local = b_gas <= 1

        x_gas = torch.tensor(log_dr_imp[idx_gas], dtype=torch.float32)
        mask_gas = torch.tensor(valid_s[idx_gas], dtype=torch.float32)
        b_t = torch.tensor(b_gas, dtype=torch.long)

        # STRICT RULE: ONLY batches 1–2 labels enter supervised loss or OLS init
        y_true_12 = torch.tensor(np.log(conc[idx_gas[m12_local]]), dtype=torch.float32)

        model = GasPhysicsDecoder(n_sensors=16, n_batches=10, hidden=32)
        with torch.no_grad():
            for s in range(16):
                m12s = m12_local & valid_s[idx_gas, s]
                if np.sum(m12s) >= 3:
                    lx = np.log(conc[idx_gas[m12s]])
                    ly = log_dr[idx_gas[m12s], s]
                    A = np.column_stack([np.ones_like(lx), lx])
                    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
                    model.alpha.data[s] = float(coef[0])
                    model.beta.data[s] = float(coef[1])

        opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            z_hat, y_rec, delta_all = model(x_gas, b_t)
            loss_sup = torch.mean((z_hat[m12_local] - y_true_12) ** 2)
            rec_err = ((y_rec - x_gas) ** 2) * mask_gas
            loss_rec = torch.sum(rec_err) / torch.clamp(torch.sum(mask_gas), min=1.0)
            loss_smooth = torch.mean((delta_all[1:] - delta_all[:-1]) ** 2)
            loss = loss_sup + lambda_rec * loss_rec + lambda_smooth * loss_smooth
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_hat, _, delta_all = model(x_gas, b_t)
            z_np = np.clip(z_hat.numpy(), log_min, log_max)
            pred_phys[idx_gas] = np.exp(z_np)

            # Record parameters for ambiguity analysis
            alpha_np = model.alpha.detach().cpu().numpy()
            beta_np = model.beta.detach().cpu().numpy()
            delta_np = delta_all.detach().cpu().numpy()

        m_all_bad = (cls == cid) & (~any_valid)
        if np.any(m_all_bad):
            pred_phys[m_all_bad] = float(np.median(conc[idx_gas[m12_local]]))

        params_per_gas[cname] = {
            "alpha": alpha_np,
            "beta": beta_np,
            "delta": delta_np,
        }

    return {"pred": pred_phys, "params": params_per_gas}


def analyze_drift_concentration_ambiguity(
    log_dr_imp: np.ndarray,
    valid_s: np.ndarray,
    cls: np.ndarray,
    conc: np.ndarray,
    batch: np.ndarray,
    class_names: Dict[int, str],
    params_per_gas: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Analyze collinearity between concentration sensitivity vector beta_g and
    principal directions of log(Delta R) across batches, plus batch-wise shifts
    in mean ln(c) that drive identifiability ambiguity.
    """
    any_valid = np.any(valid_s, axis=1)
    X_valid = log_dr_imp[any_valid]
    X_mean = X_valid.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(X_valid - X_mean, full_matrices=False)
    var_ratio = (S ** 2) / np.sum(S ** 2)
    scores_all = (log_dr_imp - X_mean) @ Vt[:2].T

    collinearity: Dict[str, Dict[str, float]] = {}
    mean_lnc_by_batch: Dict[str, Dict[str, float]] = {}
    for cid, cname in class_names.items():
        beta_g = params_per_gas[cname]["beta"]
        b_unit = beta_g / max(float(np.linalg.norm(beta_g)), 1e-12)
        collinearity[cname] = {
            "beta_norm": float(np.linalg.norm(beta_g)),
            "abs_cos_beta_pc1": float(abs(np.dot(b_unit, Vt[0]))),
            "abs_cos_beta_pc2": float(abs(np.dot(b_unit, Vt[1]))),
        }
        b_stats = {}
        for b in range(1, 11):
            mb = (batch == b) & (cls == cid) & any_valid
            if np.any(mb):
                b_stats[f"batch_{b}"] = float(np.mean(np.log(conc[mb])))
        mean_lnc_by_batch[cname] = b_stats

    return {
        "pca_explained_variance_top5": [float(v) for v in var_ratio[:5]],
        "beta_pca_collinearity": collinearity,
        "mean_ln_conc_by_batch": mean_lnc_by_batch,
        "pca_scores_2d": scores_all,
        "pca_loadings_2d": Vt[:2],
    }


def _plot_b1_ema(ema_res: Dict[str, Any], out_path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    # Panel (a): Synthetic step + purge response under ema_iir
    ax = axes[0]
    t = ema_res["synthetic_t"]
    r_synth = ema_res["synthetic_r"]
    ax.plot(t, r_synth, "k--", lw=1.6, label=r"Steady-state ref $\Delta R(t)$")
    colors = {"0.001": "#1f77b4", "0.01": "#ff7f0e", "0.1": "#2ca02c"}
    taus = ema_res["tau_samples_ts1"]
    for a_str in ["0.001", "0.01", "0.1"]:
        e = ema_res["synthetic_ema"][a_str]
        e_norm = e / max(float(np.max(np.abs(e))), 1e-12)
        ax.plot(
            t,
            e_norm,
            color=colors[a_str],
            lw=1.8,
            label=rf"EMA $\alpha={a_str}$ ($\tau={taus[a_str]:.1f}$ smp)",
        )
    ax.set_title("(a) Respons Step & Purge ema_iir (Ternormalisasi)")
    ax.set_xlabel("Sampel $k$")
    ax.set_ylabel("Amplitudo Ternormalisasi")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel (b): Empirical Pearson |r| with Delta R across 16 sensors
    ax = axes[1]
    corr_map = ema_res["empirical_corr_vs_deltaR"]
    keys = [
        "ema_rise_0.001",
        "ema_rise_0.01",
        "ema_rise_0.1",
        "ema_decay_0.001",
        "ema_decay_0.01",
        "ema_decay_0.1",
    ]
    labels = [
        "Rise\n0.001",
        "Rise\n0.01",
        "Rise\n0.1",
        "Decay\n0.001",
        "Decay\n0.01",
        "Decay\n0.1",
    ]
    vals = [corr_map[k]["abs_mean_r"] for k in keys]
    bar_colors = ["#1f77b4", "#aec7e8", "#c7c7c7", "#d62728", "#ff9896", "#c7c7c7"]
    bars = ax.bar(labels, vals, color=bar_colors, edgecolor="black", linewidth=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_title(r"(b) Korelasi $|r|$ Fitur EMA vs $\Delta R$ (16 Sensor UCI 270)")
    ax.set_ylabel(r"Rerata $|r|$ terhadap $\Delta R$")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_b3_comparison(
    batch_metrics: List[Dict[str, Any]],
    per_gas_matrix: np.ndarray,
    gas_names: List[str],
    out_path: pathlib.Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=200)

    batches = [m["batch"] for m in batch_metrics]
    r_ridge = [m["rel_rmse_data_ridge"] for m in batch_metrics]
    r_mlp = [m["rel_rmse_data_mlp"] for m in batch_metrics]
    r_phys = [m["rel_rmse_physics_decoder"] for m in batch_metrics]

    ax = axes[0]
    ax.plot(batches, r_ridge, "s--", color="#7f7f7f", lw=1.6, label="Data-only Ridge (B1–2)")
    ax.plot(batches, r_mlp, "o-", color="#d62728", lw=1.8, label="Data-only MLP (B1–2)")
    ax.plot(batches, r_phys, "^-", color="#1f77b4", lw=2.2, label="Physics Decoder (B1–2 lbl, B3–10 unlbl)")
    ax.axvspan(0.7, 2.3, color="#e6f2ff", alpha=0.6, label="Batch latih berlabel (B1–2)")
    ax.set_yscale("log")
    ax.set_xticks(batches)
    ax.set_xlabel("Batch (Kronologis 36 Bulan)")
    ax.set_ylabel("Relative RMSE (Skala Log)")
    ax.set_title("(a) Perbandingan Relative RMSE per Batch (1–10)")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)

    # Panel (b): log2(Rel-RMSE_phys / Rel-RMSE_mlp) heatmap per gas & batch
    ax = axes[1]
    masked = np.ma.masked_invalid(per_gas_matrix)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#eeeeee")
    im = ax.imshow(masked, cmap=cmap, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels([f"B{b}" for b in range(1, 11)], fontsize=8)
    ax.set_yticks(np.arange(len(gas_names)))
    ax.set_yticklabels([g.capitalize() for g in gas_names], fontsize=8.5)
    for g in range(len(gas_names)):
        for b in range(10):
            val = per_gas_matrix[g, b]
            if np.isfinite(val):
                txt_col = "white" if abs(val) > 0.85 else "black"
                ax.text(b, g, f"{val:+.2f}", ha="center", va="center", fontsize=6.8, color=txt_col)
            else:
                ax.text(b, g, "n/a", ha="center", va="center", fontsize=6.5, color="#666666")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\log_2(\mathrm{RMSE}_{\mathrm{phys}} / \mathrm{RMSE}_{\mathrm{MLP}})$", fontsize=8)
    ax.set_title("(b) Rasio Galat per Gas-Batch (<0 Membaik, >0 Memburuk)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_ambiguity_evidence(
    log_dr_imp: np.ndarray,
    valid_s: np.ndarray,
    cls: np.ndarray,
    conc: np.ndarray,
    batch: np.ndarray,
    class_names: Dict[int, str],
    params_per_gas: Dict[str, Dict[str, Any]],
    ambig_res: Dict[str, Any],
    out_path: pathlib.Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=200)
    any_valid = np.any(valid_s, axis=1)

    # Panel (a): Mean log(Delta R) vs ln(c) across batches for Ethanol & Toluene
    ax = axes[0]
    batches_show = [1, 2, 5, 7, 8, 9, 10]
    cmap_b = plt.cm.viridis(np.linspace(0.05, 0.95, len(batches_show)))
    for b, col in zip(batches_show, cmap_b):
        m = (batch == b) & (cls == 1) & any_valid  # Ethanol
        if np.any(m):
            ax.scatter(
                np.log(conc[m]),
                np.mean(log_dr_imp[m], axis=1),
                s=14,
                alpha=0.55,
                color=col,
                label=f"B{b}",
            )
    ax.set_title(r"(a) Etanol: Rerata $\ln(\Delta R)$ vs $\ln(c)$ Antar-Batch")
    ax.set_xlabel(r"$\ln(c\ [\mathrm{ppmv}])$")
    ax.set_ylabel(r"Rerata $\ln(\Delta R_s)$")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel (b): PCA of log(Delta R) + batch trajectory + beta_g directions
    ax = axes[1]
    scores = ambig_res["pca_scores_2d"]
    Vt2 = ambig_res["pca_loadings_2d"]
    var2 = ambig_res["pca_explained_variance_top5"]
    idx_sub = np.arange(0, scores.shape[0], 5)
    ax.scatter(scores[idx_sub, 0], scores[idx_sub, 1], s=4, c="#cccccc", alpha=0.45, zorder=1)
    cent_x, cent_y = [], []
    for b in range(1, 11):
        mb = (batch == b) & any_valid
        cx, cy = float(np.mean(scores[mb, 0])), float(np.mean(scores[mb, 1]))
        cent_x.append(cx)
        cent_y.append(cy)
        ax.scatter(cx, cy, s=45, color="#1f77b4", edgecolor="black", zorder=4)
        ax.text(cx + 0.15, cy + 0.12, f"B{b}", fontsize=8, fontweight="bold", zorder=5)
    ax.plot(cent_x, cent_y, "-", color="#1f77b4", lw=1.4, alpha=0.8, label="Centroid B1→B10", zorder=3)

    # Overlay sensitivity beta direction (scaled)
    for cname, gcol in [("ethanol", "#d62728"), ("toluene", "#2ca02c"), ("ammonia", "#ff7f0e")]:
        b_vec = params_per_gas[cname]["beta"]
        b_unit = b_vec / max(float(np.linalg.norm(b_vec)), 1e-12)
        proj = Vt2 @ b_unit * 4.5
        ax.annotate(
            "",
            xy=(proj[0], proj[1]),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=gcol, lw=2.0),
            zorder=6,
        )
        ax.text(proj[0] * 1.08, proj[1] * 1.08, rf"$\beta_{{{cname[:3]}}}$", color=gcol, fontsize=8.5, fontweight="bold")
    ax.set_title(rf"(b) PCA $\ln(\Delta R)$ ({var2[0]*100:.1f}% + {var2[1]*100:.1f}%)")
    ax.set_xlabel(f"PC1 ({var2[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var2[1]*100:.1f}%)")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-4.5, 4.0)
    ax.grid(True, alpha=0.3)

    # Panel (c): Learned drift offset mean delta_s(b) vs mean ln(c) shift
    ax = axes[2]
    bs = np.arange(1, 11)
    for cid, cname, gcol in [(1, "ethanol", "#d62728"), (5, "acetone", "#9467bd"), (6, "toluene", "#2ca02c")]:
        d_mean = np.mean(params_per_gas[cname]["delta"], axis=1)
        ax.plot(bs, d_mean, "o-", color=gcol, lw=1.8, label=rf"$\bar{{\delta}}(b)$ {cname}")
    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.set_xticks(bs)
    ax.set_title(r"(c) Offset Drift Terestimasi $\bar{\delta}_s(b)$ ($\delta(1)=0$)")
    ax.set_xlabel("Batch $b$")
    ax.set_ylabel(r"Rerata $\delta_s(b)$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_bonus(save_json: bool = True) -> Dict[str, Any]:
    """
    Complete Bagian Bonus pipeline (UCI 270):
      - Metadata verification (counts & real concentration ranges per class/batch)
      - B.1 EMA time constants & comparison with steady-state Delta R
      - B.2 Per-gas physics decoder (batch 1–2 labeled only; batch 3–10 unlabeled)
      - B.3 Baseline comparison (Data-only Ridge/MLP vs Physics Decoder) + ambiguity analysis
    """
    ds = load_uci270()
    X = ds["X"]
    cls = ds["class_id"]
    conc = ds["conc_ppmv"]
    batch = ds["batch"]
    class_names = ds["class_names"]

    meta = verify_metadata_mapping(ds)
    ema_res = analyze_ema_vs_steady_state(ds)

    _, log_dr, log_dr_imp, valid_s = extract_steady_state_features(X)
    any_valid = np.any(valid_s, axis=1)

    baselines = fit_data_only_baselines(log_dr_imp, cls, conc, batch, any_valid, seed=SEED)
    phys_res = fit_physics_decoder(
        log_dr,
        log_dr_imp,
        valid_s,
        cls,
        conc,
        batch,
        class_names,
        lambda_rec=1.0,
        lambda_smooth=1.0,
        seed=SEED,
    )
    pred_ridge = baselines["ridge"]
    pred_mlp = baselines["mlp"]
    pred_phys = phys_res["pred"]

    # Evaluate batch-wise metrics (batches 1..10)
    batch_comparison: List[Dict[str, Any]] = []
    for b in range(1, 11):
        mb = (batch == b) & any_valid
        r_ridge = _relative_rmse(conc[mb], pred_ridge[mb])
        r_mlp = _relative_rmse(conc[mb], pred_mlp[mb])
        r_phys = _relative_rmse(conc[mb], pred_phys[mb])
        batch_comparison.append(
            {
                "batch": int(b),
                "n_samples": int(np.sum(mb)),
                "split": "train_labeled" if b <= 2 else "unlabeled_adapt_eval",
                "rel_rmse_data_ridge": r_ridge,
                "rel_rmse_data_mlp": r_mlp,
                "rel_rmse_physics_decoder": r_phys,
                "log_rmse_data_ridge": _log_rmse(conc[mb], pred_ridge[mb]),
                "log_rmse_data_mlp": _log_rmse(conc[mb], pred_mlp[mb]),
                "log_rmse_physics_decoder": _log_rmse(conc[mb], pred_phys[mb]),
                "worsened_vs_mlp": bool(r_phys > r_mlp),
                "worsened_vs_ridge": bool(r_phys > r_ridge),
            }
        )

    # Evaluate per-gas per-batch metrics
    gas_order = [class_names[cid] for cid in range(1, 7)]
    per_gas_batch_table: Dict[str, List[Dict[str, Any]]] = {}
    per_gas_log2_ratio = np.full((6, 10), np.nan, dtype=np.float64)
    worsened_gas_batches: List[Dict[str, Any]] = []

    for g_idx, cid in enumerate(range(1, 7)):
        cname = class_names[cid]
        rows = []
        for b in range(1, 11):
            mb = (batch == b) & (cls == cid) & any_valid
            if not np.any(mb):
                continue
            r_r = _relative_rmse(conc[mb], pred_ridge[mb])
            r_m = _relative_rmse(conc[mb], pred_mlp[mb])
            r_p = _relative_rmse(conc[mb], pred_phys[mb])
            per_gas_log2_ratio[g_idx, b - 1] = float(np.log2(max(r_p, 1e-8) / max(r_m, 1e-8)))
            row = {
                "batch": int(b),
                "n_samples": int(np.sum(mb)),
                "conc_min_ppmv": float(np.min(conc[mb])),
                "conc_max_ppmv": float(np.max(conc[mb])),
                "rel_rmse_ridge": r_r,
                "rel_rmse_mlp": r_m,
                "rel_rmse_physics": r_p,
                "worsened_vs_mlp": bool(r_p > r_m),
            }
            rows.append(row)
            if b >= 3 and r_p > r_m:
                worsened_gas_batches.append({"gas": cname, **row})
        per_gas_batch_table[cname] = rows

    ambig_res = analyze_drift_concentration_ambiguity(
        log_dr_imp, valid_s, cls, conc, batch, class_names, phys_res["params"]
    )

    # Save required figures
    fig_dir = ROOT / "results" / "figures"
    fig_b1 = fig_dir / "uci270_b1_ema_vs_steady_state.png"
    fig_b3 = fig_dir / "uci270_b3_rel_rmse_comparison.png"
    fig_amb = fig_dir / "uci270_ambiguity_analysis.png"
    _plot_b1_ema(ema_res, fig_b1)
    _plot_b3_comparison(batch_comparison, per_gas_log2_ratio, gas_order, fig_b3)
    _plot_ambiguity_evidence(
        log_dr_imp,
        valid_s,
        cls,
        conc,
        batch,
        class_names,
        phys_res["params"],
        ambig_res,
        fig_amb,
    )

    # Overall batches 3..10 summary
    m310 = (batch >= 3) & any_valid
    summary = {
        "seed": SEED,
        "strict_no_leakage": "Labels (ln c) used ONLY from batches 1-2; batches 3-10 provide unlabeled features only.",
        "n_all_nonpositive_dr_samples": int(np.sum(~any_valid)),
        "metadata_verification": meta,
        "b1_ema_analysis": {
            "tau_samples_ts1": ema_res["tau_samples_ts1"],
            "tau_seconds_100hz": ema_res["tau_seconds_100hz"],
            "empirical_corr_vs_deltaR": ema_res["empirical_corr_vs_deltaR"],
            "closest_feature_to_steady_state": ema_res["closest_feature_to_steady_state"],
        },
        "b3_overall_batches_3_to_10": {
            "rel_rmse_data_ridge": _relative_rmse(conc[m310], pred_ridge[m310]),
            "rel_rmse_data_mlp": _relative_rmse(conc[m310], pred_mlp[m310]),
            "rel_rmse_physics_decoder": _relative_rmse(conc[m310], pred_phys[m310]),
            "log_rmse_data_ridge": _log_rmse(conc[m310], pred_ridge[m310]),
            "log_rmse_data_mlp": _log_rmse(conc[m310], pred_mlp[m310]),
            "log_rmse_physics_decoder": _log_rmse(conc[m310], pred_phys[m310]),
        },
        "b3_batch_comparison": batch_comparison,
        "b3_per_gas_batch_table": per_gas_batch_table,
        "ambiguity_analysis": {
            "pca_explained_variance_top5": ambig_res["pca_explained_variance_top5"],
            "beta_pca_collinearity": ambig_res["beta_pca_collinearity"],
            "mean_ln_conc_by_batch": ambig_res["mean_ln_conc_by_batch"],
            "worsened_batches_overall_vs_mlp": [
                m["batch"] for m in batch_comparison if m["batch"] >= 3 and m["worsened_vs_mlp"]
            ],
            "worsened_gas_batch_pairs_vs_mlp": worsened_gas_batches,
        },
        "figures": [
            str(fig_b1.relative_to(ROOT)).replace("\\", "/"),
            str(fig_b3.relative_to(ROOT)).replace("\\", "/"),
            str(fig_amb.relative_to(ROOT)).replace("\\", "/"),
        ],
    }

    if save_json:
        out_path = ROOT / "results" / "bonus_uci270_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    print(json.dumps(run_bonus(), indent=2))
