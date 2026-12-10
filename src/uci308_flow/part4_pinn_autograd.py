"""
Bagian 4 — P3: Continuous-Time PINN with torch.autograd (UCI 308 Flow Modulation)

Tasks (PDF Section 5.4):
  4.1 Anti-alias and decimate one UCI 308 measurement to 5 Hz, normalize each sensor.
  4.2 Build t -> [y_hat_1, ..., y_hat_16, u] (FourierNet). Compute Eq. (4) residual
      with torch.autograd.grad on random collocation points.
  4.3 Handle scale & fastest-sensor ambiguities:
        u = softplus(.) >= 0, scale max(u) = 1 (or K_1 = 1), tau_i >= tau_min.
  4.4 Report tau_i, u(t), and data fit y_hat_i.
  4.5 Frequency validation: |Y_i(f_b)| / (K_i |U(f_b)|) vs 1 / sqrt(1 + (2*pi*f_b*tau_i)^2).
  4.6 Repeat for at least 3 samples from different classes, report CV of tau_i.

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


class FourierNet(nn.Module):
    """
    Time-continuous PINN network t_norm in [0, 1] -> [y_hat_1..16, u(t)].
    Uses random Fourier feature embeddings to capture oscillatory breathing frequency f_b.
    """

    def __init__(
        self,
        n_sensors: int = 16,
        n_freqs: int = 32,
        freq_scale: float = 25.0,
        hidden_dim: int = 128,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        B = torch.randn(n_freqs, generator=gen) * freq_scale
        self.register_buffer("B", B)

        in_dim = 1 + 2 * n_freqs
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
        # t_norm: (N, 1)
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
      - tau_i = tau_min + exp(raw_tau_i) >= tau_min
      - K_i = exp(raw_K_i) > 0, with K_0 fixed to 1.0 (or max(u) normalized to 1)
    """

    def __init__(
        self,
        n_sensors: int = 16,
        tau_min: float = 0.5,
        fix_k0: bool = True,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.tau_min = float(tau_min)
        self.fix_k0 = bool(fix_k0)

        self.field = FourierNet(n_sensors=self.n_sensors, seed=seed)
        self.raw_tau = nn.Parameter(torch.full((self.n_sensors,), 1.0))
        self.raw_K = nn.Parameter(torch.zeros(self.n_sensors))

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_min + torch.exp(self.raw_tau)

    @property
    def K(self) -> torch.Tensor:
        k_pos = torch.exp(self.raw_K)
        if self.fix_k0:
            return torch.cat([torch.ones(1, device=k_pos.device, dtype=k_pos.dtype), k_pos[1:]])
        return k_pos


def decimate_to_5hz_and_normalize(raw_25hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4.1: Anti-aliasing FIR decimation 25 Hz -> 5 Hz (q=5) and per-sensor normalization."""
    cols = []
    for ch in range(raw_25hz.shape[1]):
        clean = dsp.median_filter(raw_25hz[:, ch], k=5)
        y5, _ = dsp.decimate_fir(clean, q=5, numtaps=51, win="hamming", cutoff_ratio=0.8)
        y5 = y5 - float(np.mean(y5[:25]))  # baseline-zeroed relative to initial 5 s
        scale = float(np.max(np.abs(y5))) or 1.0
        cols.append(y5 / scale)
    y_norm = np.column_stack(cols)
    t_5hz = np.arange(y_norm.shape[0], dtype=np.float64) / 5.0
    return t_5hz, y_norm


def train_part4_sample(
    sample_25hz: np.ndarray,
    sample_label: str,
    fb_hz: float = 0.075,
    tau_min: float = 0.5,
    steps: int = 2000,
    n_colloc: int = 512,
    lambda_phys: float = 1.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Train continuous-time PINN for one UCI 308 sample and validate frequency response."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_s, y_norm = decimate_to_5hz_and_normalize(sample_25hz)
    t_max = float(t_s[-1])

    t_data = torch.tensor(t_s / t_max, dtype=torch.float32).unsqueeze(-1)
    y_data = torch.tensor(y_norm, dtype=torch.float32)

    model = LatentFlowPINN(n_sensors=y_norm.shape[1], tau_min=tau_min, fix_k0=True, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(steps):
        opt.zero_grad()

        # Data loss
        y_pred_d, u_d = model.field(t_data)
        loss_data = torch.mean((y_pred_d - y_data) ** 2)

        # Random collocation points in [0, 1] with autograd.grad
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

        # Eq. (4): tau_i * dy_i/dt - (K_i * u(t) - y_i) = 0
        tau = model.tau
        K = model.K
        res = tau * dy_dt - (K * u_col.unsqueeze(-1) - y_col)
        loss_phys = torch.mean(res ** 2)

        # Scale anchor: max(u) ~ 1 across data grid
        loss_scale = (torch.max(u_d) - 1.0) ** 2
        loss = loss_data + lambda_phys * loss_phys + 0.1 * loss_scale
        loss.backward()
        opt.step()

    with torch.no_grad():
        y_fit, u_fit = model.field(t_data)
        tau_est = model.tau.cpu().numpy()
        K_est = model.K.cpu().numpy()
        u_np = u_fit.cpu().numpy()
        y_fit_np = y_fit.cpu().numpy()

    # 4.5 Frequency validation on exposure window [40, 170] s via high-pass 0.07 Hz DFT
    fs = 5.0
    mask = (t_s >= 40.0) & (t_s <= 170.0)
    b_hp, a_hp = dsp.butter(3, 0.05, fs=fs, kind="highpass")
    u_hp = dsp.filtfilt(b_hp, a_hp, u_np)[mask]
    freqs, p_u = dsp.periodogram(u_hp, fs=fs, win="hann", detrend="linear", scaling="spectrum")
    idx_fb = int(np.argmin(np.abs(freqs - fb_hz)))
    u_fb = float(math.sqrt(p_u[idx_fb])) or 1e-12

    ratio_measured: List[float] = []
    for i in range(y_norm.shape[1]):
        yi_hp = dsp.filtfilt(b_hp, a_hp, y_norm[:, i])[mask]
        _, p_yi = dsp.periodogram(yi_hp, fs=fs, win="hann", detrend="linear", scaling="spectrum")
        ratio_measured.append(float(math.sqrt(p_yi[idx_fb]) / (K_est[i] * u_fb)))

    ratio_theory = [float(1.0 / math.sqrt(1.0 + (2.0 * math.pi * fb_hz * ti) ** 2)) for ti in tau_est]

    return {
        "tau": [float(v) for v in tau_est],
        "K": [float(v) for v in K_est],
        "fb": float(freqs[idx_fb]),
        "ratio_measured": ratio_measured,
        "ratio_theory": ratio_theory,
        "fit_mse": float(np.mean((y_fit_np - y_norm) ** 2)),
    }


def run_part4(sample_indices: List[int] | None = None, steps: int = 2000) -> Dict[str, Any]:
    """Run Bagian 4 across >=3 samples of different classes and export results/part4_results.json."""
    if sample_indices is None:
        sample_indices = [2, 5, 11]  # e.g., eth-1, ace-0.3, mixture classes

    ds = load_uci308()
    series = ds["series"]  # (58, 16, 7500)
    meta_list = ds["sample_meta"]

    results: Dict[str, Any] = {}
    for idx in sample_indices:
        sample_25hz = series[idx].T  # (7500, 16)
        meta = meta_list[idx]
        label = f"{meta['lab']}_exp{meta['exp']}"
        results[label] = train_part4_sample(sample_25hz, sample_label=label, steps=steps)

    out_path = ROOT / "results" / "part4_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_part4()
