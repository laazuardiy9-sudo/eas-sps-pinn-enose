"""
eas_physics.py — Differentiable physical models for EAS SPS PINN (Sections 4.1–4.4):
  - Eq. (2): chamber_response (first-order mixing chamber + transport delay)
  - Eq. (3): MOXArray.simulate (first-order sensor dynamics with power-law log equilibrium)
  - Eq. (5): MOXArray.residual (discrete physics residual with Savitzky-Golay dy/dt)
  - Sec. 4.4: EMA equivalent time constant & IIR filter for UCI 270
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch >= 2.2 is required for eas_physics.py. Install with `pip install torch>=2.2.0`."
    ) from exc


def chamber_response(
    c_in: torch.Tensor,
    tau_c: float | torch.Tensor = 12.0,
    td: float | torch.Tensor = 0.0,
    ts: float = 1.0,
) -> torch.Tensor:
    """
    Eq. (2): Mixing chamber exact ZOH discretization at sampling interval ts:
        c[n] = a * c[n - 1] + (1 - a) * c_in[n - n_d],   a = exp(-ts / tau_c)

    Supports 1D (T,) or 2D (T, G) or batched (B, T, G) tensors.
    """
    squeeze_batch = False
    if c_in.ndim == 1:
        c_in = c_in.unsqueeze(0).unsqueeze(-1)
        squeeze_batch = True
        squeeze_feat = True
    elif c_in.ndim == 2:
        c_in = c_in.unsqueeze(0)
        squeeze_batch = True
        squeeze_feat = False
    else:
        squeeze_feat = False

    bsz, n_steps, n_gas = c_in.shape
    nd = int(round(float(td) / float(ts))) if not isinstance(td, torch.Tensor) else int(torch.round(td / ts).item())
    nd = max(0, nd)

    if nd > 0:
        pad = c_in[:, :1, :].expand(bsz, nd, n_gas)
        c_delayed = torch.cat([pad, c_in[:, :-nd, :]], dim=1) if nd < n_steps else pad[:, :n_steps, :]
    else:
        c_delayed = c_in

    if isinstance(tau_c, torch.Tensor):
        a = torch.exp(-ts / torch.clamp(tau_c, min=1e-4))
    else:
        a = math.exp(-float(ts) / max(float(tau_c), 1e-4))

    c_out = [c_delayed[:, 0, :]]
    for t in range(1, n_steps):
        c_next = a * c_out[-1] + (1.0 - a) * c_delayed[:, t, :]
        c_out.append(c_next)
    res = torch.stack(c_out, dim=1)

    if squeeze_batch:
        res = res.squeeze(0)
    if squeeze_feat:
        res = res.squeeze(-1)
    return res


class MOXArray(nn.Module):
    """
    Eq. (3) & Eq. (5): Differentiable 16-sensor (or N-channel) MOX sensor array model.

    y_i = ln(G_i)
    y_eq_i(c_X, c_E) = g0_i + beta_i * ln(1 + k_X_i * c_X + k_E_i * c_E)
    tau_i(+-) * dy_i/dt = y_eq_i(c_X, c_E) - y_i
    """

    def __init__(
        self,
        n_sensors: int = 15,
        tau_min: float = 2.0,
        asymmetric_tau: bool = True,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.tau_min = float(tau_min)
        self.asymmetric_tau = bool(asymmetric_tau)

        self.g0 = nn.Parameter(torch.zeros(self.n_sensors))
        self.raw_beta = nn.Parameter(torch.full((self.n_sensors,), -0.5))
        self.raw_kX = nn.Parameter(torch.full((self.n_sensors,), -3.0))
        self.raw_kE = nn.Parameter(torch.full((self.n_sensors,), -2.0))
        self.raw_tau_up = nn.Parameter(torch.full((self.n_sensors,), 3.0))
        self.raw_tau_down = nn.Parameter(torch.full((self.n_sensors,), 3.5))

    @property
    def beta(self) -> torch.Tensor:
        return torch.exp(self.raw_beta)

    @property
    def k_X(self) -> torch.Tensor:
        return torch.exp(self.raw_kX)

    @property
    def k_E(self) -> torch.Tensor:
        return torch.exp(self.raw_kE)

    @property
    def tau_up(self) -> torch.Tensor:
        return self.tau_min + torch.exp(self.raw_tau_up)

    @property
    def tau_down(self) -> torch.Tensor:
        if not self.asymmetric_tau:
            return self.tau_up
        return self.tau_min + torch.exp(self.raw_tau_down)

    def equilibrium(self, c_X: torch.Tensor, c_E: torch.Tensor) -> torch.Tensor:
        """Compute steady-state y_eq_i(c_X, c_E) for shapes (...,) -> (..., n_sensors)."""
        arg = 1.0 + self.k_X * torch.clamp(c_X.unsqueeze(-1), min=0.0) + self.k_E * torch.clamp(c_E.unsqueeze(-1), min=0.0)
        return self.g0 + self.beta * torch.log(torch.clamp(arg, min=1e-6))

    def simulate(
        self,
        c_X: torch.Tensor,
        c_E: torch.Tensor,
        y0: torch.Tensor,
        ts: float = 1.0,
    ) -> torch.Tensor:
        """
        Eq. (3) explicit Euler integration (stable when ts < 2 * tau):
            y[n + 1] = y[n] + (ts / tau(+-)) * (y_eq[n] - y[n])

        c_X, c_E: (B, T) or (T,)
        y0: (B, n_sensors) or (n_sensors,)
        """
        squeeze = False
        if c_X.ndim == 1:
            c_X = c_X.unsqueeze(0)
            c_E = c_E.unsqueeze(0)
            y0 = y0.unsqueeze(0)
            squeeze = True

        n_steps = c_X.shape[1]
        y_eq = self.equilibrium(c_X, c_E)  # (B, T, S)
        t_up = self.tau_up
        t_dn = self.tau_down

        ys = [y0]
        for t in range(n_steps - 1):
            y_cur = ys[-1]
            diff = y_eq[:, t, :] - y_cur
            tau = torch.where(diff >= 0.0, t_up, t_dn)
            step = torch.clamp(float(ts) / tau, max=1.0)
            ys.append(y_cur + step * diff)

        out = torch.stack(ys, dim=1)
        return out.squeeze(0) if squeeze else out

    def residual(
        self,
        y: torch.Tensor,
        dy_dt: torch.Tensor,
        c_hat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Eq. (5): Physics residual at each collocation / sample point:
            r_i[n] = dy_i[n]/dt - (y_eq_i(c_hat[n]) - y_i[n]) / tau_i(+-)

        y, dy_dt: (..., n_sensors)
        c_hat: (..., 2) with [c_X, c_E]
        """
        c_X = c_hat[..., 0]
        c_E = c_hat[..., 1]
        y_eq = self.equilibrium(c_X, c_E)
        diff = y_eq - y
        tau = torch.where(diff >= 0.0, self.tau_up, self.tau_down)
        return dy_dt - diff / tau


# =============================================================================
# Section 4.4 & Bonus B.1: EMA IIR Filter (UCI 270)
# =============================================================================

def ema_tau_from_alpha(alpha: float | np.ndarray, ts: float = 1.0) -> float | np.ndarray:
    """Equivalent time constant tau = -Ts / ln(1 - alpha) for EMA IIR filter."""
    return -float(ts) / np.log(1.0 - np.asarray(alpha, dtype=np.float64))


def ema_iir(r: np.ndarray, alpha: float) -> np.ndarray:
    """e[k] = (1 - alpha) * e[k - 1] + alpha * (r[k] - r[k - 1])."""
    ra = np.asarray(r, dtype=np.float64)
    e = np.zeros_like(ra)
    a = float(alpha)
    for k in range(1, ra.size):
        e[k] = (1.0 - a) * e[k - 1] + a * (ra[k] - ra[k - 1])
    return e
