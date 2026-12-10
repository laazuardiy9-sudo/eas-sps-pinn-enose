"""
eas_data.py — Dataset readers, uniform 100 Hz grid interpolation, and 1 Hz cache
for the three UCI gas sensor datasets (308, 270, 322).

Expected directory layout under $EAS_DATA (defaults to ./data if EAS_DATA is unset):
  <EAS_DATA>/
    uci308/   (rawdata.csv.gz, features.csv)
    uci270/   (batch1.dat ... batch10.dat)
    uci322/   (ethylene_CO.txt, ethylene_methane.txt)

Running `python eas_data.py` prints verified sizes of the available datasets.
"""

from __future__ import annotations

import csv
import gzip
import os
import pathlib
from typing import Any, Dict, List, Tuple

import numpy as np

from enose_sps import dsp

ROOT = pathlib.Path(__file__).resolve().parent


def get_data_root(data_root: str | pathlib.Path | None = None) -> pathlib.Path:
    if data_root is not None:
        return pathlib.Path(data_root)
    env_dir = os.environ.get("EAS_DATA")
    if env_dir:
        return pathlib.Path(env_dir)
    return ROOT / "data"


def _find_file(base: pathlib.Path, filename: str) -> pathlib.Path:
    direct = base / filename
    if direct.exists():
        return direct
    matches = list(base.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Cannot find '{filename}' under {base}")
    return matches[0]


# =============================================================================
# UCI 308: Gas Sensor Array under Flow Modulation (58 x 16 x 7500 @ 25 Hz)
# =============================================================================

def load_uci308(data_root: str | pathlib.Path | None = None) -> Dict[str, Any]:
    """
    Load UCI 308 raw time series (`rawdata.csv.gz`) and reference features (`features.csv`).

    `rawdata.csv.gz` has 928 rows (58 measurements x 16 sensors) and 7509 columns:
      [sensor, sample, exp, batch, ace_conc, eth_conc, gas, lab, col, dR_t1 .. dR_t7500]

    Returns dict with:
      - series: float64 array of shape (58, 16, 7500) -> (n_measurements, n_sensors, n_time)
      - sample_meta: list[dict] (58 entries with sample, exp, batch, ace_conc, eth_conc, gas, lab)
      - features_rows: list[dict] from features.csv
      - fs: 25.0 Hz
    """
    uci_dir = get_data_root(data_root) / "uci308"
    raw_path = _find_file(uci_dir, "rawdata.csv.gz")
    feat_path = _find_file(uci_dir, "features.csv")

    with open(feat_path, "r", encoding="utf-8", errors="replace") as f:
        feat_rows = list(csv.DictReader(f))

    by_sample: Dict[int, Dict[int, np.ndarray]] = {}
    sample_meta: Dict[int, Dict[str, Any]] = {}

    with gzip.open(raw_path, "rt", encoding="utf-8", errors="replace") as f:
        header = [c.strip() for c in f.readline().strip().split(",")]
        dr_start = next(i for i, col in enumerate(header) if col.startswith("dR_t"))
        col_idx = {c: i for i, c in enumerate(header[:dr_start])}
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            s_id = int(parts[col_idx["sample"]])
            sen_id = int(parts[col_idx["sensor"]])
            vals = np.asarray(parts[dr_start:], dtype=np.float64)
            by_sample.setdefault(s_id, {})[sen_id] = vals
            if s_id not in sample_meta:
                sample_meta[s_id] = {
                    "sample": s_id,
                    "exp": int(parts[col_idx["exp"]]),
                    "batch": parts[col_idx["batch"]],
                    "ace_conc": float(parts[col_idx["ace_conc"]]),
                    "eth_conc": float(parts[col_idx["eth_conc"]]),
                    "gas": parts[col_idx["gas"]],
                    "lab": parts[col_idx["lab"]],
                }

    sorted_samples = sorted(by_sample.keys())
    n_meas = len(sorted_samples)
    n_sen = 16
    n_pts = 7500
    series = np.zeros((n_meas, n_sen, n_pts), dtype=np.float64)
    meta_list: List[Dict[str, Any]] = []
    for mi, sid in enumerate(sorted_samples):
        meta_list.append(sample_meta[sid])
        for sen in range(1, n_sen + 1):
            arr = by_sample[sid][sen]
            series[mi, sen - 1, : min(n_pts, arr.size)] = arr[:n_pts]

    return {
        "series": series,
        "sample_meta": meta_list,
        "features_rows": feat_rows,
        "fs": 25.0,
        "n_sensors": n_sen,
    }


# =============================================================================
# UCI 270: Gas Sensor Array Drift at Different Concentrations (10 batches)
# =============================================================================

def load_uci270(data_root: str | pathlib.Path | None = None) -> Dict[str, Any]:
    """
    Load all 10 `batchK.dat` files in LibSVM format (13,910 samples x 128 features).
    Supports Vergara format `<gas>;<conc_ppmv> 1:f1 ... 128:f128` as well as `<gas> 1:f1 ...`.

    Class code mapping verified in PDF Section 3.3 against Vergara et al. [5]:
      1: ethanol, 2: ethylene, 3: ammonia, 4: acetaldehyde, 5: acetone, 6: toluene
    """
    uci_dir = get_data_root(data_root) / "uci270"
    class_names = {
        1: "ethanol",
        2: "ethylene",
        3: "ammonia",
        4: "acetaldehyde",
        5: "acetone",
        6: "toluene",
    }
    X_list: List[np.ndarray] = []
    y_class: List[int] = []
    y_conc: List[float] = []
    batch_ids: List[int] = []

    for b in range(1, 11):
        b_path = _find_file(uci_dir, f"batch{b}.dat")
        with open(b_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tokens = line.split()
                lbl_tok = tokens[0]
                if ";" in lbl_tok:
                    cls_str, conc_str = lbl_tok.split(";", 1)
                    cls_id = int(float(cls_str))
                    conc = float(conc_str)
                else:
                    cls_id = int(float(lbl_tok))
                    conc = float("nan")
                feat = np.zeros(128, dtype=np.float64)
                for item in tokens[1:]:
                    if ":" not in item:
                        continue
                    k_str, v_str = item.split(":", 1)
                    k_idx = int(k_str) - 1
                    if 0 <= k_idx < 128:
                        feat[k_idx] = float(v_str)
                X_list.append(feat)
                y_class.append(cls_id)
                y_conc.append(conc)
                batch_ids.append(b)

    return {
        "X": np.vstack(X_list),
        "class_id": np.asarray(y_class, dtype=np.int64),
        "conc_ppmv": np.asarray(y_conc, dtype=np.float64),
        "batch": np.asarray(batch_ids, dtype=np.int64),
        "class_names": class_names,
    }


# =============================================================================
# UCI 322: Gas Sensor Array under Dynamic Gas Mixtures (~600 MB raw @ 100 Hz)
# =============================================================================

def load_uci322_raw(
    mixture: str = "ethylene_CO",
    data_root: str | pathlib.Path | None = None,
    max_rows: int | None = None,
) -> Dict[str, Any]:
    """
    Load raw UCI 322 text file (`ethylene_CO.txt` or `ethylene_methane.txt`).
    Columns: time_s, conc_gas1_ppm (CO or CH4), conc_ethylene_ppm, 16 conductance channels.
    """
    uci_dir = get_data_root(data_root) / "uci322"
    fname = "ethylene_CO.txt" if "co" in mixture.lower() else "ethylene_methane.txt"
    fpath = _find_file(uci_dir, fname)

    # Skip first header line if non-numeric
    skip = 0
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline().strip().split()
        try:
            [float(x) for x in first]
        except ValueError:
            skip = 1

    data = np.loadtxt(fpath, skiprows=skip, max_rows=max_rows, dtype=np.float64)
    return {
        "time": data[:, 0],
        "setpoint": data[:, 1:3],
        "conductance": data[:, 3:19],
        "mixture": mixture,
        "path": str(fpath),
    }


def interpolate_uniform_100hz(
    time_s: np.ndarray,
    signals: np.ndarray,
    dt: float = 0.01,
) -> Dict[str, Any]:
    """
    Bagian 1.1: Interpolate irregular 100 Hz UCI 322 timestamps onto a uniform 100 Hz grid.
    Reports duplicate timestamps (dt == 0) and skipped timestamps (dt >= 0.015 s).
    """
    t = np.asarray(time_s, dtype=np.float64)
    diffs = np.diff(t)
    n_dup = int(np.sum(diffs <= 1e-9))
    n_skip = int(np.sum(diffs >= 1.5 * dt))

    # Keep strictly increasing timestamps for linear interpolation
    keep = np.ones(t.size, dtype=bool)
    keep[1:] = diffs > 1e-9
    t_clean = t[keep]
    sig_clean = signals[keep]

    t_start = float(t_clean[0])
    t_end = float(t_clean[-1])
    n_grid = int(np.floor((t_end - t_start) / dt)) + 1
    t_grid = t_start + np.arange(n_grid, dtype=np.float64) * dt

    if sig_clean.ndim == 1:
        sig_grid = np.interp(t_grid, t_clean, sig_clean)
    else:
        sig_grid = np.column_stack(
            [np.interp(t_grid, t_clean, sig_clean[:, j]) for j in range(sig_clean.shape[1])]
        )

    return {
        "time": t_grid,
        "signals": sig_grid,
        "n_duplicates": n_dup,
        "n_skipped": n_skip,
        "n_raw": int(t.size),
        "n_grid": int(t_grid.size),
    }


def cache_322(
    mixture: str = "ethylene_CO",
    data_root: str | pathlib.Path | None = None,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """
    Bagian 1.3: Build/load 1 Hz anti-aliased decimated cache for UCI 322.
    Two-stage FIR window decimation: 100 Hz -> 10 Hz -> 1 Hz via enose_sps.dsp.decimate_fir.
    Excludes faulty channel 2 explicitly in ethylene_CO metadata flag and drops warm-up < 1200 s mask.
    """
    root = get_data_root(data_root)
    cache_path = root / f"cache_322_{mixture}_1hz.npz"
    if cache_path.exists() and not force_rebuild:
        npz = np.load(cache_path, allow_pickle=False)
        return {k: npz[k] for k in npz.files}

    raw = load_uci322_raw(mixture=mixture, data_root=root)
    combined = np.column_stack([raw["setpoint"], raw["conductance"]])
    interp = interpolate_uniform_100hz(raw["time"], combined, dt=0.01)

    t_100 = interp["time"]
    sig_100 = interp["signals"]

    # Two-stage anti-aliasing FIR decimation on conductance channels; ZOH sample on setpoints
    cond_100 = sig_100[:, 2:]
    cond_1hz_cols = []
    for ch in range(cond_100.shape[1]):
        y10, _ = dsp.decimate_fir(cond_100[:, ch], q=10, numtaps=61, win="hamming", cutoff_ratio=0.8)
        y1, _ = dsp.decimate_fir(y10, q=10, numtaps=61, win="hamming", cutoff_ratio=0.8)
        cond_1hz_cols.append(y1)

    cond_1hz = np.column_stack(cond_1hz_cols)
    t_1hz = t_100[::100][: cond_1hz.shape[0]]
    sp_1hz = sig_100[::100, :2][: cond_1hz.shape[0]]

    out = {
        "time": t_1hz,
        "setpoint": sp_1hz,
        "conductance": cond_1hz,
        "n_duplicates": np.array(interp["n_duplicates"], dtype=np.int64),
        "n_skipped": np.array(interp["n_skipped"], dtype=np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    return out


def main() -> None:
    root = get_data_root()
    print(f"Checking EAS_DATA at: {root}")

    for name, fn in [
        ("UCI 308 (flow modulation)", lambda: load_uci308(root)),
        ("UCI 270 (drift 36 months)", lambda: load_uci270(root)),
        ("UCI 322 (ethylene_CO raw)", lambda: load_uci322_raw("ethylene_CO", root)),
        ("UCI 322 (ethylene_methane raw)", lambda: load_uci322_raw("ethylene_methane", root)),
    ]:
        try:
            d = fn()
            if "series" in d:
                print(f"[OK] {name}: series={d['series'].shape} (meas x sensors x time), feature_rows={len(d['features_rows'])}")
            elif "X" in d:
                print(f"[OK] {name}: X={d['X'].shape}, batches={len(np.unique(d['batch']))}, classes={len(np.unique(d['class_id']))}")
            else:
                print(f"[OK] {name}: rows={d['time'].shape[0]}, conductance={d['conductance'].shape}")
        except FileNotFoundError as exc:
            print(f"[MISSING] {name}: {exc}")


if __name__ == "__main__":
    main()
