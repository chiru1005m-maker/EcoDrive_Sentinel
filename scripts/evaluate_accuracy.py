from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
from rich import print as rprint
from rich.table import Table
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scripts.train_universal import build_chronological_split

SEQUENCE_LEN = 30
N_FEATURES = 5
VAL_RATIO = 0.10
DEFAULT_MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "universal_battery_master.npy"
DEFAULT_TOYOTA_DIR = PROJECT_ROOT / "data" / "processed" / "toyota_batches"
DEFAULT_ONNX_PATH = PROJECT_ROOT / "onnx" / "cnn_lstm_universal_quantized.onnx"


def _load_validation_windows(
    master_path: Path = DEFAULT_MASTER_PATH,
    toyota_dir: Path = DEFAULT_TOYOTA_DIR,
    val_ratio: float = VAL_RATIO,
    gap: int = SEQUENCE_LEN,
    max_eval: int = 5000,
) -> tuple[np.ndarray, dict[str, object]]:
    """
    Load a leak-free chronological validation slice matching the exact
    [v, i, t, soc, capacity_fade] (N, 30, 5) schema used by train_universal.py.

    Prefers data/processed/universal_battery_master.npy (already [0, 1] scaled).
    If missing or unreadable (e.g. OneDrive cloud-only placeholder), falls back
    to data/processed/toyota_batches/batch_*.npy and fits per-channel min-max
    scaling strictly on the train block to avoid data leakage.
    """
    # Track 1: Primary master tensor (skip instantly if OneDrive cloud-only placeholder)
    if master_path.exists():
        import os

        _CLOUD_ATTR_MASK = 0x401000
        try:
            if getattr(os.stat(master_path), "st_file_attributes", 0) & _CLOUD_ATTR_MASK:
                raise OSError("OneDrive cloud-only placeholder (RECALL_ON_DATA_ACCESS)")
            data = np.load(str(master_path), mmap_mode="r")
            n_total = int(data.shape[0])
            train_idx, val_idx = build_chronological_split(
                n_total=n_total, val_ratio=val_ratio, gap=gap, max_samples=0
            )
            if max_eval > 0 and len(val_idx) > max_eval:
                rng = np.random.default_rng(42)
                eval_idx = np.sort(rng.choice(val_idx, max_eval, replace=False))
            else:
                eval_idx = val_idx

            val_windows = np.array(data[eval_idx], dtype=np.float32)
            np.nan_to_num(val_windows, copy=False, nan=0.0)
            val_windows = np.clip(val_windows, 0.0, 1.0)
            info = {
                "source": str(master_path.relative_to(PROJECT_ROOT)),
                "n_total": n_total,
                "train_count": len(train_idx),
                "val_pool": len(val_idx),
                "eval_count": len(eval_idx),
                "gap": int(val_idx.min() - train_idx.max()),
                "overlap": int(len(np.intersect1d(train_idx, val_idx))),
            }
            return val_windows, info
        except OSError as exc:
            print(
                f"WARNING: Could not read {master_path} ({exc}). "
                "If stored on OneDrive, mark it 'Always keep on this device'. "
                "Falling back to local toyota_batches/...",
                file=sys.stderr,
            )

    # Track 2: Local Toyota batch fallback
    batch_files = sorted(glob.glob(str(toyota_dir / "batch_*.npy")))
    if not batch_files:
        raise FileNotFoundError(
            f"Neither {master_path} nor {toyota_dir}/batch_*.npy is available for evaluation."
        )

    import os

    arrays = []
    skipped_cloud = 0
    _CLOUD_ATTR_MASK = 0x401000  # FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
    for bf in batch_files:
        try:
            attrs = getattr(os.stat(bf), "st_file_attributes", 0)
            if attrs & _CLOUD_ATTR_MASK:
                skipped_cloud += 1
                continue
            arr = np.load(bf)
        except OSError:
            skipped_cloud += 1
            continue
        if arr.ndim == 3 and arr.shape[1] == SEQUENCE_LEN and arr.shape[2] == N_FEATURES:
            arrays.append(arr.astype(np.float32, copy=False))

    if skipped_cloud:
        print(
            f"WARNING: Skipped {skipped_cloud}/{len(batch_files)} unreadable/cloud-only batch file(s) "
            "in data/processed/toyota_batches/. Mark the folder 'Always keep on this device' for full coverage.",
            file=sys.stderr,
        )

    if not arrays:
        raise FileNotFoundError(
            f"No readable (B, {SEQUENCE_LEN}, {N_FEATURES}) arrays found in {toyota_dir}."
        )

    all_windows = np.concatenate(arrays, axis=0)
    np.nan_to_num(all_windows, copy=False, nan=0.0)
    n_total = int(all_windows.shape[0])

    train_idx, val_idx = build_chronological_split(
        n_total=n_total, val_ratio=val_ratio, gap=gap, max_samples=0
    )

    # Fit min-max bounds strictly on train block (zero validation leakage)
    train_slice = all_windows[train_idx]
    lo = train_slice.min(axis=(0, 1))
    hi = train_slice.max(axis=(0, 1))
    span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)

    if max_eval > 0 and len(val_idx) > max_eval:
        rng = np.random.default_rng(42)
        eval_idx = np.sort(rng.choice(val_idx, max_eval, replace=False))
    else:
        eval_idx = val_idx

    val_windows = (all_windows[eval_idx] - lo) / span
    val_windows = np.clip(val_windows, 0.0, 1.0).astype(np.float32)

    source_note = f"{toyota_dir.relative_to(PROJECT_ROOT)} ({len(arrays)}/{len(batch_files)} batches"
    if skipped_cloud:
        source_note += f", {skipped_cloud} cloud-only skipped"
    source_note += ", train-fit min-max)"
    info = {
        "source": source_note,
        "n_total": n_total,
        "train_count": len(train_idx),
        "val_pool": len(val_idx),
        "eval_count": len(eval_idx),
        "gap": int(val_idx.min() - train_idx.max()),
        "overlap": int(len(np.intersect1d(train_idx, val_idx))),
    }
    return val_windows, info


def evaluate_accuracy(
    master_path: Path = DEFAULT_MASTER_PATH,
    toyota_dir: Path = DEFAULT_TOYOTA_DIR,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    max_eval: int = 5000,
) -> dict[str, float]:
    if not onnx_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {onnx_path}. "
            "Export or hydrate onnx/cnn_lstm_universal_quantized.onnx before running evaluation."
        )

    print("Loading leak-free validation windows ([v, i, t, soc, capacity_fade])...")
    val_windows, split_info = _load_validation_windows(
        master_path=master_path,
        toyota_dir=toyota_dir,
        val_ratio=VAL_RATIO,
        gap=SEQUENCE_LEN,
        max_eval=max_eval,
    )

    # Exact target formula from scripts/train_universal.py UniversalBatteryDataset
    y_true = np.clip(1.0 - val_windows[:, :, 4].mean(axis=1), 0.0, 1.0).astype(np.float64)

    print(f"Loading ONNX Model: {onnx_path}...")
    try:
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    except OSError as exc:
        raise OSError(
            f"Failed to load {onnx_path}: {exc}. "
            "If stored on OneDrive, mark it 'Always keep on this device'."
        ) from exc
    input_name = session.get_inputs()[0].name

    print(f"Running Inference on {len(val_windows):,} windows (batch_size=1)...")
    preds = np.empty(len(val_windows), dtype=np.float64)
    latencies_ms = np.empty(len(val_windows), dtype=np.float64)
    for i in range(len(val_windows)):
        x_in = val_windows[i : i + 1]
        t0 = time.perf_counter()
        out = session.run(None, {input_name: x_in})[0]
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0
        preds[i] = float(np.squeeze(out))

    assert np.isfinite(preds).all(), "ONNX model produced non-finite predictions!"

    y_true_pct = y_true * 100.0
    y_pred_pct = np.clip(preds, 0.0, 1.0) * 100.0

    mae_pct = float(mean_absolute_error(y_true_pct, y_pred_pct))
    rmse_pct = float(np.sqrt(mean_squared_error(y_true_pct, y_pred_pct)))
    r2 = float(r2_score(y_true_pct, y_pred_pct))
    accuracy_pct = 100.0 - mae_pct
    mean_lat_ms = float(latencies_ms.mean())

    table = Table(title=f"ONNX Model Accuracy Report ({onnx_path.name})", style="cyan")
    table.add_column("Metric", style="bold white")
    table.add_column("Value", style="green")
    table.add_row("Data Source", str(split_info["source"]))
    table.add_row("Feature Schema", "\\[v, i, t, soc, capacity_fade] × 30 steps")
    table.add_row(
        "Chronological Split",
        f"train={split_info['train_count']:,} | val={split_info['val_pool']:,} | gap={split_info['gap']} | overlap={split_info['overlap']}",
    )
    table.add_row("Evaluated Val Samples", f"{split_info['eval_count']:,}")
    table.add_row("Variance-Explained (R² Score)", f"{r2 * 100.0:.2f}%")
    table.add_row("Mean Absolute Error (MAE)", f"{mae_pct:.2f}% points")
    table.add_row("Root Mean Squared Error (RMSE)", f"{rmse_pct:.2f}% points")
    table.add_row("Accuracy (100 - MAE)", f"{accuracy_pct:.2f}%")
    table.add_row("Mean CPU Latency", f"{mean_lat_ms:.3f} ms / window")
    rprint(table)

    return {
        "r2_pct": r2 * 100.0,
        "mae_pct": mae_pct,
        "rmse_pct": rmse_pct,
        "accuracy_pct": accuracy_pct,
        "mean_latency_ms": mean_lat_ms,
        "n_samples": float(len(val_windows)),
    }


if __name__ == "__main__":
    try:
        evaluate_accuracy()
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
