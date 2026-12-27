# EcoDrive-Sentinel Roadmap & Verified Status

Goal: Predictive maintenance system for EV batteries with a CNN-LSTM RUL model, ONNX edge inference, FastAPI backend, static web dashboard, and LangGraph diagnostic layer.

## Implemented & Verified

- **Data Engineering & Features (`src/core/feature_engine.py`):**
  - [x] `CALCELoader` (12 CSVs, `104,356 × 21`, `0` NaNs) and `SyntheticBatteryGenerator` fallback.
  - [x] Health Indicators: `voltage_drop`, `avg_temperature`, `capacity_fade`, `internal_resistance_proxy`, `charge_time_delta` + `StandardScaler` compatibility.
  - [x] Numeric sanitization for `'[]'` string placeholders in `scripts/evaluate_accuracy.py`.
- **Deep Learning & Quantization (`src/core/predictive_core.py`, `scripts/train_universal.py`, `scripts/quantize_model.py`):**
  - [x] `CNN_LSTM_Regressor` (`1,030,593` params; 3 dilated Conv1d layers `d=1,2,4` + residual skip + 2-layer LSTM `hidden=256`).
  - [x] `nn.HuberLoss` (`delta=0.1` in `train_universal.py`, `delta=10.0` in `predictive_core.py`).
  - [x] Leak-free splits: `GroupShuffleSplit` on `battery_id` (`predictive_core.py`, `evaluate_accuracy.py`) and chronological block split with 30-step gap (`train_universal.py`).
  - [x] ONNX FP32 (`4,036.67 KB` + `.data`) and `vai_q_onnx` post-training INT8 QDQ (`3.73 MB / 3,730.16 KB`, `1.18 ms` mean CPU latency).
- **API, Dashboard & Orchestration (`src/api.py`, `src/dashboard/server.py`, `src/agents/`):**
  - [x] FastAPI REST API (`:8000`) with `/api/v1/health`, `/api/v1/predict-rul`, `/api/v1/diagnose`, `/api/v1/diagnose-sequence`.
  - [x] Static web dashboard (`:8081`) serving UI and `/api/logs`.
  - [x] LangGraph diagnostic pipeline with optional local MongoDB and Ollama integration.
- **Verification (`tests/test_chemistry_accuracy.py`):**
  - [x] NMC (`LiNiMnCoO2`): **94.4%** accuracy (MAE `5.58%`, RMSE `6.17%`).
  - [x] Na-ion: **88.1%** accuracy (MAE `11.92%`, RMSE `14.44%`) after `ChemistryType.NA_ION` enum fix.
  - [ ] LFP (`LiFePO4`): **76.5%** accuracy (MAE `23.55%`, RMSE `29.09%`) — open accuracy gap vs. `80%` threshold.

## Future Work / Hardware Roadmap (Not Yet Implemented)

- [ ] STM32VG (`187 KB`) C-header microcontroller export & deployment.
- [ ] 60% structured pruning of `CNN_LSTM_Regressor`.
- [ ] 8-bit Quantization-Aware Training (QAT).
- [ ] Savitzky-Golay filter for curve denoising.
- [ ] Incremental Capacity Analysis (ICA `dQ/dV`) feature extraction.
- [ ] Voltage Time-Integrals feature engineering.
- [ ] Chemistry-conditioned retraining on non-linear LFP plateau/knee-point curves.
