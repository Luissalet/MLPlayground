# ML Playground

A desktop application for researchers to quickly fit small regression models
on their own CSV/Excel/Parquet files. Runs fully offline. No cloud, no
internet. Just drag a file in and click Train.

Built with **Tauri v2** (Rust shell) + **React** frontend + a **FastAPI**
Python sidecar for the ML heavy lifting.

## What it does

- Load CSV, Excel, or Parquet — defensive parsing handles UTF-16, European
  decimals, multi-sheet Excel, and mangled separators automatically.
- EDA: per-column stats, null mechanism detection (MCAR/MAR/NMAR),
  correlation matrix, quality score, normalization suggestions.
- Node-based pipelines for imputation, normalization, one-hot encoding,
  outlier removal, filter rows, derived columns.
- Regression with 6 backends: Linear (OLS/Ridge/Lasso/ElasticNet), Random
  Forest, Gradient Boosting, XGBoost, Gaussian Process (with uncertainty),
  MLP (sklearn's MLPRegressor).
- Save/load entire sessions as a portable `.mlpx` file.

## Project layout

```
ml-playground/
├── backend/              # Python FastAPI sidecar
│   ├── main.py           # Entry point — prints chosen port to stdout
│   ├── api/              # FastAPI routers
│   └── core/             # parsing, analysis, pipeline, training, models
├── frontend/
│   ├── src/              # React + TypeScript
│   └── src-tauri/        # Rust shell + sidecar lifecycle + bundling
├── package.json          # Top-level scripts (dev, setup, build)
└── README.md
```

## Prerequisites (Windows-first)

1. **Node.js 20+** — https://nodejs.org
2. **Python 3.11** (the backend pins against 3.11) — https://www.python.org
3. **Rust** via `rustup` — https://rustup.rs  (installs `cargo`)
4. On Windows you will also need the *Microsoft C++ Build Tools* (Tauri's
   prerequisite page walks through this): https://tauri.app/start/prerequisites

Optional for building an installer (release only):
- **WebView2** runtime (Windows 11 ships with it)
- **NSIS** or the MSI target — handled by `tauri build`

## First-time setup

```bash
# 1. Install everything
npm install                          # root-level: just concurrently
npm run setup                        # frontend deps + python deps

# Or manually:
cd frontend && npm install && cd ..
cd backend  && pip install -r requirements.txt
```

## Running in dev mode

```bash
cd frontend
npm run tauri dev
```

That command launches the Tauri shell, which in turn spawns `python -u
../../backend/main.py`. The sidecar picks a free port, prints
`ML_PLAYGROUND_PORT=XXXX`, and the frontend picks it up via an event.

If you want to run the backend standalone (e.g. to poke at the API with
curl):

```bash
cd backend
python main.py
```

## Building a release installer

```bash
# 1. Bundle the Python sidecar into a single binary
cd backend
python build_sidecar.py
# outputs: frontend/src-tauri/binaries/ml-playground-sidecar[.exe]

# 2. Build the Tauri app (MSI + NSIS on Windows)
cd ../frontend
npm run tauri build
```

The installers land in `frontend/src-tauri/target/release/bundle/`.

## Tech choices worth knowing

- **PyTorch is not bundled.** MLPs use sklearn's `MLPRegressor`. Keeps the
  installer ~450 MB instead of ~1 GB. PyTorch can be added later as an
  optional download if users want deep models.
- **Ephemeral port.** The sidecar binds to `127.0.0.1:0` and prints the
  assigned port to stdout. The Tauri shell reads that line and proxies all
  HTTP calls so the frontend never needs to know the port.
- **`.mlpx` file format.** Zip containing parquet datasets + joblib models
  + JSON manifest. Portable, inspectable with any zip tool.

## License

Proprietary — commercialization plans deferred. MVP for a small number of
university beta testers.
