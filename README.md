# Exoplanet Detection & Physical Characterization

An end-to-end, **100% offline-ready** scientific pipeline and interactive Streamlit dashboard for detecting transiting exoplanets in NASA Kepler photometry and estimating their physical properties.

## Scientific Pipeline

1. **Offline Data Ingestion (`prepare_data.py`)**: Uses `lightkurve` to fetch and cache single-quarter NASA Kepler light curves (4 confirmed exoplanet hosts + 2 false-positive / non-transiting stars) into `data/stars/` with target metadata in `data/stars_metadata.json`.
2. **Signal Processing (`src/pipeline.py`)**:
   - Removes NaNs and $>5\sigma$ upward cosmic-ray outliers.
   - Detrends stellar rotational variability via iterative gap-aware **Savitzky-Golay filtering** (`scipy.signal.savgol_filter`), normalizing baseline flux to `1.0`.
   - Runs a **Box Least Squares (BLS)** periodogram (`astropy.timeseries.BoxLeastSquares`) to identify orbital period ($P$), transit epoch ($t_0$), duration, and transit depth ($\delta$).
   - Phase-folds the detrended light curve and bins it into a **201-bin Global View** (full orbit) and a **61-bin Local View** (zoomed around phase `0.0`).
3. **Physical Parameter Extraction (`src/physics.py`)**:
   - Computes orbital period (days), transit depth (`%` and `ppm`), transit duration (hours), and estimated planet radius via $R_p = R_* \sqrt{\delta}$ in Earth radii ($R_\oplus$) and Jupiter radii ($R_J$), plus size classification.
4. **Dual-View 1D CNN (`src/model.py` & `train_model.py`)**:
   - PyTorch Dual-View 1D Convolutional Neural Network trained on ~2,000 samples constructed on real Kepler noise baselines (U-shaped planetary transits vs. V-shaped eclipsing binaries, sinusoidal stellar spots, step/glitch artifacts, and pure noise).
   - Saves model weights to `models/exoplanet_cnn.pth` and evaluation metrics to `models/metrics.json`.

## Project Structure

```text
exoplanet-detection/
├── app.py                   # 100% offline Streamlit dashboard (2 tabs)
├── prepare_data.py          # NASA Kepler light-curve downloader & local cache
├── train_model.py           # Dataset generator, CNN trainer & verifier
├── requirements.txt         # Python dependencies
├── run.bat                  # Windows 1-click launcher
├── .streamlit/config.toml   # Dark theme configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py          # Cleaning, Savitzky-Golay, BLS, phase-folding
│   ├── physics.py           # Transit depth -> planet radius & categorization
│   └── model.py             # PyTorch Dual-View 1D CNN
├── data/
│   ├── stars_metadata.json
│   └── stars/*.csv
└── models/
    ├── exoplanet_cnn.pth
    └── metrics.json
```

## Quick Start (Windows)

```bat
run.bat
```

Or manually:

```bash
pip install -r requirements.txt
python prepare_data.py
python train_model.py
streamlit run app.py
```
