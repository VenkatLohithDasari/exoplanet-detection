"""Generate a Kepler-noise-backed dataset, train DualViewExoplanetCNN, and verify on real stars."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.model import DualViewExoplanetCNN, get_device, predict_exoplanet_probability
from src.physics import compute_physical_parameters
from src.pipeline import (
    GLOBAL_BINS,
    LOCAL_BINS,
    clean_light_curve,
    flatten_light_curve,
    generate_views,
    load_light_curve_csv,
    phase_fold,
    process_light_curve,
    run_bls,
)


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
STARS_DIR = DATA_DIR / "stars"
METADATA_PATH = DATA_DIR / "stars_metadata.json"
MODELS_DIR = ROOT_DIR / "models"
WEIGHTS_PATH = MODELS_DIR / "exoplanet_cnn.pth"
METRICS_PATH = MODELS_DIR / "metrics.json"


def _load_real_kepler_baselines() -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract real Kepler timestamps and out-of-transit noise residuals from cached stars."""
    baselines: list[tuple[np.ndarray, np.ndarray]] = []

    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        for item in metadata:
            csv_path = STARS_DIR / item["csv_file"]
            if not csv_path.exists():
                continue
            t_raw, f_raw = load_light_curve_csv(csv_path)
            t_clean, f_clean = clean_light_curve(t_raw, f_raw)
            flat, _ = flatten_light_curve(t_clean, f_clean)
            # Extract noise residuals; for planet/EB hosts, clip deep dips to isolate true Kepler noise
            resid = flat - 1.0
            mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
            sigma = max(mad, 1e-5)
            # Replace extreme transit/eclipse dips (> 3.2 sigma below 0) with local noise draws
            rng = np.random.default_rng(42)
            inlier_pool = resid[(resid > -3.0 * sigma) & (resid < 3.0 * sigma)]
            if len(inlier_pool) >= 100:
                clean_resid = resid.copy()
                bad_mask = (resid <= -3.2 * sigma) | (resid >= 4.0 * sigma)
                if np.any(bad_mask):
                    clean_resid[bad_mask] = rng.choice(inlier_pool, size=int(np.sum(bad_mask)), replace=True)
                baselines.append((t_clean, clean_resid))

    if not baselines:
        # Fallback if prepare_data.py wasn't run yet
        rng = np.random.default_rng(42)
        t = np.arange(0.0, 90.0, 29.42 / (60.0 * 24.0))
        noise = rng.normal(0.0, 2.5e-4, size=len(t))
        baselines.append((t, noise))

    return baselines


def _sample_noise_baseline(
    baselines: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a real Kepler time-and-noise baseline with random circular shift and noise scaling."""
    base_t, base_resid = baselines[int(rng.integers(0, len(baselines)))]
    shift = int(rng.integers(0, len(base_resid)))
    resid = np.roll(base_resid, shift).copy()
    if rng.random() < 0.5:
        resid = resid[::-1].copy()

    # Modest noise amplitude augmentation + subtle correlated red noise
    scale = float(rng.uniform(0.6, 1.6))
    resid = resid * scale
    white_std = float(np.std(resid))
    if rng.random() < 0.6:
        phi = float(rng.uniform(0.2, 0.7))
        red = np.zeros_like(resid)
        eps = rng.normal(0.0, white_std * float(rng.uniform(0.15, 0.55)), size=len(resid))
        for i in range(1, len(resid)):
            red[i] = phi * red[i - 1] + eps[i]
        resid = resid + red

    return base_t.copy(), 1.0 + resid


def _trapezoid_transit_signal(
    phase: np.ndarray,
    duration_phase: float,
    depth: float,
    ingress_frac: float,
    center_phase: float = 0.0,
) -> np.ndarray:
    """Compute a box/trapezoidal transit dip in phase space (0 outside transit, -depth inside).

    ingress_frac in [0.04, 0.22] yields flat-bottomed U-shaped planetary transits;
    ingress_frac in [0.44, 0.50] yields pointed V-shaped eclipsing binaries.
    """
    dp = np.abs(((phase - center_phase + 0.5) % 1.0) - 0.5)
    half_dur = 0.5 * duration_phase
    tau = max(ingress_frac * duration_phase, 1e-4)
    half_flat = max(half_dur - tau, 0.0)

    signal = np.zeros_like(phase, dtype=np.float64)
    flat_mask = dp <= half_flat
    signal[flat_mask] = -depth

    wing_mask = (dp > half_flat) & (dp < half_dur)
    if np.any(wing_mask):
        frac = (half_dur - dp[wing_mask]) / tau
        # Smooth cosine-blended wings for realistic limb-darkened U-shape when ingress_frac <= 0.25
        if ingress_frac <= 0.28:
            frac = 0.5 * (1.0 - np.cos(np.pi * np.clip(frac, 0.0, 1.0)))
        signal[wing_mask] = -depth * np.clip(frac, 0.0, 1.0)

    return signal


def _build_positive_sample(
    baselines: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a planetary transit sample (U-shaped box/trapezoid) on real Kepler noise."""
    t, flux = _sample_noise_baseline(baselines, rng)

    period = float(np.exp(rng.uniform(math.log(0.65), math.log(18.0))))
    t0 = float(rng.uniform(t[0], t[0] + period))
    duration_days = float(rng.uniform(0.045, min(0.28, 0.25 * period)))
    # Cover rocky Super-Earths (~120 ppm) through Hot Jupiters (~2.5%)
    depth = float(np.exp(rng.uniform(math.log(1.3e-4), math.log(2.5e-2))))
    ingress_frac = float(rng.uniform(0.05, 0.24))

    # Optional stellar rotational trend (slow enough to be flattened by Savitzky-Golay)
    if rng.random() < 0.65:
        rot_p = float(rng.uniform(4.5, 20.0))
        rot_amp = float(rng.uniform(0.0005, 0.008))
        flux = flux + rot_amp * np.sin(2.0 * np.pi * t / rot_p + rng.uniform(0.0, 2.0 * np.pi))

    true_phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    transit = _trapezoid_transit_signal(
        true_phase,
        duration_phase=duration_days / period,
        depth=depth,
        ingress_frac=ingress_frac,
    )
    flux = flux + transit

    flat, _ = flatten_light_curve(t, flux)

    # Slight BLS-like discretization jitter on epoch/duration
    jitter_t0 = t0 + float(rng.normal(0.0, 0.04 * duration_days))
    jitter_dur = duration_days * float(rng.uniform(0.85, 1.15))
    phase, phase_flux = phase_fold(t, flat, period, jitter_t0)
    views = generate_views(phase, phase_flux, period, jitter_dur)
    return views["global_view"], views["local_view"]


def _build_eb_sample(
    baselines: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a V-shaped eclipsing binary sample (often with secondary eclipse)."""
    t, flux = _sample_noise_baseline(baselines, rng)

    period = float(np.exp(rng.uniform(math.log(0.6), math.log(12.0))))
    t0 = float(rng.uniform(t[0], t[0] + period))
    duration_days = float(rng.uniform(0.07, min(0.32, 0.28 * period)))
    primary_depth = float(np.exp(rng.uniform(math.log(0.0025), math.log(0.25))))
    ingress_frac = float(rng.uniform(0.43, 0.50))  # Sharp V-shape

    true_phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    signal = _trapezoid_transit_signal(
        true_phase,
        duration_phase=duration_days / period,
        depth=primary_depth,
        ingress_frac=ingress_frac,
        center_phase=0.0,
    )

    # 80% include a detectable secondary eclipse (at phase ~0.5 or eccentric offset)
    if rng.random() < 0.80:
        sec_center = float(rng.choice([-0.5, 0.5]) + rng.uniform(-0.12, 0.12))
        sec_center = ((sec_center + 0.5) % 1.0) - 0.5
        sec_depth = primary_depth * float(rng.uniform(0.12, 0.90))
        sec_dur = duration_days * float(rng.uniform(0.8, 1.2))
        signal += _trapezoid_transit_signal(
            true_phase,
            duration_phase=sec_dur / period,
            depth=sec_depth,
            ingress_frac=float(rng.uniform(0.40, 0.50)),
            center_phase=sec_center,
        )

    # Optional ellipsoidal modulation
    if rng.random() < 0.5:
        ellip_amp = primary_depth * float(rng.uniform(0.02, 0.12))
        signal -= ellip_amp * np.cos(4.0 * np.pi * true_phase)

    flux = flux + signal
    flat, _ = flatten_light_curve(t, flux)
    phase, phase_flux = phase_fold(t, flat, period, t0)
    views = generate_views(phase, phase_flux, period, duration_days)
    return views["global_view"], views["local_view"]


def _build_stellar_spot_sample(
    baselines: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate sinusoidal stellar spot / rotational modulation negative sample."""
    t, flux = _sample_noise_baseline(baselines, rng)

    rot_period = float(np.exp(rng.uniform(math.log(0.6), math.log(6.0))))
    amp1 = float(np.exp(rng.uniform(math.log(0.0008), math.log(0.03))))
    amp2 = amp1 * float(rng.uniform(0.0, 0.5))
    phi1 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * np.pi))

    spot_wave = amp1 * np.sin(2.0 * np.pi * t / rot_period + phi1) + amp2 * np.sin(
        4.0 * np.pi * t / rot_period + phi2
    )
    flux = flux + spot_wave
    flat, _ = flatten_light_curve(t, flux)

    # Fold on the rotational period centered at minimum
    fold_p = rot_period
    t0_min = float(t[int(np.argmin(flat[: min(len(flat), int(fold_p * 50) + 10)]))])
    dur = float(rng.uniform(0.08, min(0.25, 0.35 * fold_p)))
    phase, phase_flux = phase_fold(t, flat, fold_p, t0_min)
    views = generate_views(phase, phase_flux, fold_p, dur)
    return views["global_view"], views["local_view"]


def _build_glitch_sample(
    baselines: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate sudden step discontinuity or glitch artifact negative sample."""
    t, flux = _sample_noise_baseline(baselines, rng)

    kind = rng.choice(["step", "spike", "ramp"])
    idx0 = int(rng.integers(len(t) // 6, 5 * len(t) // 6))
    amp = float(np.exp(rng.uniform(math.log(0.001), math.log(0.04))))

    if kind == "step":
        flux[idx0:] -= amp
    elif kind == "spike":
        width = int(rng.integers(1, 3))
        flux[idx0 : idx0 + width] -= amp * float(rng.uniform(0.8, 1.5))
        n_extra = int(rng.integers(0, 3))
        for _ in range(n_extra):
            s_idx = int(rng.integers(10, len(t) - 10))
            w_extra = int(rng.integers(1, 3))
            flux[s_idx : s_idx + w_extra] -= amp * float(rng.uniform(0.5, 1.2))
    else:
        # Sharp drop followed by exponential recovery (thermal/pixel sensitivity drop)
        tau = float(rng.uniform(0.2, 2.5))
        dt = np.maximum(t[idx0:] - t[idx0], 0.0)
        flux[idx0:] -= amp * np.exp(-dt / tau)

    flat, _ = flatten_light_curve(t, flux)
    period = float(rng.uniform(2.0, 24.0))
    t0 = float(t[idx0])
    dur = float(rng.uniform(0.035, 0.16))
    phase, phase_flux = phase_fold(t, flat, period, t0)
    views = generate_views(phase, phase_flux, period, dur)
    return views["global_view"], views["local_view"]


def _build_pure_noise_sample(
    baselines: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    use_bls_centering: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate pure Kepler noise negative sample, mimicking BLS max-noise-dip alignment."""
    t, flux = _sample_noise_baseline(baselines, rng)
    flat, _ = flatten_light_curve(t, flux)

    if use_bls_centering:
        bls_res = run_bls(t, flat, min_period=0.5, max_period=20.0, n_durations=6, frequency_factor=45.0)
        period = bls_res["best_period"]
        t0 = bls_res["best_t0"]
        dur = bls_res["best_duration"]
    else:
        period = float(rng.uniform(0.6, 18.0))
        t0 = float(rng.uniform(t[0], t[0] + period))
        dur = float(rng.uniform(0.05, 0.22))

    phase, phase_flux = phase_fold(t, flat, period, t0)
    views = generate_views(phase, phase_flux, period, dur)
    return views["global_view"], views["local_view"]


def generate_dataset(n_samples: int = 2000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ~2,000 dual-view samples backed by real Kepler noise baselines."""
    rng = np.random.default_rng(seed)
    baselines = _load_real_kepler_baselines()
    print(f"Loaded {len(baselines)} real Kepler noise baseline(s).")

    n_pos = n_samples // 2
    n_neg = n_samples - n_pos

    n_eb = int(round(0.32 * n_neg))
    n_spot = int(round(0.24 * n_neg))
    n_glitch = int(round(0.22 * n_neg))
    n_noise = n_neg - n_eb - n_spot - n_glitch

    g_list: list[np.ndarray] = []
    l_list: list[np.ndarray] = []
    y_list: list[int] = []

    print(
        f"Generating {n_samples} samples: {n_pos} positive (U-transits), "
        f"{n_eb} EBs, {n_spot} spots, {n_glitch} glitches, {n_noise} pure noise..."
    )

    for i in range(n_pos):
        gv, lv = _build_positive_sample(baselines, rng)
        g_list.append(gv)
        l_list.append(lv)
        y_list.append(1)
        if (i + 1) % 250 == 0:
            print(f"  Positive samples: {i + 1}/{n_pos}")

    for _ in range(n_eb):
        gv, lv = _build_eb_sample(baselines, rng)
        g_list.append(gv)
        l_list.append(lv)
        y_list.append(0)

    for _ in range(n_spot):
        gv, lv = _build_stellar_spot_sample(baselines, rng)
        g_list.append(gv)
        l_list.append(lv)
        y_list.append(0)

    for _ in range(n_glitch):
        gv, lv = _build_glitch_sample(baselines, rng)
        g_list.append(gv)
        l_list.append(lv)
        y_list.append(0)

    for j in range(n_noise):
        # Run actual BLS centering on half of pure noise samples so the CNN sees authentic BLS noise peaks
        gv, lv = _build_pure_noise_sample(baselines, rng, use_bls_centering=(j < n_noise // 2))
        g_list.append(gv)
        l_list.append(lv)
        y_list.append(0)

    X_global = np.stack(g_list, axis=0).astype(np.float32)
    X_local = np.stack(l_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.float32)

    assert X_global.shape == (n_samples, GLOBAL_BINS)
    assert X_local.shape == (n_samples, LOCAL_BINS)
    return X_global, X_local, y


def train_and_evaluate(
    n_samples: int = 2000,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train DualViewExoplanetCNN, save weights & metrics, and verify on 6 cached Kepler stars."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_g, X_l, y = generate_dataset(n_samples=n_samples, seed=seed)

    idx = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=seed
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_g[idx_train]),
        torch.from_numpy(X_l[idx_train]),
        torch.from_numpy(y[idx_train]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_g[idx_val]),
        torch.from_numpy(X_l[idx_val]),
        torch.from_numpy(y[idx_val]),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_g[idx_test]),
        torch.from_numpy(X_l[idx_test]),
        torch.from_numpy(y[idx_test]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    device = get_device(prefer_cuda=True)
    print(f"\nTraining DualViewExoplanetCNN on device: {device}")

    model = DualViewExoplanetCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for bg, bl, by in train_loader:
            bg, bl, by = bg.to(device), bl.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model.forward_logits(bg, bl)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            tr_loss += float(loss.item()) * len(by)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            tr_correct += int((preds == by).sum().item())
            tr_total += len(by)

        scheduler.step()

        model.eval()
        va_loss = 0.0
        va_correct = 0
        va_total = 0
        with torch.no_grad():
            for bg, bl, by in val_loader:
                bg, bl, by = bg.to(device), bl.to(device), by.to(device)
                logits = model.forward_logits(bg, bl)
                loss = criterion(logits, by)
                va_loss += float(loss.item()) * len(by)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                va_correct += int((preds == by).sum().item())
                va_total += len(by)

        tr_loss_avg = tr_loss / tr_total
        va_loss_avg = va_loss / va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total

        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_loss_avg, 5))
        history["val_loss"].append(round(va_loss_avg, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_acc"].append(round(va_acc, 5))

        if va_loss_avg < best_val_loss:
            best_val_loss = va_loss_avg
            torch.save(model.state_dict(), WEIGHTS_PATH)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={tr_loss_avg:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={va_loss_avg:.4f} val_acc={va_acc:.4f}"
            )

    # Evaluate best checkpoint on held-out test set
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    y_prob_all: list[float] = []

    with torch.no_grad():
        for bg, bl, by in test_loader:
            bg, bl = bg.to(device), bl.to(device)
            probs = model(bg, bl).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            y_true_all.extend(by.numpy().astype(int).tolist())
            y_pred_all.extend(preds.tolist())
            y_prob_all.extend(probs.tolist())

    acc = float(accuracy_score(y_true_all, y_pred_all))
    prec = float(precision_score(y_true_all, y_pred_all, zero_division=0))
    rec = float(recall_score(y_true_all, y_pred_all, zero_division=0))
    f1 = float(f1_score(y_true_all, y_pred_all, zero_division=0))
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1]).tolist()

    metrics: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm,
        "dataset": {
            "total_samples": int(n_samples),
            "train_samples": int(len(idx_train)),
            "val_samples": int(len(idx_val)),
            "test_samples": int(len(idx_test)),
            "device": str(device),
        },
        "training_history": history,
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nTest Set Evaluation:")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print(f"  Precision: {prec * 100:.2f}%")
    print(f"  Recall   : {rec * 100:.2f}%")
    print(f"  F1-Score : {f1 * 100:.2f}%")
    print(f"  Confusion Matrix [TN, FP / FN, TP]: {cm}")

    verify_cached_stars(model, device)
    return metrics


def verify_cached_stars(model: DualViewExoplanetCNN, device: torch.device) -> None:
    """Run full pipeline + CNN verification on all 6 cached Kepler stars."""
    if not METADATA_PATH.exists():
        print("Skipping cached-star verification (stars_metadata.json not found).")
        return

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    print("\nVerifying trained model on 6 real cached Kepler stars:")
    print("-" * 92)
    all_correct = True
    for item in metadata:
        csv_path = STARS_DIR / item["csv_file"]
        t_raw, f_raw = load_light_curve_csv(csv_path)
        res = process_light_curve(t_raw, f_raw)
        prob = predict_exoplanet_probability(model, res.global_view, res.local_view, device=device)
        pred_label = 1 if prob >= 0.5 else 0
        pred_str = "CONFIRMED EXOPLANET" if pred_label == 1 else "FALSE POSITIVE / NO PLANET"
        phys = compute_physical_parameters(
            res.best_period,
            res.best_t0,
            res.best_duration,
            res.best_depth,
            stellar_radius_solar=item["stellar_radius_solar"],
        )
        ok = pred_label == int(item["label"])
        all_correct = all_correct and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {item['name']:32s} | Truth={item['label']} | Pred={pred_label} "
            f"(p={prob:.3f}, {pred_str}) | P={phys.orbital_period_days:.3f}d | "
            f"depth={phys.transit_depth_ppm:.0f}ppm | Rp={phys.planet_radius_earth:.2f} R_E ({phys.size_category})"
        )
    print("-" * 92)
    print(f"Cached stars verification: {'ALL 6 CORRECT' if all_correct else 'MISMATCH DETECTED'}")


if __name__ == "__main__":
    train_and_evaluate()
