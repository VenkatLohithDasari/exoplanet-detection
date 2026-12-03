"""Download and cache real NASA Kepler single-quarter light curves for offline demo use."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
STARS_DIR = DATA_DIR / "stars"
METADATA_PATH = DATA_DIR / "stars_metadata.json"

# Six curated target slots: 4 confirmed exoplanet hosts + 2 false-positive / non-transiting stars.
# Each slot provides ordered fallbacks in case a specific MAST query fails or returns sparse data.
TARGET_SLOTS: list[list[dict[str, Any]]] = [
    # Slot 1: Hot Jupiter (deep, classic U-shaped transit)
    [
        {
            "name": "Kepler-8",
            "query": "Kepler-8",
            "stellar_radius_solar": 1.486,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "F8V host star orbited by Hot Jupiter Kepler-8b (P ≈ 3.52 d, ~1.42 R_J).",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "Kepler-6",
            "query": "Kepler-6",
            "stellar_radius_solar": 1.391,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "Metal-rich star orbited by Hot Jupiter Kepler-6b (P ≈ 3.23 d, ~1.32 R_J).",
            "preferred_quarter_idx": 2,
        },
    ],
    # Slot 2: Hot Jupiter / Inflated Gas Giant
    [
        {
            "name": "Kepler-7",
            "query": "Kepler-7",
            "stellar_radius_solar": 1.966,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "Evolved subgiant orbited by low-density Hot Jupiter Kepler-7b (P ≈ 4.89 d).",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "Kepler-5",
            "query": "Kepler-5",
            "stellar_radius_solar": 1.793,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "F-type host star with Hot Jupiter Kepler-5b (P ≈ 3.55 d, ~1.43 R_J).",
            "preferred_quarter_idx": 2,
        },
    ],
    # Slot 3: Sub-Neptune / Neptune-size planet
    [
        {
            "name": "Kepler-4",
            "query": "Kepler-4",
            "stellar_radius_solar": 1.487,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "G0 star hosting Neptune-sized planet Kepler-4b (P ≈ 3.21 d, ~4.0 R_Earth).",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "Kepler-12",
            "query": "Kepler-12",
            "stellar_radius_solar": 1.483,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "G0 host star orbited by transiting gas giant Kepler-12b (P ≈ 4.44 d).",
            "preferred_quarter_idx": 2,
        },
    ],
    # Slot 4: Rocky Super-Earth (short period, shallow transit)
    [
        {
            "name": "Kepler-10",
            "query": "Kepler-10",
            "stellar_radius_solar": 1.056,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "Sun-like star hosting rocky Super-Earth Kepler-10b (P ≈ 0.84 d, ~1.47 R_Earth).",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "Kepler-17",
            "query": "Kepler-17",
            "stellar_radius_solar": 1.050,
            "label": 1,
            "ground_truth": "Confirmed Exoplanet",
            "description": "Active G2V host star with short-period planet Kepler-17b (P ≈ 1.49 d).",
            "preferred_quarter_idx": 2,
        },
    ],
    # Slot 5: False Positive — Eclipsing Binary (V-shaped eclipses / secondary eclipse)
    [
        {
            "name": "KIC 1026032 (Eclipsing Binary)",
            "query": "KIC 1026032",
            "stellar_radius_solar": 1.00,
            "label": 0,
            "ground_truth": "False Positive (Eclipsing Binary)",
            "description": "Known Kepler detached eclipsing binary exhibiting V-shaped eclipses and secondary dips.",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "KIC 2305372 (Eclipsing Binary)",
            "query": "KIC 2305372",
            "stellar_radius_solar": 1.15,
            "label": 0,
            "ground_truth": "False Positive (Eclipsing Binary)",
            "description": "Known Kepler eclipsing binary star (false-positive transit mimic).",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "KIC 4544587 (Eclipsing Binary)",
            "query": "KIC 4544587",
            "stellar_radius_solar": 1.60,
            "label": 0,
            "ground_truth": "False Positive (Eclipsing Binary)",
            "description": "Eccentric eclipsing binary with sharp stellar eclipses and pulsations.",
            "preferred_quarter_idx": 2,
        },
    ],
    # Slot 6: Non-Transiting / Quiet or Variable Star
    [
        {
            "name": "KIC 8006161 (Quiet Solar Analog)",
            "query": "KIC 8006161",
            "stellar_radius_solar": 0.930,
            "label": 0,
            "ground_truth": "Non-Transiting Star",
            "description": "Bright, quiet G-type solar analog observed for asteroseismology with no transiting planets.",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "KIC 12069424 (16 Cyg A)",
            "query": "KIC 12069424",
            "stellar_radius_solar": 1.220,
            "label": 0,
            "ground_truth": "Non-Transiting Star",
            "description": "Bright solar-type star (16 Cyg A) with no detected transiting exoplanets.",
            "preferred_quarter_idx": 2,
        },
        {
            "name": "KIC 6116048 (Variable Star)",
            "query": "KIC 6116048",
            "stellar_radius_solar": 1.220,
            "label": 0,
            "ground_truth": "Non-Transiting Star",
            "description": "Quiet/solar-like Kepler target star with no planetary transits.",
            "preferred_quarter_idx": 2,
        },
    ],
]


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug


def _download_single_quarter(candidate: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Query MAST via lightkurve for one long-cadence Kepler quarter and return (df, meta)."""
    query = candidate["query"]
    print(f"  Searching MAST for '{query}'...")
    search = lk.search_lightcurve(query, mission="Kepler", author="Kepler", cadence="long")
    if len(search) == 0:
        search = lk.search_lightcurve(query, mission="Kepler")
    if len(search) == 0:
        raise RuntimeError(f"No Kepler light curves found for {query}")

    # Pick a full-length quarter (skip Q0/Q1 commissioning when later quarters exist)
    pref_idx = int(candidate.get("preferred_quarter_idx", 2))
    indices_to_try = [min(pref_idx, len(search) - 1)] + [
        i for i in range(len(search)) if i != min(pref_idx, len(search) - 1)
    ]

    lc = None
    chosen_quarter = None
    last_err: Exception | None = None
    for idx in indices_to_try[:5]:
        try:
            res = search[idx].download()
            if res is not None and len(res.time) >= 500:
                lc = res
                chosen_quarter = int(res.meta.get("QUARTER", idx)) if res.meta.get("QUARTER") is not None else idx
                break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

    if lc is None:
        raise RuntimeError(f"Failed to download a valid quarter for {query}: {last_err}")

    time_arr = np.asarray(lc.time.value, dtype=np.float64)
    flux_arr = np.asarray(lc.flux.value, dtype=np.float64)

    df = pd.DataFrame({"time": time_arr, "flux": flux_arr})

    fits_radius = lc.meta.get("RADIUS")
    stellar_radius = float(candidate["stellar_radius_solar"])
    if fits_radius is not None and np.isfinite(fits_radius) and float(fits_radius) > 0.1:
        # Prefer curated radius for well-characterized hosts; keep FITS radius if curated is placeholder
        if "KIC" in query and candidate["label"] == 0:
            stellar_radius = float(fits_radius)

    kepid = lc.meta.get("KEPLERID")
    meta = {
        "name": candidate["name"],
        "query": query,
        "kepid": int(kepid) if kepid is not None else None,
        "quarter": chosen_quarter,
        "stellar_radius_solar": round(stellar_radius, 4),
        "label": int(candidate["label"]),
        "ground_truth": candidate["ground_truth"],
        "description": candidate["description"],
        "n_points": int(len(df)),
        "time_span_days": round(float(np.nanmax(time_arr) - np.nanmin(time_arr)), 2),
    }
    return df, meta


def prepare_all_stars(force: bool = False) -> list[dict[str, Any]]:
    """Download and cache all 6 Kepler stars + metadata JSON."""
    STARS_DIR.mkdir(parents=True, exist_ok=True)

    if not force and METADATA_PATH.exists():
        try:
            existing = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            if (
                isinstance(existing, list)
                and len(existing) == 6
                and all((STARS_DIR / item["csv_file"]).exists() for item in existing)
            ):
                print("All 6 star CSVs and stars_metadata.json already cached. Use --force to re-download.")
                return existing
        except Exception:  # noqa: BLE001
            pass

    metadata_list: list[dict[str, Any]] = []
    for slot_idx, candidates in enumerate(TARGET_SLOTS, start=1):
        print(f"[Slot {slot_idx}/6] Acquiring target...")
        succeeded = False
        for cand in candidates:
            try:
                df, meta = _download_single_quarter(cand)
                csv_name = f"{_slugify(cand['name'])}.csv"
                csv_path = STARS_DIR / csv_name
                df.to_csv(csv_path, index=False)
                meta["csv_file"] = csv_name
                metadata_list.append(meta)
                print(
                    f"  Saved {csv_name} ({meta['n_points']} pts, Q{meta['quarter']}, "
                    f"R*={meta['stellar_radius_solar']} R_sun)"
                )
                succeeded = True
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  Warning: {cand['name']} failed ({exc}). Trying fallback...")

        if not succeeded:
            raise RuntimeError(f"All candidates failed for slot {slot_idx}.")

    METADATA_PATH.write_text(json.dumps(metadata_list, indent=2), encoding="utf-8")
    print(f"\nSaved metadata for {len(metadata_list)} stars to {METADATA_PATH}")
    return metadata_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real NASA Kepler light curves for offline demo.")
    parser.add_argument("--force", action="store_true", help="Re-download all stars even if cached.")
    args = parser.parse_args()
    prepare_all_stars(force=args.force)


if __name__ == "__main__":
    main()
