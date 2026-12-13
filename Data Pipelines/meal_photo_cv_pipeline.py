"""Meal-photo CV pipeline: the with images 5 fold cv pipeline.

This has the same glucose windows, people and folds as glucose_cv_pipeline.py, plus what each
person ate, so we can check how well the models handle glucose rises around meals. Each meal
lines up with the glucose window whose history ends at the last 5-minute reading before the
meal, and we keep it only if it has a full 12 readings in and 12 readings out. Meal info starts
with the recorded CSV macros (carbs, protein, fat, fiber), and Gemini estimates from the meal
photos are the add-on if time allows. The macros get spread over the next 4 hours as 4
digestion channels, and any meal after the prediction point is hidden so the model never sees
the future.

Use it:
    from meal_photo_cv_pipeline import load_data, for_ar, for_gru, K

    for i in range(K):                       # tuning: one fit per fold, pool the val scores
        data = load_data(fold=i)             # 30-31 train / 7-8 val people
    data = load_data()                       # standard 31/7/7 split: final model, then test once
    Z, M, who = data["train"]                # Z: (N, 24) glucose, M: (N, 24, 4) meal channels
    x_gru, y_gru = for_gru(Z, M)             # GRU: (N, 23, 5) glucose + meals -> next hour
    Zm, Mm, whom, meta = data["val_meals"]   # 1h before + 1h after each meal
    meta[["net_carbs", "net_fiber"]]         # meal features at meal start
    data = load_data(macro_source="gemini")  # photo macros (once the cache is full)

Fill the Gemini cache (needs GEMINI_API_KEY or GOOGLE_API_KEY):
    ~/.venvs/aml/bin/python meal_photo_cv_pipeline.py --extract-gemini --max-new 50

Run the checks:  ~/.venvs/aml/bin/python meal_photo_cv_pipeline.py
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view

# shared glucose cleaning
from glucose_cv_pipeline import (
    DATA,
    HI,
    HIST,
    K,
    LO,
    MAX_JUMP,
    load_people,
    load_person,
    make_split,
    train_stats,
)

ZIP_PATH = (
    Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros_dateshifted365.zip"
)  # photos
CACHE_PATH = Path(__file__).with_name("gemini_meal_cache.jsonl")  # stays local
PROMPT_VERSION = "v1"  # cache version
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"  # 2.5 retired

MEAL_CHANNELS = (
    "carb_fast",
    "carb_slow",
    "fat_prot_slow",
    "fiber_slow",
)  # 4 digestion channels
DEFAULT_HORIZON = 12  # 1h out
DEFAULT_MEAL_HORIZON = 12  # 1h after meal
KERNEL_STEPS = 48  # 4h digestion

# gemini answer format
GEMINI_SCHEMA = {
    "type": "object",
    "properties": {
        "is_food_photo": {"type": "boolean"},
        "meal_name": {"type": "string"},
        "calories": {"type": "number"},
        "carbs_g": {"type": "number"},
        "protein_g": {"type": "number"},
        "fat_g": {"type": "number"},
        "fiber_g": {"type": "number"},
        "eaten_fraction": {"type": "number"},
        "glycemic_tier": {"type": "string", "enum": ["low", "medium", "high"]},
        "is_liquid": {"type": "boolean"},
        "confidence": {"type": "number"},
    },
    "required": [
        "is_food_photo",
        "meal_name",
        "calories",
        "carbs_g",
        "protein_g",
        "fat_g",
        "fiber_g",
        "eaten_fraction",
        "glycemic_tier",
        "is_liquid",
        "confidence",
    ],
}


def digestion_kernels() -> tuple[np.ndarray, np.ndarray]:
    """Fast and slow digestion curves over 4 hours, each adding up to 1."""
    dt = np.arange(0, KERNEL_STEPS * 5, 5, dtype=float) + 5.0
    k_fast = dt * np.exp(-dt / 30.0)  # peaks ~30 min
    k_slow = dt * np.exp(-dt / 75.0)  # peaks ~75 min
    return k_fast / k_fast.sum(), k_slow / k_slow.sum()


K_FAST, K_SLOW = digestion_kernels()


def clean_amount_consumed(val) -> float:
    """Turn CGMacros' messy Amount Consumed column into a 0-1 eaten fraction.

    People logged it all kinds of ways: percents (75, 100), a 1 for one meal, item counts
    (2-8) and multi-item percents (200-900). People 28 and 29 skipped the column completely.
    """
    if pd.isna(val):  # not logged
        return 1.0
    val = float(val)
    if val <= 0:  # nothing eaten
        return 0.0
    if val <= 10:  # flags, counts
        return 1.0
    if val <= 100:  # percent
        return val / 100.0
    return 1.0  # multi-item percents


def _normalize_meal_type(raw) -> str:
    """Clean up meal type names (all snacks become "snack")."""
    s = str(raw).strip().lower()
    if s.startswith("snack"):
        return "snack"
    return s


def load_meal_events(zip_path: Path = ZIP_PATH) -> pd.DataFrame:
    """Gather every meal event with its photos.

    That's each logged meal, its after photo (the first unlogged photo within 90 min), and
    unlogged food photos taken 2+ hours after any logged meal (likely unlogged snacks).
    """
    zip_names: set[str] = set()
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zip_names = {
                n for n in zf.namelist() if "__MACOSX" not in n and not n.endswith("/")
            }  # photos in zip

    rows = []
    for f in sorted(DATA.glob("CGMacros-0*/CGMacros-0*.csv")):
        p = int(f.stem.split("-")[1])
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        d["ts"] = pd.to_datetime(d["Timestamp"])

        named = (
            d[d["Meal Type"].notna()].sort_values("ts").reset_index(drop=True)
        )  # logged meals
        unlabelled = (
            d[d["Meal Type"].isna() & d["Image path"].notna()].sort_values("ts").copy()
        )  # unlogged photos
        used_followups: set[int] = set()

        for idx, r in named.iterrows():
            t_start = r["ts"]
            next_t = (
                named.loc[idx + 1, "ts"] if idx + 1 < len(named) else pd.Timestamp.max
            )
            sp = r.get("Image path")
            sp_zip = f"CGMacros/CGMacros-{p:03d}/{sp}" if isinstance(sp, str) else None
            if sp_zip not in zip_names:
                sp_zip = None

            # leftover photo
            cand = unlabelled[
                (unlabelled["ts"] > t_start)
                & (unlabelled["ts"] < next_t)
                & ((unlabelled["ts"] - t_start) <= pd.Timedelta("90min"))
            ]
            ep_zip = None
            if len(cand):
                used_followups.add(int(cand.index[0]))
                ep = cand.iloc[0]["Image path"]
                cand_zip = (
                    f"CGMacros/CGMacros-{p:03d}/{ep}" if isinstance(ep, str) else None
                )
                if cand_zip in zip_names:
                    ep_zip = cand_zip

            ac_raw = r["Amount Consumed"] if "Amount Consumed" in d.columns else np.nan
            # logged meal
            rows.append(
                {
                    "person": p,
                    "ts": t_start,
                    "t5": t_start.floor("5min"),  # last grid point before
                    "event_kind": "logged_meal",
                    "meal_type": _normalize_meal_type(r["Meal Type"]),
                    "csv_calories": float(r["Calories"])
                    if pd.notna(r.get("Calories"))
                    else np.nan,
                    "csv_carbs": float(r["Carbs"])
                    if pd.notna(r.get("Carbs"))
                    else np.nan,
                    "csv_protein": float(r["Protein"])
                    if pd.notna(r.get("Protein"))
                    else np.nan,
                    "csv_fat": float(r["Fat"]) if pd.notna(r.get("Fat")) else np.nan,
                    "csv_fiber": float(r["Fiber"])
                    if pd.notna(r.get("Fiber"))
                    else np.nan,
                    "amount_consumed_raw": float(ac_raw)
                    if pd.notna(ac_raw)
                    else np.nan,
                    "amount_fraction": clean_amount_consumed(ac_raw),
                    "start_photo": sp_zip,
                    "end_photo": ep_zip,
                }
            )

        # unlogged snacks
        named_ts = named["ts"].to_numpy()
        for row_idx, r in unlabelled.iterrows():
            if row_idx in used_followups:  # already a leftover
                continue
            t_obs = r["ts"]
            prior = named_ts[named_ts <= t_obs.to_datetime64()]
            dt_prev_min = (
                float((t_obs.to_datetime64() - prior[-1]) / np.timedelta64(1, "m"))
                if len(prior)
                else np.inf
            )
            if dt_prev_min > 120.0:  # 2h+ gap
                sp = r["Image path"]
                sp_zip = (
                    f"CGMacros/CGMacros-{p:03d}/{sp}" if isinstance(sp, str) else None
                )
                if sp_zip in zip_names:
                    rows.append(
                        {
                            "person": p,
                            "ts": t_obs,
                            "t5": t_obs.floor("5min"),
                            "event_kind": "orphan_photo",
                            "meal_type": "unlogged_photo",
                            "csv_calories": np.nan,
                            "csv_carbs": np.nan,
                            "csv_protein": np.nan,
                            "csv_fat": np.nan,
                            "csv_fiber": np.nan,
                            "amount_consumed_raw": np.nan,
                            "amount_fraction": 1.0,
                            "start_photo": sp_zip,
                            "end_photo": None,
                        }
                    )

    return pd.DataFrame(rows).sort_values(["person", "ts"]).reset_index(drop=True)


def photo_cache_key(start_bytes: bytes, end_bytes: bytes | None = None) -> str:
    """Make one cache key per photo pair (and prompt version)."""
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode())
    h.update(b"|start|")
    h.update(start_bytes)
    if end_bytes:
        h.update(b"|end|")
        h.update(end_bytes)
    return h.hexdigest()


def extract_meal_with_gemini(
    start_bytes: bytes,
    end_bytes: bytes | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 60,
) -> dict:
    """Send the meal photo(s) to Gemini and get back macros and how much got eaten."""
    key = (
        api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    )  # key from env
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is required to extract macros from meal photos."
        )

    if end_bytes:  # before + after
        prompt = (
            "Image 1 shows a meal BEFORE eating. Image 2 shows the plate AFTER eating. "
            "First check if Image 1 actually depicts food or a drink (set is_food_photo=false for text placeholders or blank images). "
            "Estimate the total served calories, carbs_g, protein_g, fat_g, and fiber_g visible in Image 1, "
            "and estimate eaten_fraction in [0.0, 1.0] by comparing leftovers in Image 2 against Image 1."
        )
    else:  # before only
        prompt = (
            "This photo shows a logged meal or snack before eating. "
            "First check if it actually depicts food or a drink (set is_food_photo=false for text placeholders or blank images). "
            "Estimate calories, carbs_g, protein_g, fat_g, and fiber_g for the food shown, and set eaten_fraction=1.0."
        )

    parts: list[dict] = [{"text": prompt}]
    parts.append(
        {
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(start_bytes).decode(),
            }
        }
    )
    if end_bytes:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(end_bytes).decode(),
                }
            }
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.1,  # near deterministic
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_SCHEMA,  # forced json
        },
    }
    resp = requests.post(
        url, headers={"x-goog-api-key": key}, json=payload, timeout=timeout
    )  # key out of url
    resp.raise_for_status()
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def load_gemini_cache(cache_path: Path = CACHE_PATH) -> dict[str, dict]:
    """Read the saved Gemini answers, keyed by photo."""
    cache: dict[str, dict] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cache[rec["photo_key"]] = rec
    return cache


def build_gemini_cache(
    events: pd.DataFrame | None = None,
    people: np.ndarray | list[int] | None = None,
    cache_path: Path = CACHE_PATH,
    zip_path: Path = ZIP_PATH,
    max_new: int | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    sleep_s: float = 0.15,
) -> int:
    """Run Gemini on meal photos that aren't cached yet and save each answer as it comes."""
    if events is None:
        events = load_meal_events(zip_path)
    if people is not None:
        events = events[events["person"].isin(set(people))]

    cache = load_gemini_cache(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0

    with zipfile.ZipFile(zip_path) as zf, cache_path.open("a") as out:
        for _, r in events.iterrows():
            if not isinstance(r["start_photo"], str) or not r["start_photo"]:
                continue
            start_b = zf.read(r["start_photo"])
            end_b = (
                zf.read(r["end_photo"])
                if isinstance(r["end_photo"], str) and r["end_photo"]
                else None
            )
            pk = photo_cache_key(start_b, end_b)
            if pk in cache:  # already done
                continue
            if max_new is not None and added >= max_new:  # call limit
                break
            parsed = extract_meal_with_gemini(start_b, end_b, model=model)
            rec = {
                "photo_key": pk,
                "person": int(r["person"]),
                "ts": r["ts"].isoformat(),
                "event_kind": r["event_kind"],
                "start_photo": r["start_photo"],
                "end_photo": r["end_photo"],
                "model": model,
                **parsed,
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()  # save right away
            cache[pk] = rec
            added += 1
            if sleep_s > 0:
                time.sleep(sleep_s)  # rate limit
    return added


def resolve_meal_macros(
    events: pd.DataFrame,
    macro_source: str = "hybrid",
    cache_path: Path = CACHE_PATH,
    zip_path: Path = ZIP_PATH,
    allow_partial_gemini: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Give every meal its net macros (what was actually eaten), from Gemini or the CSV.

    macro_source:
      - "gemini": photos only, so the Gemini cache has to be full (no CSV fallback).
      - "csv_adjusted": the logged CSV macros times the cleaned Amount Consumed.
      - "hybrid": Gemini when the photo is cached, the CSV otherwise. Gemini also picks up
        0-calorie logs, unlogged snacks and leftovers, and drops photos that aren't food.
    """
    if macro_source not in {"gemini", "csv_adjusted", "hybrid"}:
        raise ValueError(f"Unknown macro_source={macro_source!r}")

    cache = load_gemini_cache(cache_path) if macro_source != "csv_adjusted" else {}
    zf = zipfile.ZipFile(zip_path) if cache and zip_path.exists() else None

    resolved = []
    # audit counts
    stats = {
        "macro_source": macro_source,
        "gemini_used": 0,
        "csv_used": 0,
        "nonfood_dropped": 0,
        "zero_cal_with_photo": 0,
        "zero_cal_nonzero_amount": 0,
        "uncached_with_photo": 0,
    }

    try:
        for _, r in events.iterrows():
            has_sp = isinstance(r["start_photo"], str) and bool(r["start_photo"])
            has_ep = isinstance(r["end_photo"], str) and bool(r["end_photo"])
            gem = None
            if cache and zf and has_sp:
                start_b = zf.read(r["start_photo"])
                end_b = zf.read(r["end_photo"]) if has_ep else None
                gem = cache.get(photo_cache_key(start_b, end_b))

            if gem is not None:  # gemini macros
                if not gem.get("is_food_photo", True):  # not food
                    stats["nonfood_dropped"] += 1
                    continue
                frac = float(np.clip(gem.get("eaten_fraction", 1.0), 0.0, 1.0))
                # capped, times eaten
                net_c = float(np.clip(gem.get("carbs_g", 0.0), 0.0, 300.0)) * frac
                net_p = float(np.clip(gem.get("protein_g", 0.0), 0.0, 200.0)) * frac
                net_f = float(np.clip(gem.get("fat_g", 0.0), 0.0, 200.0)) * frac
                net_fib = float(np.clip(gem.get("fiber_g", 0.0), 0.0, 60.0)) * frac
                src = "gemini"
                stats["gemini_used"] += 1
            else:  # csv fallback
                if has_sp:
                    stats["uncached_with_photo"] += 1  # still uncached
                if macro_source == "gemini":
                    if not allow_partial_gemini:
                        continue
                    continue
                if r["event_kind"] != "logged_meal":
                    continue  # no csv macros
                if r["csv_calories"] == 0 and has_sp:  # 0-cal logs
                    stats["zero_cal_with_photo"] += 1
                    if r["amount_fraction"] > 0:
                        stats["zero_cal_nonzero_amount"] += 1
                frac = float(r["amount_fraction"])
                net_c = float(np.clip(np.nan_to_num(r["csv_carbs"]), 0.0, 300.0)) * frac
                net_p = (
                    float(np.clip(np.nan_to_num(r["csv_protein"]), 0.0, 200.0)) * frac
                )
                net_f = float(np.clip(np.nan_to_num(r["csv_fat"]), 0.0, 200.0)) * frac
                net_fib = (
                    float(np.clip(np.nan_to_num(r["csv_fiber"]), 0.0, 60.0)) * frac
                )
                src = "csv_adjusted"
                stats["csv_used"] += 1

            resolved.append(
                {
                    **r.to_dict(),
                    "source_used": src,
                    "eaten_fraction": frac,
                    "net_carbs": net_c,
                    "net_protein": net_p,
                    "net_fat": net_f,
                    "net_fiber": net_fib,
                }
            )
    finally:
        if zf is not None:
            zf.close()

    # gemini needs cache
    if (
        macro_source == "gemini"
        and stats["gemini_used"] == 0
        and not allow_partial_gemini
    ):
        raise RuntimeError(
            f"No Gemini meal extractions found at {cache_path}. "
            "Run `python meal_photo_cv_pipeline.py --extract-gemini` with GEMINI_API_KEY, "
            "or use macro_source='csv_adjusted' / 'hybrid'."
        )
    if (
        macro_source == "gemini"
        and stats["uncached_with_photo"] > 0
        and not allow_partial_gemini
    ):
        raise RuntimeError(
            f"{stats['uncached_with_photo']} meal photos are not yet in {cache_path}. "
            "Finish `build_gemini_cache()` or pass allow_partial_gemini=True."
        )

    out = pd.DataFrame(resolved)
    if len(out):
        out = out.sort_values(["person", "ts"]).reset_index(drop=True)
    return out, stats


def convolve_meals_on_grid(
    index: pd.DatetimeIndex, meals_p: pd.DataFrame
) -> np.ndarray:
    """Spread each meal's macros over the next 4 hours on the 5-minute grid."""
    n = len(index)
    if meals_p is None or len(meals_p) == 0:  # no meals
        return np.zeros((n, len(MEAL_CHANNELS)), dtype=float)

    imp = pd.DataFrame(0.0, index=index, columns=["c", "pf", "fib"])  # meal spikes
    # add same-slot meals
    grouped = meals_p.groupby("t5")[
        ["net_carbs", "net_fat", "net_protein", "net_fiber"]
    ].sum()
    common = grouped.index.intersection(index)
    if len(common):
        imp.loc[common, "c"] = grouped.loc[common, "net_carbs"].to_numpy()
        imp.loc[common, "pf"] = (
            grouped.loc[common, "net_fat"] + 0.5 * grouped.loc[common, "net_protein"]
        ).to_numpy()  # fat, half protein
        imp.loc[common, "fib"] = grouped.loc[common, "net_fiber"].to_numpy()

    arr = imp.to_numpy()
    # 4 digestion channels
    return np.column_stack(
        [
            np.convolve(arr[:, 0], K_FAST)[:n],
            np.convolve(arr[:, 0], K_SLOW)[:n],
            np.convolve(arr[:, 1], K_SLOW)[:n],
            np.convolve(arr[:, 2], K_SLOW)[:n],
        ]
    )


def macros_to_meal_grid(
    carbs_g: float,
    protein_g: float,
    fat_g: float,
    fiber_g: float,
    eaten_fraction: float = 1.0,
    total_steps: int = 36,
    meal_step: int = HIST - 1,
    meal_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Meal channels for one made-up meal (photo -> curves demo, "what if I eat this")."""
    frac = float(np.clip(eaten_fraction, 0.0, 1.0))
    arr = np.zeros((total_steps, 3), dtype=float)
    arr[meal_step] = [  # meal at t0
        float(np.clip(carbs_g, 0.0, 300.0)) * frac,
        float(np.clip(fat_g, 0.0, 200.0) + 0.5 * np.clip(protein_g, 0.0, 200.0)) * frac,
        float(np.clip(fiber_g, 0.0, 60.0)) * frac,
    ]
    out = np.column_stack(
        [
            np.convolve(arr[:, 0], K_FAST)[:total_steps],
            np.convolve(arr[:, 0], K_SLOW)[:total_steps],
            np.convolve(arr[:, 1], K_SLOW)[:total_steps],
            np.convolve(arr[:, 2], K_SLOW)[:total_steps],
        ]
    )
    if meal_scale is not None:
        out = out / meal_scale  # same scale
    return out


def _causal_mask_window(
    m_slice: np.ndarray,
    t0_idx: int,
    t_win: pd.DatetimeIndex,
    meals_p: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Take out any meal eaten after the prediction point (t0), so nothing leaks from the future."""
    if meals_p is None or len(meals_p) == 0:
        return m_slice
    t0 = t_win[HIST - 1]  # prediction point
    t_end = t_win[HIST + horizon - 1]
    future = meals_p[(meals_p["t5"] > t0) & (meals_p["t5"] <= t_end)]  # future meals
    if len(future) == 0:
        return m_slice

    out = m_slice.copy()
    sub = convolve_meals_on_grid(t_win[HIST:], future)
    out[HIST:] = np.maximum(0.0, out[HIST:] - sub)  # subtract them
    return out


def timeline_windows(
    grid: dict[int, pd.Series],
    mgrid: dict[int, np.ndarray],
    meals_by_p: dict[int, pd.DataFrame],
    people: np.ndarray,
    horizon: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same glucose windows as glucose_cv_pipeline, plus each window's meal channels."""
    total = HIST + horizon
    Z_all, M_all, who = [], [], []
    for p in people:
        s = grid[p]
        v = s.to_numpy()
        mg = mgrid[p]
        mp = meals_by_p.get(p)
        has_meals = mp is not None and len(mp) > 0
        fut_times = (
            np.sort(mp["t5"].to_numpy())
            if has_meals
            else np.array([], dtype="datetime64[ns]")
        )

        ok = ~np.isnan(v)
        run = np.cumsum(~ok)  # stretch ids
        for r in np.unique(run[ok]):
            mask = ok & (run == r)  # one stretch
            x = v[mask]
            if len(x) < total:
                continue
            m_run = mg[mask]
            idx_run = s.index[mask]

            zw = sliding_window_view(x, total)[::step]  # glucose windows
            mw = sliding_window_view(m_run, (total, len(MEAL_CHANNELS)))[:, 0][
                ::step
            ].copy()  # meal windows

            if has_meals and len(fut_times):
                # hide future meals
                t_arr = idx_run.to_numpy()
                starts = np.arange(0, len(x) - total + 1, step)
                t0_ns = t_arr[starts + HIST - 1]
                tend_ns = t_arr[starts + total - 1]
                has_fut = np.searchsorted(
                    fut_times, tend_ns, side="right"
                ) > np.searchsorted(fut_times, t0_ns, side="right")  # meal ahead?
                for wi in np.flatnonzero(has_fut):
                    start = int(starts[wi])
                    mw[wi] = _causal_mask_window(
                        mw[wi], HIST - 1, idx_run[start : start + total], mp, horizon
                    )

            Z_all.append(zw)
            M_all.append(mw)
            who.append(np.full(len(zw), p))
    return np.concatenate(Z_all), np.concatenate(M_all), np.concatenate(who)


def meal_anchored_windows(
    grid: dict[int, pd.Series],
    meals_df: pd.DataFrame,
    people: np.ndarray,
    horizon: int = DEFAULT_MEAL_HORIZON,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Cut a 1 hour before, 1 hour after window around each meal (only if it's gap-free)."""
    total = HIST + horizon
    p_set = set(int(p) for p in people)
    sub = meals_df[meals_df["person"].isin(p_set)]

    Z_list, M_list, who_list, meta_rows = [], [], [], []
    for p, mp in sub.groupby("person"):
        s = grid[int(p)]
        for _, r in mp.iterrows():
            t0 = r["t5"]  # meal time
            idx_win = pd.date_range(
                t0 - pd.Timedelta(minutes=5 * (HIST - 1)), periods=total, freq="5min"
            )
            g_win = s.reindex(idx_win).to_numpy()
            if np.isnan(g_win).any():  # skip gaps
                continue
            # no future meals
            known = mp[
                (mp["t5"] <= t0)
                & (mp["t5"] >= idx_win[0] - pd.Timedelta(minutes=KERNEL_STEPS * 5))
            ]
            full_idx = pd.date_range(
                idx_win[0] - pd.Timedelta(minutes=KERNEL_STEPS * 5),
                idx_win[-1],
                freq="5min",
            )
            m_win = convolve_meals_on_grid(full_idx, known)[-total:]  # 4h carryover
            Z_list.append(g_win)
            M_list.append(m_win)
            who_list.append(int(p))
            meta_rows.append(
                {
                    "person": int(p),
                    "t0": t0,
                    "meal_type": r["meal_type"],
                    "source_used": r["source_used"],
                    "net_carbs": r["net_carbs"],
                    "net_protein": r["net_protein"],
                    "net_fat": r["net_fat"],
                    "net_fiber": r["net_fiber"],
                    "eaten_fraction": r["eaten_fraction"],
                    "has_start_photo": isinstance(r["start_photo"], str)
                    and bool(r["start_photo"]),
                    "has_end_photo": isinstance(r["end_photo"], str)
                    and bool(r["end_photo"]),
                }
            )

    if not Z_list:
        return (
            np.empty((0, total), dtype=float),
            np.empty((0, total, len(MEAL_CHANNELS)), dtype=float),
            np.empty(0, dtype=int),
            pd.DataFrame(),
        )
    return (
        np.asarray(Z_list),
        np.asarray(M_list),
        np.asarray(who_list),
        pd.DataFrame(meta_rows),
    )


def load_data(
    seed: int = 0,
    horizon: int = DEFAULT_HORIZON,
    meal_horizon: int = DEFAULT_MEAL_HORIZON,
    macro_source: str = "csv_adjusted",  # recorded macros first
    cache_path: Path = CACHE_PATH,
    zip_path: Path = ZIP_PATH,
    allow_partial_gemini: bool = False,
    fold: int | None = None,
    k: int = K,
) -> dict:
    """Build glucose + meal windows for one fold (or the final split), ready for the models.

    fold=None gives the standard 31/7/7 split; fold=i gives cv fold i of the 38 dev people.
    The test people are the same either way.
    """
    grid, group = load_people()  # same glucose cleaning
    split = make_split(grid, group, seed, fold, k)

    events = load_meal_events(zip_path)
    meals_df, audit = resolve_meal_macros(
        events,
        macro_source=macro_source,
        cache_path=cache_path,
        zip_path=zip_path,
        allow_partial_gemini=allow_partial_gemini,
    )
    meals_by_p = (
        {int(p): grp for p, grp in meals_df.groupby("person")} if len(meals_df) else {}
    )
    mgrid = {
        p: convolve_meals_on_grid(s.index, meals_by_p.get(p)) for p, s in grid.items()
    }  # meal channels

    mu, sd = train_stats(grid, split)  # train-only scaling

    # 95th pct scale
    m_tr_cat = np.concatenate([mgrid[p] for p in split["train"]])
    meal_scale = np.array(
        [
            float(np.percentile(m_tr_cat[m_tr_cat[:, j] > 0, j], 95))
            if (m_tr_cat[:, j] > 0).any()
            else 1.0
            for j in range(len(MEAL_CHANNELS))
        ],
        dtype=float,
    )

    def scale_g(x: np.ndarray) -> np.ndarray:
        return (x - mu) / sd  # z-score

    def unscale(z: np.ndarray) -> np.ndarray:
        return np.clip(z * sd + mu, LO, HI)  # back to mg/dL

    def get_timeline(
        people: np.ndarray, step: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Z, M, who = timeline_windows(
            grid, mgrid, meals_by_p, people, horizon=horizon, step=step
        )
        return scale_g(Z), M / meal_scale, who

    def get_meals(
        people: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        Z, M, who, meta = meal_anchored_windows(
            grid, meals_df, people, horizon=meal_horizon
        )
        return scale_g(Z), M / meal_scale, who, meta

    return {
        "train": get_timeline(split["train"], 1),  # every 5 min
        "val": get_timeline(split["val"], 1),  # early stopping
        "val_hourly": get_timeline(split["val"], horizon),  # tuning scores
        "test_hourly": get_timeline(split["test"], horizon),  # final test, once
        "train_meals": get_meals(split["train"]),  # meal windows
        "val_meals": get_meals(split["val"]),
        "test_meals": get_meals(split["test"]),  # untouched so far
        "split": split,
        "group": group,
        "unscale": unscale,
        "meal_scale": meal_scale,
        "meal_channels": MEAL_CHANNELS,
        "glucose_stats": (mu, sd),
        "audit": audit,  # gemini vs csv
        "events": events,
    }


def for_ar(
    Z: np.ndarray, M: np.ndarray, p: int = 11, step: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """ARX input: the last p readings plus the meal channels, and the next reading."""
    t = HIST + step
    lags = Z[:, t - p : t][:, ::-1]
    X = np.column_stack([lags, M[:, t]])
    return X, Z[:, t]


def for_gru(Z: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GRU input: each reading paired with the next step's meal state, and the next-hour targets."""
    z_in = Z[:, :-1, None].astype("float32")
    m_in = M[:, 1:].astype("float32")  # next-step meals
    return np.concatenate([z_in, m_in], axis=-1), Z[:, HIST:].astype("float32")


def _main():
    """Optionally fill the Gemini cache, then run the self-checks."""
    parser = argparse.ArgumentParser(
        description="Meal-aware multimodal CGM data pipeline"
    )
    parser.add_argument(
        "--extract-gemini",
        action="store_true",
        help="Call Gemini Vision on uncached meal photos",
    )
    parser.add_argument(
        "--max-new", type=int, default=None, help="Limit number of new Gemini API calls"
    )
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument(
        "--source",
        type=str,
        default="csv_adjusted",
        choices=["hybrid", "csv_adjusted", "gemini"],
    )
    args = parser.parse_args()

    if args.extract_gemini:  # fill cache
        added = build_gemini_cache(max_new=args.max_new, model=args.model)
        print(f"Added {added} Gemini photo extractions to {CACHE_PATH}")

    import torch
    import glucose_cv_pipeline as base_dp

    t0 = time.perf_counter()
    data = load_data(macro_source=args.source)
    dt = time.perf_counter() - t0
    print(f"Loaded meal pipeline ({args.source}) in {dt:.2f}s | audit={data['audit']}")

    # matches glucose pipeline
    for fold in (None, 0):
        d = data if fold is None else load_data(macro_source=args.source, fold=fold)
        base = base_dp.load_data(fold=fold)
        for k in ("train", "val", "test"):
            assert np.array_equal(d["split"][k], base["split"][k])
        for part in ("train", "val", "val_hourly", "test_hourly"):
            Zb, whob = base[part]
            Zm, Mm, whom = d[part]
            assert np.allclose(Zm, Zb, atol=1e-6) and np.array_equal(whom, whob)
            assert (
                Mm.shape == (len(Zm), Zm.shape[1], len(MEAL_CHANNELS))
                and np.isfinite(Mm).all()
            )
            assert (Mm >= 0).all()  # no negative meals
            if fold is None:
                print(
                    f"{part:12s} {len(set(whom)):3d} people {len(Zm):7,} windows (exact glucose match)"
                )
    print(
        f"Fold 0 matches glucose_cv_pipeline too ({len(d['split']['val'])} val people)."
    )

    # meal windows
    for part in ("train_meals", "val_meals", "test_meals"):
        Zm, Mm, whom, meta = data[part]
        assert (
            Zm.shape[1] == HIST + DEFAULT_MEAL_HORIZON
            and np.isfinite(Zm).all()
            and np.isfinite(Mm).all()
        )
        print(f"{part:12s} {len(set(whom)):3d} people {len(Zm):7,} 1h meal windows")

    # same target
    Ztr, Mtr, _ = data["train"]
    X_ar, nxt = for_ar(Ztr, Mtr, p=11)
    x_gru, y_gru = for_gru(Ztr, Mtr)
    assert np.allclose(nxt, y_gru[:, 0], atol=1e-6)
    assert np.allclose(X_ar[:, 0], x_gru[:, HIST - 1, 0], atol=1e-6)
    assert np.allclose(X_ar[:, 11:], x_gru[:, HIST - 1, 1:], atol=1e-6)

    # no future leaks
    p_test = int(data["split"]["val"][0])
    s_test = load_person(DATA / f"CGMacros-{p_test:03d}" / f"CGMacros-{p_test:03d}.csv")
    ev_p = data["events"]
    meals_p, _ = resolve_meal_macros(
        ev_p[ev_p["person"] == p_test], macro_source=args.source
    )
    mgrid_p = {p_test: convolve_meals_on_grid(s_test.index, meals_p)}
    _, mw_fast, _ = timeline_windows(
        {p_test: s_test}, mgrid_p, {p_test: meals_p}, np.array([p_test]), 12, 12
    )
    checked = False
    ok = ~np.isnan(s_test.to_numpy())
    run = np.cumsum(~ok)
    wi = 0
    mt5 = meals_p["t5"].to_numpy()
    for r in np.unique(run[ok]):
        idx_r = s_test.index[ok & (run == r)]
        if len(idx_r) < 24:
            continue
        for st in range(0, len(idx_r) - 24 + 1, 12):
            win_idx = idx_r[st : st + 24]
            t0_ns, tend_ns = win_idx[11].to_datetime64(), win_idx[23].to_datetime64()
            if np.any((mt5 > t0_ns) & (mt5 <= tend_ns)):
                brute_full = convolve_meals_on_grid(
                    s_test.index, meals_p[meals_p["t5"] <= win_idx[11]]
                )
                brute = brute_full[s_test.index.get_indexer(win_idx)]
                assert np.allclose(mw_fast[wi], brute, atol=1e-10)
                checked = True
                break
            wi += 1
        if checked:
            break
    assert checked, (
        "Expected at least one window containing a future meal to verify causal masking"
    )

    # both models run
    A = np.column_stack([np.ones(len(X_ar)), X_ar])
    coef = np.linalg.lstsq(A, nxt, rcond=None)[0]
    assert (nxt - A @ coef).std() < (nxt - X_ar[:, 0]).std()
    out, _ = torch.nn.GRU(1 + len(MEAL_CHANNELS), 32, batch_first=True)(
        torch.from_numpy(x_gru[:256])
    )
    assert out[:, HIST - 1 :].shape[:2] == y_gru[:256].shape
    print(
        "ARX and Meal-GRU both accept the windows, causal masking verified. All checks passed."
    )


if __name__ == "__main__":
    _main()
