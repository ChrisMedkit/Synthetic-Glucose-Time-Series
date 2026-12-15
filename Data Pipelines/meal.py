"""Meal pipeline: baseline.py plus what each person ate.

Same people, split and glucose cleaning as baseline.py, plus a 1h in / 1h out window around
each meal, in mg/dL. The history ends at the last 5-minute reading before the meal (floor, not
round), and a meal is kept only if its window has no gaps. Meal info comes from the recorded CSV
macros by default; Gemini estimates from the meal photos are the add-on.

Use it:
    from meal import load_data

    data = load_data()                       # everything baseline.load_data() gives, plus:
    X, meta = data["val_meals"]              # X: (N, 24) mg/dL around each meal
    meta[["net_carbs", "net_fiber"]]         # meal features at meal start
    data = load_data(macro_source="gemini")  # photo macros (once the cache is full)

Fill the Gemini cache (needs GEMINI_API_KEY or GOOGLE_API_KEY):
    ~/.venvs/aml/bin/python meal.py --extract-gemini --max-new 50

Run the checks:  ~/.venvs/aml/bin/python meal.py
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

import baseline  # shared glucose cleaning

ZIP_PATH = (
    Path.home() / "Datasets" / "cgm" / "cgmacros" / "CGMacros_dateshifted365.zip"
)  # photos
CACHE_PATH = Path(__file__).with_name("geminicache.jsonl")  # stays local
PROMPT_VERSION = "v1"  # cache version
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"  # 2.5 retired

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
    for f in sorted(baseline.DATA.glob("CGMacros-0*/CGMacros-0*.csv")):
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
            "Run `python meal.py --extract-gemini` with GEMINI_API_KEY, "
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


def meal_windows(grid, meals, people):
    """1h before + 1h after each meal, kept only if gap-free. (N, 24) mg/dL and the meal rows."""
    X, rows = [], []
    for _, r in meals[meals["person"].isin(people)].iterrows():
        t = pd.date_range(r["t5"] - pd.Timedelta("55min"), periods=24, freq="5min")  # ends at meal
        g = grid[r["person"]].reindex(t).to_numpy()
        if not np.isnan(g).any():  # skip gaps
            X.append(g)
            rows.append(r)
    return np.array(X).reshape(-1, 24), pd.DataFrame(rows).reset_index(drop=True)


def load_data(seed=0, macro_source="csv_adjusted", allow_partial_gemini=False):
    """baseline.load_data() plus the meal windows of each split: train_meals, val_meals, test_meals."""
    data = baseline.load_data(seed)
    meals, data["audit"] = resolve_meal_macros(
        load_meal_events(), macro_source, allow_partial_gemini=allow_partial_gemini
    )
    for k in ("train", "val", "test"):
        data[f"{k}_meals"] = meal_windows(data["grid"], meals, data["split"][k])
    return data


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

    data = load_data(macro_source=args.source)
    print(f"audit {data['audit']}")
    for k in ("train", "val", "test"):
        X, meta = data[f"{k}_meals"]
        assert len(X) == len(meta) and np.isfinite(X).all()  # gap-free
        assert set(meta["person"]) <= set(data["split"][k])  # no leaks
        print(f"{k}_meals {meta['person'].nunique():3d} people {len(X):5,} meal windows")
    X, meta = data["val_meals"]
    last = [data["grid"][p][t] for p, t in zip(meta["person"], meta["t5"])]
    assert np.allclose(X[:, 11], last)  # history ends at meal
    if args.source == "csv_adjusted":
        n = [len(data[f"{k}_meals"][0]) for k in ("train", "val", "test")]
        assert n == [1272, 129, 239], n  # documented counts
    print("self-checks ok")


if __name__ == "__main__":
    _main()
