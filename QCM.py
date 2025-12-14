from __future__ import annotations

from statistics import mean, median
from datetime import date, datetime, timedelta
from typing import TypedDict, Optional, Any

import math
import time
import threading
import numpy as np

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from openbb import obb

# ================================================================
# INSTITUTIONAL: Freshness/Confidence + Tradability
# ================================================================

# Half-lives (days) for confidence decay per layer
CONF_HALF_LIFE_SURPRISE_D = 21     # fast
CONF_HALF_LIFE_POLICY_D   = 60     # medium
CONF_HALF_LIFE_STRUCT_D   = 180    # slow

# Confidence floor (we never want confidence=0; it breaks ranking)
CONF_FLOOR = 0.05

# How much conflict reduces confidence
CONFLICT_PENALTY_WEIGHT = 0.60     # matches your old "1 - 0.6*conflict"

# Tradability gates
GATE_NOT_TRADEABLE_DAYS = 90
GATE_WATCH_DAYS         = 60

# Optional: minimum confidence to be "TRADE"
MIN_CONFIDENCE_TRADE = 0.35

# ================================================================
# 0) GLOBAL MODEL SETTINGS (institutional defaults)
# ================================================================

# --- Signal (hysteresis state machine) ---
SIGNAL_Z_WINDOW = 26
SIGNAL_Z_ENTRY = 1.0
SIGNAL_Z_EXIT = 0.25
SIGNAL_HISTORY_POINTS = 120

# --- Min-hold (prevents instant in/out on whipsaws) ---
MIN_HOLD_BARS = 4

# --- Volatility-scaled exits (adaptive hysteresis) ---
EXIT_VOL_WINDOW = 26
EXIT_VOL_BASE_POINTS = 52
EXIT_VOL_MAX_RATIO = 3.0
EXIT_VOL_MIN_EXIT = 0.05

if not (SIGNAL_Z_EXIT < SIGNAL_Z_ENTRY):
    raise ValueError("SIGNAL_Z_EXIT must be < SIGNAL_Z_ENTRY for hysteresis to work.")

# --- Caching ---
CACHE_TTL_SECONDS = 30 * 60  # 30 min

# --- Scoring ---
MOMENTUM_WINDOW = 6
MOMENTUM_MIN_POINTS = 4

SURPRISE_WINDOW = 6
SURPRISE_MIN_POINTS = 5

# --- Calibration (pair-wise vs forward FX returns) ---
CALIB_HORIZON_DAYS = 60
CALIB_MIN_POINTS = 20
CALIB_WARMUP_YEARS = 3

DEFAULT_LAYER_WEIGHTS = {
    "surprise": 0.30,
    "policy": 0.50,
    "structural": 0.20,
}

# --- Lightweight performance eval ---
PERF_HORIZON_DAYS = 20
PERF_MIN_EVENTS = 12  # minimum signal events to report metrics

# ================================================================
# 1) CURRENCY UNIVERSE + ECONDB COUNTRY MAPPING
# ================================================================

CURRENCIES = ["USD", "JPY", "EUR", "CHF", "AUD", "GBP", "NZD", "CAD", "SGD"]

COUNTRY_MAP: dict[str, str] = {
    "USD": "united_states",
    "JPY": "japan",
    "EUR": "euro_area",
    "CHF": "switzerland",
    "AUD": "australia",
    "GBP": "united_kingdom",
    "NZD": "new_zealand",
    "CAD": "canada",
    "SGD": "singapore",
}

# ================================================================
# 2) INDICATOR SET (consistent across currencies)
# ================================================================

VALID_CODES = {
    "gdp_yoy",
    "gdp_qoq",
    "industrial_production_yoy",
    "retail_sales_yoy",
    "cpi_yoy",
    "core_yoy",
    "policy_rate",
    "yield_10y",
    "jobless_rate",
}

PILLARS = {
    "growth": ["gdp_yoy", "gdp_qoq", "industrial_production_yoy", "retail_sales_yoy"],
    "inflation": ["cpi_yoy", "core_yoy"],
    "policy": ["policy_rate", "yield_10y"],
    "labour": ["jobless_rate"],
}


class IndicatorConfig(TypedDict):
    code: str
    higher_is_good: bool


INDICATORS: dict[str, list[IndicatorConfig]] = {
    ccy: [
        {"code": "gdp_yoy", "higher_is_good": True},
        {"code": "gdp_qoq", "higher_is_good": True},
        {"code": "industrial_production_yoy", "higher_is_good": True},
        {"code": "retail_sales_yoy", "higher_is_good": True},
        {"code": "cpi_yoy", "higher_is_good": True},   # scored vs target
        {"code": "core_yoy", "higher_is_good": True},  # scored vs target
        {"code": "policy_rate", "higher_is_good": True},
        {"code": "yield_10y", "higher_is_good": True},
        {"code": "jobless_rate", "higher_is_good": False},
    ]
    for ccy in CURRENCIES
}

# ================================================================
# 3) FASTAPI APP
# ================================================================

app = FastAPI(
    title="Institutional FX Macro (Multi-Currency, All Pairs)",
    description="Quant macro currency strength + pair signals w/ hysteresis, min-hold, vol-scaled exits, and pair-wise calibration.",
    version="2.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://pro.openbb.co", "http://localhost", "http://127.0.0.1"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"status": "ok", "currencies": CURRENCIES, "version": app.version}


@app.get("/widgets.json")
async def widgets():
    """
    IMPORTANT: OpenBB Workspace expects param objects with:
      - paramName (string)
      - type (one of: text, number, boolean, date)
      - defaultValue (optional)
    """
    return {
        # === Cross-sectional model views ===
        "fx_macro_3layer_all": {
            "name": "FX Macro 3-Layer Model (All Currencies)",
            "description": "One row per currency: surprise, policy, structural, composite + pillar scores.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_macro_3layer_all",
            "gridData": {"w": 12, "h": 7},
            "source": "Custom backend",
            "params": [],
        },
        "fx_macro_heatmap_all": {
            "name": "FX Macro Heatmap (Indicators × Currencies)",
            "description": "Rows=indicators; columns=currencies; values=structural combined score.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_macro_heatmap_all",
            "gridData": {"w": 12, "h": 8},
            "source": "Custom backend",
            "params": [],
        },

        # === Trading/signal views ===
        "fx_pairs_latest": {
            "name": "FX Pair Signals (Latest, All Pairs)",
            "description": "Latest z-score, entry intent, position, hold_count, vol-exit + conflict + not-priced-in proxy.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_pairs_latest",
            "gridData": {"w": 12, "h": 9},
            "source": "Custom backend",
            "params": [],
        },
        "fx_top_opportunities": {
            "name": "FX Top Opportunities (Ranked)",
            "description": "Ranks pairs by opportunity_score (conviction adjusted for conflict).",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_top_opportunities",
            "gridData": {"w": 12, "h": 9},
            "source": "Custom backend",
            "params": [
                {"paramName": "top_n", "type": "number", "defaultValue": 25},
            ],
        },

        # === Diagnostics ===
        "fx_pairs_availability": {
            "name": "FX Pair Availability",
            "description": "Shows whether OpenBB provides price history for each ordered pair.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_pairs_availability",
            "gridData": {"w": 12, "h": 7},
            "source": "Custom backend",
            "params": [],
        },
        "fx_health": {
            "name": "FX Health",
            "description": "Lightweight health check: macro last dates + first available FX pair.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_health",
            "gridData": {"w": 12, "h": 6},
            "source": "Custom backend",
            "params": [],
        },

        # === Performance (lightweight) ===
        "fx_pair_performance": {
            "name": "FX Pair Performance (Lightweight)",
            "description": "Simple forward-return stats conditioned on entry_signal.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_pair_performance",
            "gridData": {"w": 12, "h": 7},
            "source": "Custom backend",
            "params": [
                {"paramName": "base", "type": "text", "defaultValue": "USD"},
                {"paramName": "quote", "type": "text", "defaultValue": "JPY"},
                {"paramName": "horizon_days", "type": "number", "defaultValue": PERF_HORIZON_DAYS},
            ],
        },

        # === Plot helper (Workspace) ===
        "fx_pair_plot_series": {
            "name": "FX Pair Plot Series (Price + Position + Z)",
            "description": "Time series for plotting in Workspace: price, position, z-score, conflict score.",
            "category": "FX Macro",
            "type": "table",
            "endpoint": "fx_pair_plot_series",
            "gridData": {"w": 12, "h": 8},
            "source": "Custom backend",
            "params": [
                {"paramName": "base", "type": "text", "defaultValue": "USD"},
                {"paramName": "quote", "type": "text", "defaultValue": "JPY"},
            ],
        },
    }

# ================================================================
# 4) THREAD-SAFE TTL CACHE
# ================================================================

class TTLCache:
    def __init__(self, ttl_seconds: int):
        self.ttl = ttl_seconds
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if not item:
                return None
            ts, val = item
            if now - ts > self.ttl:
                self._store.pop(key, None)
                return None
            return val

    def set(self, key: str, val: Any) -> None:
        with self._lock:
            self._store[key] = (time.time(), val)

_country_profile_cache = TTLCache(CACHE_TTL_SECONDS)
FX_CACHE_TTL_SECONDS = 24 * 60 * 60  # 24 hours
_fx_hist_cache = TTLCache(FX_CACHE_TTL_SECONDS)
_pair_calib_cache = TTLCache(CACHE_TTL_SECONDS)
_pair_signal_cache = TTLCache(CACHE_TTL_SECONDS)

# ================================================================
# 5) HELPERS
# ================================================================

def _exp_confidence(stale_days: int, half_life_days: int) -> float:
    """Exponential decay with a half-life; returns [CONF_FLOOR, 1]."""
    if stale_days <= 0:
        return 1.0
    # exp(-ln(2) * t / half_life)
    conf = math.exp(-math.log(2.0) * (float(stale_days) / float(half_life_days)))
    return float(max(CONF_FLOOR, min(1.0, conf)))


def _status_from_staleness(max_stale: Optional[int], confidence: float) -> str:
    if max_stale is None:
        return "NO_DATA"
    if max_stale > GATE_NOT_TRADEABLE_DAYS:
        return "NOT_TRADEABLE"
    if max_stale >= GATE_WATCH_DAYS:
        return "WATCH"
    if confidence < MIN_CONFIDENCE_TRADE:
        return "WATCH"
    return "TRADE"


def row_to_dict(row) -> dict:
    if isinstance(row, dict):
        return row
    if hasattr(row, "model_dump"):
        return row.model_dump()
    return row.__dict__

def _as_date(d) -> Optional[date]:
    if d is None:
        return None

    if isinstance(d, date) and not isinstance(d, datetime):
        return d

    if isinstance(d, datetime):
        return d.date()

    if isinstance(d, str):
        s = d.strip()
        # handle common Zulu suffix
        if s.endswith("Z"):
            s = s[:-1]

        # try date-only first
        try:
            return date.fromisoformat(s)
        except ValueError:
            pass

        # then try full datetime
        try:
            return datetime.fromisoformat(s).date()
        except ValueError:
            return None

    return None


def safe_mean(values: list[float]) -> Optional[float]:
    return float(mean(values)) if values else None

def percentile_rank(latest: float, history: list[float]) -> float:
    if not history:
        raise ValueError("History cannot be empty")
    sorted_hist = sorted(history)
    count_le = sum(1 for v in sorted_hist if v <= latest)
    return 100.0 * count_le / len(sorted_hist)

def cpi_target_score(latest: float, target: float = 2.0, max_dev: float = 5.0) -> float:
    dev = abs(latest - target)
    dev_capped = min(dev, max_dev)
    return 100.0 * (1.0 - dev_capped / max_dev)

def compute_momentum_score(
    latest_value: float,
    series: list[float],
    higher_is_good: bool,
    window: int = MOMENTUM_WINDOW,
    min_points: int = MOMENTUM_MIN_POINTS,
) -> Optional[float]:
    if len(series) < min_points:
        return None
    tail = series[-window:]
    if not tail:
        return None
    p_recent = percentile_rank(latest_value, tail)
    if not higher_is_good:
        p_recent = 100.0 - p_recent
    return float(p_recent)

def compute_surprise_score_for_series(
    latest_value: float,
    series: list[float],
    higher_is_good: bool,
    window: int = SURPRISE_WINDOW,
    min_points: int = SURPRISE_MIN_POINTS,
) -> Optional[float]:
    if len(series) < min_points + 1:
        return None

    window_series = series[-(window + 1):-1] if len(series) > window else series[:-1]
    if len(window_series) < min_points:
        return None

    mu = mean(window_series)
    var = sum((x - mu) ** 2 for x in window_series) / max(len(window_series) - 1, 1)
    std = math.sqrt(var)
    if std == 0:
        return None

    z = (latest_value - mu) / std
    z_clamped = max(min(z, 3.0), -3.0)

    if not higher_is_good:
        z_clamped = -z_clamped

    score = 50.0 + (z_clamped / 3.0) * 50.0
    return float(max(min(score, 100.0), 0.0))

def zscore_latest(values: list[float], window: int) -> Optional[float]:
    if len(values) < max(10, window):
        return None
    tail = values[-window:]
    mu = float(mean(tail))
    var = sum((x - mu) ** 2 for x in tail) / max(len(tail) - 1, 1)
    std = math.sqrt(var)
    if std == 0:
        return None
    return (values[-1] - mu) / std

def std_latest(values: list[float], window: int) -> Optional[float]:
    if len(values) < max(5, window):
        return None
    tail = values[-window:]
    mu = float(mean(tail))
    var = sum((x - mu) ** 2 for x in tail) / max(len(tail) - 1, 1)
    return float(math.sqrt(var))

def signal_from_z(z: Optional[float], entry: float = SIGNAL_Z_ENTRY) -> int:
    if z is None:
        return 0
    if z >= entry:
        return 1
    if z <= -entry:
        return -1
    return 0

def compute_dynamic_exit_threshold(
    base_exit: float,
    diff_vol: Optional[float],
    vol_baseline: Optional[float],
) -> tuple[float, Optional[float]]:
    if diff_vol is None or vol_baseline is None or vol_baseline <= 0:
        return base_exit, None

    vol_ratio = float(diff_vol / vol_baseline)

    if vol_ratio <= 1.0:
        return base_exit, vol_ratio

    vol_ratio = min(vol_ratio, EXIT_VOL_MAX_RATIO)
    exit_dyn = base_exit / vol_ratio
    exit_dyn = max(EXIT_VOL_MIN_EXIT, min(base_exit, exit_dyn))
    return float(exit_dyn), vol_ratio

def update_position_with_hold(
    prev_pos: int,
    z: Optional[float],
    hold_count: int,
    entry: float,
    exit_: float,
    min_hold: int,
) -> tuple[int, int]:
    if z is None:
        return prev_pos, hold_count

    if prev_pos == 0:
        if z >= entry:
            return 1, 1
        if z <= -entry:
            return -1, 1
        return 0, 0

    if prev_pos == 1:
        hold_count += 1
        if hold_count >= min_hold and z <= exit_:
            return 0, 0
        return 1, hold_count

    if prev_pos == -1:
        hold_count += 1
        if hold_count >= min_hold and z >= -exit_:
            return 0, 0
        return -1, hold_count

    return 0, 0

def _require_currency(ccy: str) -> str:
    c = ccy.upper().strip()
    if c not in CURRENCIES:
        raise HTTPException(status_code=400, detail=f"Unsupported currency: {ccy}. Supported: {CURRENCIES}")
    return c

def all_ordered_pairs() -> list[tuple[str, str]]:
    return [(b, q) for b in CURRENCIES for q in CURRENCIES if b != q]

# ================================================================
# 6) DATA LOADERS (MACRO + FX)
# ================================================================

def load_indicator_history_points(currency: str, code: str, as_of: Optional[date] = None) -> list[tuple[date, float]]:
    if code not in VALID_CODES:
        raise HTTPException(status_code=500, detail=f"Unsupported indicator code: {code}")
    rows = load_country_profile_history(currency)
    if as_of is not None:
        rows = [r for r in rows if r["date"] <= as_of]

    out: list[tuple[date, float]] = []
    for r in rows:
        v = r.get(code)
        if v is None:
            continue
        try:
            out.append((r["date"], float(v)))
        except Exception:
            continue
    return out


def load_country_profile_history(currency: str) -> list[dict]:
    key = f"country_profile:{currency}"
    cached = _country_profile_cache.get(key)
    if cached is not None:
        return cached

    country = COUNTRY_MAP.get(currency)
    if not country:
        raise HTTPException(status_code=500, detail=f"No COUNTRY_MAP entry for {currency}")

    resp = obb.economy.country_profile(provider="econdb", country=country, latest=False)
    if not resp.results:
        raise HTTPException(status_code=503, detail=f"No country_profile data for {country}")

    rows = [row_to_dict(r) for r in resp.results]
    cleaned: list[dict] = []
    for r in rows:
        d = _as_date(r.get("date"))
        if d is None:
            continue
        r["date"] = d
        cleaned.append(r)

    cleaned.sort(key=lambda r: r["date"])
    _country_profile_cache.set(key, cleaned)
    return cleaned

def load_indicator_history(currency: str, code: str, as_of: Optional[date] = None) -> list[float]:
    if code not in VALID_CODES:
        raise HTTPException(status_code=500, detail=f"Unsupported indicator code: {code}")
    rows = load_country_profile_history(currency)
    if as_of is not None:
        rows = [r for r in rows if r["date"] <= as_of]
    return [float(r[code]) for r in rows if r.get(code) is not None]

def _extract_price(r: dict) -> Optional[float]:
    for k in ("close", "adj_close", "price"):
        v = r.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None

def load_fx_history(base: str, quote: str) -> list[dict]:
    symbol = f"{base}{quote}"
    key = f"fx:{symbol}"
    cached = _fx_hist_cache.get(key)
    if cached is not None:
        return cached

    try:
        resp = obb.currency.price.historical(symbol=symbol)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"FX history fetch failed for {symbol}: {e}")

    if not resp.results:
        raise HTTPException(status_code=503, detail=f"No FX price history available for {symbol}")

    rows = [row_to_dict(r) for r in resp.results]
    cleaned: list[dict] = []
    for r in rows:
        d = _as_date(r.get("date"))
        if d is None:
            continue
        p = _extract_price(r)
        if p is None:
            continue
        cleaned.append({"date": d, "price": float(p)})

    cleaned.sort(key=lambda r: r["date"])
    _fx_hist_cache.set(key, cleaned)
    return cleaned

def get_fx_price_on_or_before(rows: list[dict], target: date) -> Optional[float]:
    best: Optional[float] = None
    for r in rows:
        if r["date"] > target:
            break
        best = float(r["price"])
    return best

def get_fx_price_on_or_after(rows: list[dict], target: date) -> Optional[float]:
    for r in rows:
        if r["date"] >= target:
            return float(r["price"])
    return None

# ================================================================
# 7) LAYERS (Structural, Surprise, Policy)
# ================================================================

def compute_currency_details(currency: str, as_of: Optional[date] = None) -> dict:
    configs = INDICATORS.get(currency)
    if not configs:
        raise HTTPException(status_code=500, detail=f"No indicator config for {currency}")

    indicators: dict[str, dict[str, Optional[float]]] = {}
    level_scores: list[float] = []
    combined_scores: list[float] = []
    last_dates: list[date] = []

    for cfg in configs:
        code = cfg["code"]
        higher_is_good = cfg["higher_is_good"]

        pts = load_indicator_history_points(currency, code, as_of=as_of)
        if not pts:
            continue

        last_dt, latest_value = pts[-1]
        series = [v for (_d, v) in pts]
        last_dates.append(last_dt)

        if code in ("cpi_yoy", "core_yoy"):
            level = cpi_target_score(latest_value, target=2.0, max_dev=5.0)
        else:
            p_all = percentile_rank(latest_value, series)
            level = p_all if higher_is_good else (100.0 - p_all)

        momentum = compute_momentum_score(latest_value, series, higher_is_good)
        combined = 0.5 * (level + momentum) if momentum is not None else level

        indicators[code] = {
            "level": float(level),
            "momentum": float(momentum) if momentum is not None else None,
            "combined": float(combined),
        }
        level_scores.append(float(level))
        combined_scores.append(float(combined))

    last_used = max(last_dates) if last_dates else None

    return {
        "currency": currency,
        "total_level": safe_mean(level_scores),
        "total_combined": safe_mean(combined_scores),
        "indicators": indicators,
        "last_date_structural": last_used,
    }


def compute_structural_pillar_scores(details: dict) -> dict:
    inds = details.get("indicators", {})
    out: dict[str, Optional[float]] = {}
    for pillar, codes in PILLARS.items():
        vals: list[float] = []
        for code in codes:
            v = inds.get(code, {}).get("combined")
            if v is not None:
                vals.append(float(v))
        out[pillar] = safe_mean(vals)
    return out

def compute_surprise_details(currency: str, as_of: Optional[date] = None) -> dict:
    configs = INDICATORS.get(currency)
    if not configs:
        raise HTTPException(status_code=500, detail=f"No indicator config for {currency}")

    indicator_surprises: dict[str, Optional[float]] = {}
    comps: list[float] = []
    last_dates: list[date] = []

    for cfg in configs:
        code = cfg["code"]
        higher_is_good = cfg["higher_is_good"]

        pts = load_indicator_history_points(currency, code, as_of=as_of)
        if len(pts) < SURPRISE_MIN_POINTS + 1:
            indicator_surprises[code] = None
            continue

        last_dt, latest_value = pts[-1]
        series = [v for (_d, v) in pts]

        s = compute_surprise_score_for_series(latest_value, series, higher_is_good)
        indicator_surprises[code] = s
        if s is not None:
            comps.append(float(s))
            last_dates.append(last_dt)

    last_used = max(last_dates) if last_dates else None

    return {
        "currency": currency,
        "layer_surprise": safe_mean(comps),
        "indicators": indicator_surprises,
        "last_date_surprise": last_used,
    }

def compute_policy_path_details(currency: str, as_of: Optional[date] = None) -> dict:
    rows = load_country_profile_history(currency)
    if as_of is not None:
        rows = [r for r in rows if r["date"] <= as_of]

    policy_series: list[tuple[date, float]] = []
    yield10_series: list[tuple[date, float]] = []
    real_series: list[tuple[date, float]] = []
    term_series: list[tuple[date, float]] = []

    for r in rows:
        d = r["date"]
        pr = r.get("policy_rate")
        cpi = r.get("cpi_yoy")
        y10 = r.get("yield_10y")

        if pr is not None:
            policy_series.append((d, float(pr)))
        if y10 is not None:
            yield10_series.append((d, float(y10)))
        if pr is not None and cpi is not None:
            real_series.append((d, float(pr) - float(cpi)))
        if y10 is not None and pr is not None:
            term_series.append((d, float(y10) - float(pr)))

    def score_series(series: list[tuple[date, float]]) -> tuple[Optional[float], Optional[date]]:
        if not series:
            return None, None
        last_dt, latest = series[-1]
        hist = [v for (_d, v) in series]
        return float(percentile_rank(latest, hist)), last_dt

    policy_rate_score, dt_pr = score_series(policy_series)
    real_rate_score, dt_real = score_series(real_series)
    long_yield_score, dt_y10 = score_series(yield10_series)
    term_structure_score, dt_term = score_series(term_series)

    comps = [x for x in [policy_rate_score, real_rate_score, long_yield_score, term_structure_score] if x is not None]
    last_dates = [d for d in [dt_pr, dt_real, dt_y10, dt_term] if d is not None]
    last_used = max(last_dates) if last_dates else None

    return {
        "currency": currency,
        "layer_policy": safe_mean([float(x) for x in comps]),
        "policy_rate_score": policy_rate_score,
        "real_rate_score": real_rate_score,
        "long_yield_score": long_yield_score,
        "term_structure_score": term_structure_score,
        "last_date_policy": last_used,
    }


# ================================================================
# 8) PAIR-WISE CALIBRATION – weights per (base, quote)
# ================================================================

def calibrate_layer_weights_for_pair(base: str, quote: str) -> dict[str, float]:
    key = f"weights:{base}{quote}"
    cached = _pair_calib_cache.get(key)
    if cached is not None:
        return cached

    try:
        fx_rows = load_fx_history(base, quote)
    except Exception:
        _pair_calib_cache.set(key, DEFAULT_LAYER_WEIGHTS)
        return DEFAULT_LAYER_WEIGHTS

    base_rows = load_country_profile_history(base)
    macro_dates = sorted({r["date"] for r in base_rows if r.get("date") is not None})
    if not macro_dates:
        _pair_calib_cache.set(key, DEFAULT_LAYER_WEIGHTS)
        return DEFAULT_LAYER_WEIGHTS

    start_ref = macro_dates[0]
    X: list[list[float]] = []
    y: list[float] = []

    for d in macro_dates:
        if d < start_ref + timedelta(days=365 * CALIB_WARMUP_YEARS):
            continue

        d_forward = d + timedelta(days=CALIB_HORIZON_DAYS)

        p0 = get_fx_price_on_or_before(fx_rows, d)
        p1 = get_fx_price_on_or_after(fx_rows, d_forward)
        if p0 is None or p1 is None or p0 <= 0 or p1 <= 0:
            continue

        base_struct = compute_currency_details(base, as_of=d)
        quote_struct = compute_currency_details(quote, as_of=d)
        base_sur = compute_surprise_details(base, as_of=d)
        quote_sur = compute_surprise_details(quote, as_of=d)
        base_pol = compute_policy_path_details(base, as_of=d)
        quote_pol = compute_policy_path_details(quote, as_of=d)

        ls_b = base_sur.get("layer_surprise")
        ls_q = quote_sur.get("layer_surprise")
        lp_b = base_pol.get("layer_policy")
        lp_q = quote_pol.get("layer_policy")
        lstr_b = base_struct.get("total_combined")
        lstr_q = quote_struct.get("total_combined")

        if None in (ls_b, ls_q, lp_b, lp_q, lstr_b, lstr_q):
            continue

        surprise_diff = float(ls_b) - float(ls_q)
        policy_diff = float(lp_b) - float(lp_q)
        struct_diff = float(lstr_b) - float(lstr_q)
        # Fractional return (no x100). You can keep log if you prefer, but fraction is simplest.
        fwd_ret = (p1 / p0) - 1.0


        X.append([surprise_diff, policy_diff, struct_diff])
        y.append(fwd_ret)

    if len(X) < CALIB_MIN_POINTS:
        _pair_calib_cache.set(key, DEFAULT_LAYER_WEIGHTS)
        return DEFAULT_LAYER_WEIGHTS

    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y, dtype=float)

    ones = np.ones((X_arr.shape[0], 1))
    X_reg = np.concatenate([ones, X_arr], axis=1)

    try:
        beta, *_ = np.linalg.lstsq(X_reg, y_arr, rcond=None)
    except np.linalg.LinAlgError:
        _pair_calib_cache.set(key, DEFAULT_LAYER_WEIGHTS)
        return DEFAULT_LAYER_WEIGHTS

    coefs = np.abs(beta[1:])
    total = float(coefs.sum())
    if total <= 0:
        _pair_calib_cache.set(key, DEFAULT_LAYER_WEIGHTS)
        return DEFAULT_LAYER_WEIGHTS

    w_surprise, w_policy, w_struct = (coefs / total).tolist()
    out = {"surprise": float(w_surprise), "policy": float(w_policy), "structural": float(w_struct)}
    _pair_calib_cache.set(key, out)
    return out

def composite_score(ls: float, lp: float, lstr: float, weights: dict[str, float]) -> float:
    wsum = 0.0
    wtot = 0.0
    for name, val in [("surprise", ls), ("policy", lp), ("structural", lstr)]:
        w = float(weights.get(name, 0.0))
        wsum += w * float(val)
        wtot += w
    return wsum / wtot if wtot > 0 else float("nan")

# ================================================================
# 9) CONFLICT SCORE (high ROI)
# ================================================================

def _sgn(x: float, eps: float = 1e-9) -> int:
    if x > eps:
        return 1
    if x < -eps:
        return -1
    return 0

def conflict_score(layer_diffs: dict[str, float]) -> float:
    """
    0 = layers agree strongly
    100 = layers conflict strongly
    We use sign disagreement + dispersion of normalized diffs.
    """
    diffs = [layer_diffs.get("surprise", 0.0), layer_diffs.get("policy", 0.0), layer_diffs.get("structural", 0.0)]
    if all(abs(x) < 1e-9 for x in diffs):
        return 0.0

    signs = [_sgn(x) for x in diffs if abs(x) > 1e-9]
    if not signs:
        return 0.0

    mode = 1 if signs.count(1) >= signs.count(-1) else -1
    disagree = sum(1 for s in signs if s != mode) / len(signs)

    abs_mean = mean([abs(x) for x in diffs]) if diffs else 1.0
    norm = [x / abs_mean for x in diffs]
    disp = float(np.std(np.array(norm)))
    disp_capped = min(1.0, disp / 1.5)

    score = 100.0 * (0.65 * disagree + 0.35 * disp_capped)
    return float(max(0.0, min(100.0, score)))

# ================================================================
# 10) PAIR SIGNAL SERIES (+ caching)
# ================================================================

def compute_pair_signal_series(base: str, quote: str, *, use_fx: bool = True) -> dict:
    cache_key = f"pair_series:{base}{quote}:use_fx={int(use_fx)}"
    cached = _pair_signal_cache.get(cache_key)
    if cached is not None:
        return cached

    weights = calibrate_layer_weights_for_pair(base, quote) if use_fx else DEFAULT_LAYER_WEIGHTS

    base_rows = load_country_profile_history(base)
    quote_rows = load_country_profile_history(quote)

    base_dates = {r["date"] for r in base_rows if r.get("date") is not None}
    quote_dates = {r["date"] for r in quote_rows if r.get("date") is not None}
    timeline = sorted(base_dates.union(quote_dates))

    if not timeline:
        res = {
            "as_of": date.today().isoformat(),
            "pair": f"{base}{quote}",
            "layer_weights": weights,
            "points": 0,
            "series": [],
            "note": "No macro dates available for either currency.",
        }
        _pair_signal_cache.set(cache_key, res)
        return res

    timeline = timeline[-SIGNAL_HISTORY_POINTS:]

    # per-request memoization (ccy, date)
    struct_cache: dict[tuple[str, date], dict] = {}
    sur_cache: dict[tuple[str, date], dict] = {}
    pol_cache: dict[tuple[str, date], dict] = {}

    def _struct(ccy: str, d: date) -> dict:
        k = (ccy, d)
        if k not in struct_cache:
            struct_cache[k] = compute_currency_details(ccy, as_of=d)
        return struct_cache[k]

    def _sur(ccy: str, d: date) -> dict:
        k = (ccy, d)
        if k not in sur_cache:
            sur_cache[k] = compute_surprise_details(ccy, as_of=d)
        return sur_cache[k]

    def _pol(ccy: str, d: date) -> dict:
        k = (ccy, d)
        if k not in pol_cache:
            pol_cache[k] = compute_policy_path_details(ccy, as_of=d)
        return pol_cache[k]

    series_rows: list[dict] = []
    diffs: list[float] = []
    vol_estimates: list[float] = []

    position = 0
    hold_count = 0

    for d in timeline:
        b_struct = _struct(base, d)
        q_struct = _struct(quote, d)
        b_sur = _sur(base, d)
        q_sur = _sur(quote, d)
        b_pol = _pol(base, d)
        q_pol = _pol(quote, d)

        ls_b = b_sur.get("layer_surprise")
        ls_q = q_sur.get("layer_surprise")
        lp_b = b_pol.get("layer_policy")
        lp_q = q_pol.get("layer_policy")
        lstr_b = b_struct.get("total_combined")
        lstr_q = q_struct.get("total_combined")

        if None in (ls_b, ls_q, lp_b, lp_q, lstr_b, lstr_q):
            continue

        # ---------------------------
        # A) PRESSURE (unpenalized)
        # ---------------------------
        base_comp = composite_score(float(ls_b), float(lp_b), float(lstr_b), weights)
        quote_comp = composite_score(float(ls_q), float(lp_q), float(lstr_q), weights)

        diff = float(base_comp) - float(quote_comp)
        diffs.append(diff)

        z = zscore_latest(diffs, window=SIGNAL_Z_WINDOW)
        entry_intent = signal_from_z(z, entry=SIGNAL_Z_ENTRY)

        diff_vol = std_latest(diffs, window=EXIT_VOL_WINDOW)
        if diff_vol is not None:
            vol_estimates.append(float(diff_vol))

        vol_baseline: Optional[float] = None
        if len(vol_estimates) >= max(10, EXIT_VOL_BASE_POINTS):
            tail = vol_estimates[-EXIT_VOL_BASE_POINTS:]
            vol_baseline = float(median(tail)) if tail else None

        z_exit_dyn, vol_ratio = compute_dynamic_exit_threshold(
            base_exit=SIGNAL_Z_EXIT,
            diff_vol=diff_vol,
            vol_baseline=vol_baseline,
        )

        position, hold_count = update_position_with_hold(
            prev_pos=position,
            z=z,
            hold_count=hold_count,
            entry=SIGNAL_Z_ENTRY,
            exit_=z_exit_dyn,
            min_hold=MIN_HOLD_BARS,
        )

        # ---------------------------
        # B) Layer gaps + conflict
        # ---------------------------
        layer_diffs = {
            "surprise": float(ls_b) - float(ls_q),
            "policy": float(lp_b) - float(lp_q),
            "structural": float(lstr_b) - float(lstr_q),
        }
        conflict = float(conflict_score(layer_diffs))

        surprise_gap = layer_diffs["surprise"]
        policy_gap = layer_diffs["policy"]
        structural_gap = layer_diffs["structural"]

        not_priced_in_proxy = (surprise_gap - structural_gap)
        expectations_proxy = (policy_gap - structural_gap)

        # ---------------------------
        # C) Freshness/Confidence (layer-specific)
        # ---------------------------
        b_s_dt = b_sur.get("last_date_surprise")
        q_s_dt = q_sur.get("last_date_surprise")
        b_p_dt = b_pol.get("last_date_policy")
        q_p_dt = q_pol.get("last_date_policy")
        b_st_dt = b_struct.get("last_date_structural")
        q_st_dt = q_struct.get("last_date_structural")

        # stale by layer = worst side (base/quote) because pair quality is limited by the weaker leg
        stale_surprise = None
        stale_policy = None
        stale_struct = None

        if b_s_dt and q_s_dt:
            stale_surprise = max((d - b_s_dt).days, (d - q_s_dt).days)
        if b_p_dt and q_p_dt:
            stale_policy = max((d - b_p_dt).days, (d - q_p_dt).days)
        if b_st_dt and q_st_dt:
            stale_struct = max((d - b_st_dt).days, (d - q_st_dt).days)

        # confidence multipliers
        conf_sur = _exp_confidence(stale_surprise, CONF_HALF_LIFE_SURPRISE_D) if stale_surprise is not None else CONF_FLOOR
        conf_pol = _exp_confidence(stale_policy,   CONF_HALF_LIFE_POLICY_D)   if stale_policy is not None else CONF_FLOOR
        conf_str = _exp_confidence(stale_struct,   CONF_HALF_LIFE_STRUCT_D)   if stale_struct is not None else CONF_FLOOR


        # layer-weighted freshness (institutional: surprise dominates timing)
        freshness_conf = (0.50 * conf_sur) + (0.30 * conf_pol) + (0.20 * conf_str)

        # conflict reduces confidence (not pressure)
        conflict01 = conflict / 100.0
        conflict_pen = 1.0 - CONFLICT_PENALTY_WEIGHT * conflict01
        conflict_pen = float(max(0.0, min(1.0, conflict_pen)))

        confidence = float(max(CONF_FLOOR, min(1.0, freshness_conf * conflict_pen)))

        # ---------------------------
        # D) Deployable opportunity + gate
        # ---------------------------
        pressure = abs(float(z)) if isinstance(z, (int, float)) else 0.0
        deployable = float(pressure * confidence)

        max_stale = None
        stales = [x for x in [stale_surprise, stale_policy, stale_struct] if x is not None]
        if stales:
            max_stale = int(max(stales))

        status = _status_from_staleness(max_stale, confidence)

        series_rows.append(
            {
                "date": d.isoformat(),
                "base": base,
                "quote": quote,

                # pressure / signal mechanics (UNPENALIZED)
                "base_composite": float(base_comp),
                "quote_composite": float(quote_comp),
                "base_minus_quote": float(diff),
                "diff_zscore": float(z) if z is not None else None,
                "entry_signal": int(entry_intent),
                "position": int(position),
                "hold_count": int(hold_count),
                "z_exit_dynamic": float(z_exit_dyn),
                "diff_vol": float(diff_vol) if diff_vol is not None else None,
                "vol_ratio": float(vol_ratio) if vol_ratio is not None else None,

                # gaps / diagnostics
                "surprise_gap": float(surprise_gap),
                "policy_gap": float(policy_gap),
                "structural_gap": float(structural_gap),
                "not_priced_in_proxy": float(not_priced_in_proxy),
                "expectations_proxy": float(expectations_proxy),
                "conflict_score": float(conflict),

                # institutional separation
                "pressure_z": float(pressure),
                "confidence": float(confidence),
                "deployable_opportunity": float(deployable),
                "status": status,

                # freshness transparency (per layer)
                "stale_surprise_days": stale_surprise,
                "stale_policy_days": stale_policy,
                "stale_structural_days": stale_struct,
                "max_stale_days": max_stale,

                # last-used dates (audit trail)
                "base_last_surprise": b_s_dt.isoformat() if b_s_dt else None,
                "quote_last_surprise": q_s_dt.isoformat() if q_s_dt else None,
                "base_last_policy": b_p_dt.isoformat() if b_p_dt else None,
                "quote_last_policy": q_p_dt.isoformat() if q_p_dt else None,
                "base_last_structural": b_st_dt.isoformat() if b_st_dt else None,
                "quote_last_structural": q_st_dt.isoformat() if q_st_dt else None,
            }
        )

    res = {
        "as_of": date.today().isoformat(),
        "pair": f"{base}{quote}",
        "layer_weights": weights,
        "signal_params": {
            "z_window": SIGNAL_Z_WINDOW,
            "z_entry": SIGNAL_Z_ENTRY,
            "z_exit": SIGNAL_Z_EXIT,
            "min_hold_bars": MIN_HOLD_BARS,
            "history_points": SIGNAL_HISTORY_POINTS,
            "exit_vol_params": {
                "vol_window": EXIT_VOL_WINDOW,
                "vol_base_points": EXIT_VOL_BASE_POINTS,
                "vol_max_ratio": EXIT_VOL_MAX_RATIO,
                "vol_min_exit": EXIT_VOL_MIN_EXIT,
            },
            "confidence_params": {
                "half_life_surprise_days": CONF_HALF_LIFE_SURPRISE_D,
                "half_life_policy_days": CONF_HALF_LIFE_POLICY_D,
                "half_life_struct_days": CONF_HALF_LIFE_STRUCT_D,
                "conflict_penalty_weight": CONFLICT_PENALTY_WEIGHT,
                "tradability_watch_days": GATE_WATCH_DAYS,
                "tradability_not_tradeable_days": GATE_NOT_TRADEABLE_DAYS,
                "min_confidence_trade": MIN_CONFIDENCE_TRADE,
            },
        },
        "points": len(series_rows),
        "series": series_rows,
    }

    _pair_signal_cache.set(cache_key, res)
    return res


# ================================================================
# 11) ENDPOINTS
# ================================================================

@app.get("/fx_health")
async def fx_health():
    macro_last = []
    for ccy in CURRENCIES:
        rows = load_country_profile_history(ccy)
        last = rows[-1]["date"].isoformat() if rows else None
        macro_last.append({"currency": ccy, "macro_last_date": last, "rows": len(rows)})

    test_pair = None
    for b, q in all_ordered_pairs():
        try:
            fx = load_fx_history(b, q)
            if fx:
                test_pair = {"pair": f"{b}{q}", "fx_points": len(fx), "fx_last_date": fx[-1]["date"].isoformat()}
                break
        except Exception:
            continue

    # return as a "table" for Workspace
    rows = []
    for r in macro_last:
        rows.append({
            "as_of": date.today().isoformat(),
            "type": "macro",
            "currency": r["currency"],
            "last_date": r["macro_last_date"],
            "rows": r["rows"],
            "fx_test_pair": None,
        })
    rows.append({
        "as_of": date.today().isoformat(),
        "type": "fx_test_pair",
        "currency": None,
        "last_date": test_pair["fx_last_date"] if test_pair else None,
        "rows": test_pair["fx_points"] if test_pair else None,
        "fx_test_pair": test_pair["pair"] if test_pair else None,
    })
    return rows

@app.get("/fx_macro_3layer_all")
async def fx_macro_3layer_all():
    """
    Pure table: one row per currency.
    Uses DEFAULT_LAYER_WEIGHTS for cross-sectional comparability.
    """
    out_rows: list[dict] = []
    weights = DEFAULT_LAYER_WEIGHTS
    asof = date.today().isoformat()

    for ccy in CURRENCIES:
        structural = compute_currency_details(ccy)
        surprise = compute_surprise_details(ccy)
        policy = compute_policy_path_details(ccy)
        pillars = compute_structural_pillar_scores(structural)

        layer_structural = structural.get("total_combined")
        layer_surprise = surprise.get("layer_surprise")
        layer_policy = policy.get("layer_policy")

        weighted_sum = 0.0
        weight_total = 0.0

        if layer_surprise is not None:
            weighted_sum += float(layer_surprise) * weights["surprise"]
            weight_total += weights["surprise"]
        if layer_policy is not None:
            weighted_sum += float(layer_policy) * weights["policy"]
            weight_total += weights["policy"]
        if layer_structural is not None:
            weighted_sum += float(layer_structural) * weights["structural"]
            weight_total += weights["structural"]

        composite = (weighted_sum / weight_total) if weight_total > 0 else None

        out_rows.append(
            {
                "as_of": asof,
                "currency": ccy,
                "layer_surprise": layer_surprise,
                "layer_policy": layer_policy,
                "layer_structural": layer_structural,
                "composite_score": composite,
                "pillar_growth": pillars.get("growth"),
                "pillar_inflation": pillars.get("inflation"),
                "pillar_policy": pillars.get("policy"),
                "pillar_labour": pillars.get("labour"),
                "policy_rate_score": policy.get("policy_rate_score"),
                "real_rate_score": policy.get("real_rate_score"),
                "long_yield_score": policy.get("long_yield_score"),
                "term_structure_score": policy.get("term_structure_score"),
            }
        )

    out_rows.sort(key=lambda r: (r["composite_score"] is None, -(r["composite_score"] or -1e9)))
    return out_rows

@app.get("/fx_macro_heatmap_all")
async def fx_macro_heatmap_all():
    indicator_codes = [
        "gdp_yoy",
        "gdp_qoq",
        "industrial_production_yoy",
        "retail_sales_yoy",
        "cpi_yoy",
        "core_yoy",
        "policy_rate",
        "yield_10y",
        "jobless_rate",
    ]

    details_map = {ccy: compute_currency_details(ccy) for ccy in CURRENCIES}
    rows: list[dict] = []

    for code in indicator_codes:
        row: dict[str, Any] = {"indicator": code}
        any_val = False
        for ccy in CURRENCIES:
            v = details_map[ccy].get("indicators", {}).get(code, {}).get("combined")
            row[ccy] = v
            if v is not None:
                any_val = True
        if any_val:
            rows.append(row)

    return rows

@app.get("/fx_pairs_availability")
async def fx_pairs_availability():
    """
    Availability inferred from cache or known provider coverage.
    Does NOT brute-force fetch FX history.
    """
    out = []
    for base, quote in all_ordered_pairs():
        symbol = f"{base}{quote}"
        cached = _fx_hist_cache.get(f"fx:{symbol}")
        out.append({
            "pair": symbol,
            "base": base,
            "quote": quote,
            "available": cached is not None,
            "fx_points": len(cached) if cached else None,
            "fx_last_date": cached[-1]["date"].isoformat() if cached else None,
            "note": "Availability inferred from cache (no API call)",
        })
    return out


@app.get("/fx_pair_layer_weights")
async def fx_pair_layer_weights(
    base: str = Query(..., description="Base currency (e.g., USD)"),
    quote: str = Query(..., description="Quote currency (e.g., JPY)"),
):
    b = _require_currency(base)
    q = _require_currency(quote)
    if b == q:
        raise HTTPException(status_code=400, detail="base and quote must differ")

    w = calibrate_layer_weights_for_pair(b, q)
    return {
        "pair": f"{b}{q}",
        "weights": w,
        "default_weights": DEFAULT_LAYER_WEIGHTS,
        "horizon_days": CALIB_HORIZON_DAYS,
        "min_points": CALIB_MIN_POINTS,
        "warmup_years": CALIB_WARMUP_YEARS,
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    }

@app.get("/fx_pair_signal_series")
async def fx_pair_signal_series(
    base: str = Query(...),
    quote: str = Query(...),
):
    b = _require_currency(base)
    q = _require_currency(quote)
    if b == q:
        raise HTTPException(status_code=400, detail="base and quote must differ")
    return compute_pair_signal_series(b, q)

@app.get("/fx_pairs_latest")
async def fx_pairs_latest():
    out: list[dict] = []
    for base, quote in all_ordered_pairs():
        try:
            res = compute_pair_signal_series(base, quote, use_fx=False)
            series = res.get("series", [])
            last = series[-1] if isinstance(series, list) and series else None
            if not isinstance(last, dict):
                continue

            # institutional fields
            deployable = last.get("deployable_opportunity")
            pressure = last.get("pressure_z")
            confidence = last.get("confidence")
            status = last.get("status")
            max_stale = last.get("max_stale_days")

            out.append(
                {
                    "pair": f"{base}{quote}",
                    "base": base,
                    "quote": quote,

                    # pressure mechanics
                    "diff_zscore": last.get("diff_zscore"),
                    "entry_signal": last.get("entry_signal"),
                    "position": last.get("position"),
                    "hold_count": last.get("hold_count"),
                    "z_exit_dynamic": last.get("z_exit_dynamic"),
                    "vol_ratio": last.get("vol_ratio"),
                    "base_minus_quote": last.get("base_minus_quote"),

                    # macro gaps
                    "surprise_gap": last.get("surprise_gap"),
                    "policy_gap": last.get("policy_gap"),
                    "structural_gap": last.get("structural_gap"),
                    "not_priced_in_proxy": last.get("not_priced_in_proxy"),
                    "expectations_proxy": last.get("expectations_proxy"),
                    "conflict_score": last.get("conflict_score"),

                    # institutional separation
                    "pressure_z": pressure,
                    "confidence": confidence,
                    "deployable_opportunity": deployable,
                    "status": status,
                    "max_stale_days": max_stale,

                    # quick layer staleness view
                    "stale_surprise_days": last.get("stale_surprise_days"),
                    "stale_policy_days": last.get("stale_policy_days"),
                    "stale_structural_days": last.get("stale_structural_days"),

                    "as_of": last.get("date"),
                }
            )
        except Exception:
            continue

    # Rank like a desk: deployable first, then pressure as tie-breaker
    def _k(r):
        dep = r.get("deployable_opportunity") or 0.0
        prs = r.get("pressure_z") or 0.0
        status = r.get("status")

        gate = 0
        if status == "NO_DATA":
            gate = 3
        elif status == "NOT_TRADEABLE":
            gate = 2
        elif status == "WATCH":
            gate = 1
        else:
            gate = 0  # TRADE

        return (gate, -dep, -prs)

    out.sort(key=_k)
    return out


@app.get("/fx_top_opportunities")
async def fx_top_opportunities(
    top_n: int = Query(25, ge=1, le=200),
):
    rows = await fx_pairs_latest()
    return rows[:top_n]

@app.get("/fx_pair_performance")
async def fx_pair_performance(
    base: str = Query(...),
    quote: str = Query(...),
    horizon_days: int = Query(PERF_HORIZON_DAYS, ge=1, le=365),
):
    b = _require_currency(base)
    q = _require_currency(quote)
    if b == q:
        raise HTTPException(status_code=400, detail="base and quote must differ")

    fx = load_fx_history(b, q)
    if not fx:
        raise HTTPException(status_code=503, detail=f"No FX history for {b}{q}")

    fx_by_date = {r["date"]: float(r["price"]) for r in fx}
    fx_dates = [r["date"] for r in fx]

    series = compute_pair_signal_series(b, q).get("series", [])
    if not series:
        return [{"pair": f"{b}{q}", "events": 0}]

    def _to_date(s: str) -> Optional[date]:
        try:
            return date.fromisoformat(s)
        except Exception:
            return None

    events = []
    for row in series:
        d = _to_date(row.get("date"))
        if not d:
            continue
        sig = row.get("entry_signal")
        z = row.get("diff_zscore")
        if sig in (-1, 1) and isinstance(z, (int, float)):
            events.append((d, int(sig), float(z)))

    def fwd_ret(d0: date, days: int) -> Optional[float]:
        p0 = None
        for d in fx_dates:
            if d >= d0:
                p0 = fx_by_date[d]
                break
        if p0 is None:
            return None

        dT = d0 + timedelta(days=days)
        p1 = None
        for d in fx_dates:
            if d >= dT:
                p1 = fx_by_date[d]
                break
        if p1 is None or p0 <= 0:
            return None
        return (p1 / p0) - 1.0

    rets = []
    for d0, sig, _z in events:
        r = fwd_ret(d0, horizon_days)
        if r is None:
            continue
        rets.append(sig * r)

    n = len(rets)
    if n < PERF_MIN_EVENTS:
        return [{
            "pair": f"{b}{q}",
            "horizon_days": horizon_days,
            "events": n,
            "note": f"Not enough events (min {PERF_MIN_EVENTS}) for stable stats.",
        }]

    avg = float(mean(rets))
    sd = float(np.std(np.array(rets), ddof=1)) if n > 1 else 0.0
    hit = float(sum(1 for r in rets if r > 0) / n) * 100.0
    sharpe_like = (avg / sd) if sd > 1e-9 else None

    return [{
        "pair": f"{b}{q}",
        "horizon_days": horizon_days,
        "events": n,
        "avg_fwd_return": avg,
        "hit_rate_pct": hit,
        "vol": sd,
        "sharpe_like": float(sharpe_like) if sharpe_like is not None else None,
    }]

def _sig_row_on_or_before(sig_rows: list[dict], target: date) -> Optional[dict]:
    # sig_rows are in chronological order
    best = None
    for r in sig_rows:
        rd = _as_date(r.get("date"))
        if rd is None:
            continue
        if rd > target:
            break
        best = r
    return best

@app.get("/fx_pair_plot_series")
async def fx_pair_plot_series(base: str = Query(...), quote: str = Query(...)):
    b = _require_currency(base)
    q = _require_currency(quote)
    if b == q:
        raise HTTPException(status_code=400, detail="base and quote must differ")

    fx = load_fx_history(b, q)
    sig = compute_pair_signal_series(b, q).get("series", [])
    sig = [r for r in sig if isinstance(r, dict)]
    # ensure chronological
    sig.sort(key=lambda r: r.get("date") or "")

    rows = []
    for r in fx[-SIGNAL_HISTORY_POINTS:]:
        fx_dt = r["date"]
        s = _sig_row_on_or_before(sig, fx_dt)

        rows.append({
            "date": fx_dt.isoformat(),
            "pair": f"{b}{q}",
            "price": float(r["price"]),
            "position": s.get("position") if s else None,
            "diff_zscore": s.get("diff_zscore") if s else None,
            "confidence": s.get("confidence") if s else None,
            "deployable_opportunity": s.get("deployable_opportunity") if s else None,
            "status": s.get("status") if s else None,
            "conflict_score": s.get("conflict_score") if s else None,
        })
    return rows
