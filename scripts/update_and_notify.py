import hashlib
import io
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pytz
import requests
import yfinance as yf

TEHRAN_TZ = pytz.timezone("Asia/Tehran")
STATE_PATH = "docs/data/state.json"

CONTRACTS: List[Tuple[str, str]] = [
    ("ZQF27.CBT", "JAN 27"),
    ("ZQG27.CBT", "FEB 27"),
    ("ZQH27.CBT", "MAR 27"),
    ("ZQJ27.CBT", "APR 27"),
    ("ZQK27.CBT", "MAY 27"),
    ("ZQM27.CBT", "JUN 27"),
    ("ZQN27.CBT", "JUL 27"),
    ("ZQQ27.CBT", "AUG 27"),
    ("ZQU27.CBT", "SEP 27"),
    ("ZQV27.CBT", "OCT 27"),
    ("ZQX27.CBT", "NOV 27"),
    ("ZQZ27.CBT", "DEC 27"),
]


def fetch_series_with_dates(ticker: str) -> Tuple[List[str], List[float]]:
    try:
        hist = yf.Ticker(ticker).history(period="6mo", interval="1d")
        if hist is None or hist.empty or "Close" not in hist:
            return [], []
        closes = hist["Close"].dropna()
        dates = [idx.strftime("%Y-%m-%d") for idx in closes.index]
        vals = [100.0 - float(v) for v in closes.tolist()]
        return dates, vals
    except Exception:
        return [], []


def pick_lookback(dates: List[str], vals: List[float], days_back: int) -> Tuple[Optional[str], Optional[float]]:
    if not vals:
        return None, None
    if len(vals) <= days_back:
        return dates[0], round(vals[0], 3)
    idx = -(days_back + 1)
    return dates[idx], round(vals[idx], 3)


def fetch_effr() -> Tuple[Optional[float], Optional[str]]:
    try:
        resp = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF",
            timeout=15,
        )
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        for ln in reversed(lines[1:]):
            parts = ln.split(",")
            if len(parts) == 2 and parts[1] not in ("", "."):
                return round(float(parts[1]), 2), parts[0]
    except Exception:
        pass
    return None, None


def build_payload() -> Tuple[Dict, str]:
    now_tehran = datetime.now(TEHRAN_TZ)
    now_utc = datetime.now(timezone.utc)
    updated_tehran = now_tehran.strftime("%Y-%m-%d %H:%M:%S Tehran")
    updated_utc = now_utc.strftime("%Y-%m-%d %H:%M UTC")

    labels: List[str] = []
    live_vals: List[Optional[float]] = []
    d1_vals: List[Optional[float]] = []
    w1_vals: List[Optional[float]] = []
    m1_vals: List[Optional[float]] = []
    m3_vals: List[Optional[float]] = []

    bps_1d: List[Optional[float]] = []
    bps_1w: List[Optional[float]] = []
    bps_1m: List[Optional[float]] = []
    bps_3m: List[Optional[float]] = []

    curve_dates: Dict[str, Optional[str]] = {"LIVE": None, "1D": None, "1W": None, "1M": None, "3M": None}

    for ticker, label in CONTRACTS:
        dates, vals = fetch_series_with_dates(ticker)
        labels.append(label)

        if not vals:
            for arr in (live_vals, d1_vals, w1_vals, m1_vals, m3_vals, bps_1d, bps_1w, bps_1m, bps_3m):
                arr.append(None)
            continue

        live = round(vals[-1], 3)
        if curve_dates["LIVE"] is None:
            curve_dates["LIVE"] = dates[-1]

        d_1d, v_1d = pick_lookback(dates, vals, 1)
        d_1w, v_1w = pick_lookback(dates, vals, 5)
        d_1m, v_1m = pick_lookback(dates, vals, 21)
        d_3m, v_3m = pick_lookback(dates, vals, 63)

        if curve_dates["1D"] is None:
            curve_dates["1D"] = d_1d
        if curve_dates["1W"] is None:
            curve_dates["1W"] = d_1w
        if curve_dates["1M"] is None:
            curve_dates["1M"] = d_1m
        if curve_dates["3M"] is None:
            curve_dates["3M"] = d_3m

        live_vals.append(live)
        d1_vals.append(v_1d)
        w1_vals.append(v_1w)
        m1_vals.append(v_1m)
        m3_vals.append(v_3m)

        bps_1d.append(round((live - v_1d) * 100, 1) if v_1d is not None else None)
        bps_1w.append(round((live - v_1w) * 100, 1) if v_1w is not None else None)
        bps_1m.append(round((live - v_1m) * 100, 1) if v_1m is not None else None)
        bps_3m.append(round((live - v_3m) * 100, 1) if v_3m is not None else None)

    effr_val, effr_date = fetch_effr()

    payload = {
        "meta": {
            "updated_tehran": updated_tehran,
            "updated_utc": updated_utc,
            "effr": effr_val,
            "effr_date": effr_date,
            "curve_dates": curve_dates,
        },
        "labels": labels,
        "curves": [
            {"name": "LIVE", "short": "LIVE", "color": "#FB8B1E", "values": live_vals},
            {"name": "1D AGO", "short": "1D", "color": "#00BFFF", "values": d1_vals},
            {"name": "1W AGO", "short": "1W", "color": "#00E676", "values": w1_vals},
            {"name": "1M AGO", "short": "1M", "color": "#C792EA", "values": m1_vals},
            {"name": "3M AGO", "short": "3M", "color": "#FF5370", "values": m3_vals},
        ],
        "bps": {
            "1D": bps_1d,
            "1W": bps_1w,
            "1M": bps_1m,
            "3M": bps_3m,
        },
    }

    fingerprint_obj = {
        "labels": payload["labels"],
        "curves": payload["curves"],
        "bps": payload["bps"],
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return payload, fingerprint


def load_state() -> Dict:
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state: Dict) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def publish_to_worker(payload: Dict, fingerprint: str, state: Dict) -> None:
    store_url = os.environ.get("WIRP_STORE_URL", "").strip()
    write_token = os.environ.get("WIRP_WRITE_TOKEN", "").strip()
    if not store_url or not write_token:
        print("WIRP_STORE_URL or WIRP_WRITE_TOKEN missing; skipping Worker push.")
        return

    if state.get("last_fingerprint") == fingerprint:
        print("No curve change detected; skipping Worker push.")
        return

    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    resp = requests.post(
        store_url,
        data=serialized,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {write_token}",
        },
        timeout=20,
    )
    resp.raise_for_status()
    state["last_fingerprint"] = fingerprint
    state["last_pushed_tehran"] = payload["meta"]["updated_tehran"]
    print(f"Pushed latest.json to Worker at {payload['meta']['updated_tehran']}")


def render_chart_png(payload: Dict) -> bytes:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    x = np.arange(len(payload["labels"]))

    for idx, curve in enumerate(payload["curves"]):
        vals = [v if v is not None else np.nan for v in curve["values"]]
        ax.plot(
            x,
            vals,
            label=curve["name"],
            color=curve["color"],
            linewidth=2.6 if idx == 0 else 1.6,
            marker="o",
            markersize=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(payload["labels"], rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Implied Rate (%)")
    ax.set_title(f"WIRP Implied Rate Curve — {payload['meta']['updated_tehran']}", fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def maybe_send_telegram(payload: Dict, state: Dict) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    now_tehran = datetime.now(TEHRAN_TZ)
    slot = None
    if now_tehran.hour == 16 and now_tehran.minute <= 10:
        slot = f"{now_tehran.strftime('%Y-%m-%d')}-16"
    elif now_tehran.hour == 0 and now_tehran.minute <= 10:
        slot = f"{now_tehran.strftime('%Y-%m-%d')}-24"

    if not slot or state.get("last_telegram_slot") == slot:
        return

    png_bytes = render_chart_png(payload)
    caption = f"WIRP Curve | {payload['meta']['updated_tehran']}"
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data={"chat_id": chat_id, "caption": caption},
        files={"photo": ("wirp.png", png_bytes, "image/png")},
        timeout=30,
    )
    resp.raise_for_status()
    state["last_telegram_slot"] = slot
    print(f"Sent Telegram chart for slot {slot}")


def main() -> None:
    state = load_state()
    payload, fingerprint = build_payload()
    publish_to_worker(payload, fingerprint, state)
    maybe_send_telegram(payload, state)
    save_state(state)


if __name__ == "__main__":
    main()
