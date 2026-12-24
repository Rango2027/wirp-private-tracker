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

# در صورت نیاز تیکرها را با قراردادهای فعال خودت تنظیم کن
CONTRACTS: List[Tuple[str, str]] = [
    ("ZQ=F", "FRONT"),
    ("ZQH27.CBT", "MAR 27"),
    ("ZQK27.CBT", "MAY 27"),
    ("ZQM27.CBT", "JUN 27"),
    ("ZQN27.CBT", "JUL 27"),
    ("ZQU27.CBT", "SEP 27"),
    ("ZQV27.CBT", "OCT 27"),
    ("ZQZ27.CBT", "DEC 27"),
]


def fetch_close_series(ticker: str) -> List[float]:
    hist = yf.Ticker(ticker).history(period="6mo", interval="1d")
    if hist is None or hist.empty or "Close" not in hist:
        return []
    closes = hist["Close"].dropna().astype(float).tolist()
    return [100.0 - c for c in closes]


def pick_lookback(series: List[float], days_back: int) -> Optional[float]:
    if not series:
        return None
    if len(series) <= days_back:
        return round(series[0], 3)
    return round(series[-(days_back + 1)], 3)


def build_payload() -> Tuple[Dict, str]:
    now_tehran = datetime.now(TEHRAN_TZ)
    updated_str = now_tehran.strftime("%Y-%m-%d %H:%M:%S Tehran")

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

    for ticker, label in CONTRACTS:
        series = fetch_close_series(ticker)
        labels.append(label)

        if not series:
            live_vals.append(None)
            d1_vals.append(None)
            w1_vals.append(None)
            m1_vals.append(None)
            m3_vals.append(None)
            bps_1d.append(None)
            bps_1w.append(None)
            bps_1m.append(None)
            bps_3m.append(None)
            continue

        live = round(series[-1], 3)
        v_1d = pick_lookback(series, 1)
        v_1w = pick_lookback(series, 5)
        v_1m = pick_lookback(series, 21)
        v_3m = pick_lookback(series, 63)

        live_vals.append(live)
        d1_vals.append(v_1d)
        w1_vals.append(v_1w)
        m1_vals.append(v_1m)
        m3_vals.append(v_3m)

        bps_1d.append(round((live - v_1d) * 100, 1) if v_1d is not None else None)
        bps_1w.append(round((live - v_1w) * 100, 1) if v_1w is not None else None)
        bps_1m.append(round((live - v_1m) * 100, 1) if v_1m is not None else None)
        bps_3m.append(round((live - v_3m) * 100, 1) if v_3m is not None else None)

    payload = {
        "meta": {
            "updated_tehran": updated_str,
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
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
