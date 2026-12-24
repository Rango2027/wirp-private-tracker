import asyncio
import hashlib
import json
import os
import time
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

TEHRAN_TZ = ZoneInfo("Asia/Tehran")

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

LATEST_JSON_PATH = "docs/data/latest.json"
STATE_JSON_PATH = "docs/data/state.json"
TMP_DIR = "artifacts"

MAX_WAIT_SECONDS = int(os.environ.get("MAX_WAIT_SECONDS", "900"))
POLL_INTERVAL_SECONDS = int(os.environ.get("POLL_INTERVAL_SECONDS", "60"))
FORCE_TELEGRAM = os.environ.get("FORCE_TELEGRAM", "false").lower() == "true"

MONTH_CODES = [
    ("JAN", "F"), ("FEB", "G"), ("MAR", "H"), ("APR", "J"),
    ("MAY", "K"), ("JUN", "M"), ("JUL", "N"), ("AUG", "Q"),
    ("SEP", "U"), ("OCT", "V"), ("NOV", "X"), ("DEC", "Z"),
]


def build_rolling_zq_contracts(num_months: int = 12) -> list[tuple[str, str]]:
    now = datetime.now(timezone.utc)
    y, m = now.year, now.month
    contracts = []
    for i in range(num_months):
        idx = (m - 1 + i) % 12
        cy = y + (m - 1 + i) // 12
        yy = str(cy)[-2:]
        mon_name, code = MONTH_CODES[idx]
        contracts.append((f"{mon_name} {yy}", f"ZQ{code}{yy}.CBT"))
    return contracts


def load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def pick_by_calendar_days(df: pd.DataFrame, days_ago: int):
    target = df.index[-1] - pd.Timedelta(days=days_ago)
    candidates = df.index[df.index <= target]
    idx = 0 if len(candidates) == 0 else df.index.get_loc(candidates[-1])
    return df.iloc[idx], df.index[idx].strftime("%Y-%m-%d")


def extract_close_series(raw: pd.DataFrame, ticker: str) -> pd.Series | None:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = raw.columns.get_level_values(0)
            lvl1 = raw.columns.get_level_values(1)
            if ticker in lvl0:
                sub = raw[ticker]
                s = sub["Close"] if "Close" in sub.columns else None
            elif "Close" in lvl0 and ticker in lvl1:
                s = raw["Close"][ticker]
            else:
                return None
        else:
            s = raw["Close"] if "Close" in raw.columns else None
        if s is None:
            return None
        s = pd.to_numeric(s, errors="coerce").dropna()
        return s if not s.empty else None
    except Exception:
        return None


def fetch_zq_dataset() -> dict | None:
    contracts = build_rolling_zq_contracts(12)
    tickers = [t for _, t in contracts]

    raw_daily = yf.download(
        tickers=tickers,
        period="6mo",
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw_daily is None or raw_daily.empty:
        return None

    close_df = pd.DataFrame()
    for label, ticker in contracts:
        s = extract_close_series(raw_daily, ticker)
        if s is not None:
            close_df[label] = s

    if close_df.empty or len(close_df) < 2:
        return None

    close_df = close_df.sort_index().ffill(limit=3)
    implied_df = (100.0 - close_df).round(4)

    d_live = implied_df.index[-1].strftime("%Y-%m-%d")
    r_1d = implied_df.iloc[-2]
    d_1d = implied_df.index[-2].strftime("%Y-%m-%d")
    r_1w, d_1w = pick_by_calendar_days(implied_df, 7)
    r_1m, d_1m = pick_by_calendar_days(implied_df, 30)
    r_3m, d_3m = pick_by_calendar_days(implied_df, 90)

    labels = list(implied_df.columns)

    # دریافت آخرین کندل درون‌روزی 1 دقیقه‌ای برای ردیف LIVE
    raw_1m = yf.download(
        tickers=tickers,
        period="1d",
        interval="1m",
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    live_vals = []
    live_tick_ts = None
    for label, ticker in contracts:
        if label not in labels:
            continue
        val = None
        if raw_1m is not None and not raw_1m.empty:
            s_1m = extract_close_series(raw_1m, ticker)
            if s_1m is not None:
                val = round(100.0 - float(s_1m.iloc[-1]), 4)
                ts_val = s_1m.index[-1]
                if hasattr(ts_val, "tzinfo") and ts_val.tzinfo is not None:
                    ts_tehran = ts_val.tz_convert(TEHRAN_TZ)
                else:
                    ts_tehran = ts_val.replace(tzinfo=timezone.utc).astimezone(TEHRAN_TZ)
                if live_tick_ts is None or ts_tehran > live_tick_ts:
                    live_tick_ts = ts_tehran
        if val is None:
            r_fallback = implied_df.iloc[-1].get(label)
            val = None if pd.isna(r_fallback) else float(r_fallback)
        live_vals.append(val)

    if sum(1 for v in live_vals if v is not None) < max(3, len(labels) // 2):
        return None

    v_1d = [None if pd.isna(r_1d.get(l)) else float(r_1d[l]) for l in labels]
    v_1w = [None if pd.isna(r_1w.get(l)) else float(r_1w[l]) for l in labels]
    v_1m = [None if pd.isna(r_1m.get(l)) else float(r_1m[l]) for l in labels]
    v_3m = [None if pd.isna(r_3m.get(l)) else float(r_3m[l]) for l in labels]

    def diff_list(a_list, b_list):
        return [
            None if (a is None or b is None) else round((a - b) * 100.0, 1)
            for a, b in zip(a_list, b_list)
        ]

    tick_str = live_tick_ts.strftime("%Y-%m-%d %H:%M:%S Tehran") if live_tick_ts else None

    return {
        "labels": labels,
        "tick_tehran": tick_str,
        "dates": {"LIVE": d_live, "1D": d_1d, "1W": d_1w, "1M": d_1m, "3M": d_3m},
        "values": {"LIVE": live_vals, "1D": v_1d, "1W": v_1w, "1M": v_1m, "3M": v_3m},
        "bps": {
            "1D": diff_list(live_vals, v_1d),
            "1W": diff_list(live_vals, v_1w),
            "1M": diff_list(live_vals, v_1m),
            "3M": diff_list(live_vals, v_3m),
        },
    }


def is_telegram_slot(now_tehran: datetime, state: dict) -> tuple[bool, str]:
    h, m = now_tehran.hour, now_tehran.minute
    slot_key = None
    if h == 16 and m <= 25:
        slot_key = f"{now_tehran.strftime('%Y-%m-%d')}_16"
    elif h == 23 and m >= 55:
        next_day = (now_tehran + timedelta(hours=1)).strftime("%Y-%m-%d")
        slot_key = f"{next_day}_24"
    elif h == 0 and m <= 25:
        slot_key = f"{now_tehran.strftime('%Y-%m-%d')}_24"

    if not slot_key or state.get("last_telegram_slot") == slot_key:
        return False, slot_key or ""
    return True, slot_key


def build_telegram_live_1d_html(ds: dict, updated_tehran: str) -> str:
    payload = {
        "updated": updated_tehran,
        "labels": ds["labels"],
        "curves": [
            {"name": f"LIVE ({ds['dates']['LIVE']})", "color": "#FB8B1E", "values": ds["values"]["LIVE"]},
            {"name": f"1D AGO ({ds['dates']['1D']})", "color": "#00BFFF", "values": ds["values"]["1D"]},
        ],
        "bps_1d": ds["bps"]["1D"],
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    tpl = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>WIRP — LIVE vs 1D</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #000; --panel: #0a0a0a; --hdr: #121212; --border: #262626;
      --orange: #FB8B1E; --yellow: #FFD600; --text: #F0F0F0; --muted: #8C8C8C;
      --green: #00E676; --red: #FF3B30;
      --mono: ui-monospace, "SF Mono", "Menlo", "Consolas", monospace;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .topbar { background: var(--orange); color: #000; padding: 8px 12px; font-weight: 800; font-size: 13px; display: flex; justify-content: space-between; }
    .wrap { max-width: 1200px; margin: 0 auto; padding: 8px; display: grid; gap: 8px; }
    .panel { background: var(--panel); border: 1px solid var(--border); }
    .subbar { padding: 7px 10px; background: var(--hdr); border-bottom: 1px solid var(--border); font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
    .subbar strong { color: var(--yellow); }
    .chart-box { position: relative; height: 340px; padding: 8px; }
    .chart-box-sm { position: relative; height: 180px; padding: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
    th, td { padding: 7px 9px; border-bottom: 1px solid #1e1e1e; text-align: right; }
    th { background: #141414; color: var(--orange); }
    th:first-child, td:first-child { text-align: left; color: var(--yellow); }
    .pos { color: var(--green); } .neg { color: var(--red); }
  </style>
</head>
<body>
  <div class="topbar"><span>WIRP &lt;GO&gt; LIVE vs 1D AGO</span><span>IMPLIED RATE</span></div>
  <div class="wrap">
    <div class="panel">
      <div class="subbar">
        <span>FORMULA: <strong>100 - ZQ</strong></span>
        <span>UPDATED: <strong id="upd"></strong></span>
      </div>
      <div class="chart-box"><canvas id="curveChart"></canvas></div>
    </div>
    <div class="panel"><div class="chart-box-sm"><canvas id="bpsChart"></canvas></div></div>
    <div class="panel">
      <table>
        <thead><tr><th>CONTRACT</th><th>LIVE (%)</th><th>1D (%)</th><th>1D bps</th></tr></thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>
  <script>
    const state = __PAYLOAD_JSON__;
    document.getElementById("upd").textContent = state.updated;

    new Chart(document.getElementById("curveChart"), {
      type: "line",
      data: {
        labels: state.labels,
        datasets: state.curves.map((c, i) => ({
          label: c.name, data: c.values, borderColor: c.color, backgroundColor: c.color,
          borderWidth: i === 0 ? 3 : 2, pointRadius: 3.5, tension: 0.12, spanGaps: true
        }))
      },
      options: {
        animation: false, responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#F0F0F0" } } },
        scales: {
          x: { ticks: { color: "#F0F0F0" }, grid: { color: "#1c1c1c" } },
          y: { position: "right", ticks: { color: "#FB8B1E", callback: v => Number(v).toFixed(2) + "%" }, grid: { color: "#1f1f1f" } }
        }
      }
    });

    new Chart(document.getElementById("bpsChart"), {
      type: "bar",
      data: {
        labels: state.labels,
        datasets: [{ label: "LIVE - 1D (bps)", data: state.bps_1d, backgroundColor: "#00BFFFaa", borderColor: "#00BFFF", borderWidth: 1 }]
      },
      options: {
        animation: false, responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#F0F0F0" } } },
        scales: {
          x: { ticks: { color: "#F0F0F0" }, grid: { color: "#151515" } },
          y: { position: "right", ticks: { color: "#8C8C8C", callback: v => (v > 0 ? "+" : "") + v + " bps" }, grid: { color: "#1f1f1f" } }
        }
      }
    });

    const fmt = v => (v === null || v === undefined) ? "-" : Number(v).toFixed(3) + "%";
    const fmtBps = v => (v === null || v === undefined) ? "-" : (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(1);

    document.getElementById("tbody").innerHTML = state.labels.map((lbl, i) => {
      const b = state.bps_1d[i];
      const cls = b === null || b === undefined ? "" : (b >= 0 ? "pos" : "neg");
      return `<tr><td>${lbl}</td><td>${fmt(state.curves[0].values[i])}</td><td>${fmt(state.curves[1].values[i])}</td><td class="${cls}">${fmtBps(b)}</td></tr>`;
    }).join("");
  </script>
</body>
</html>
"""
    return tpl.replace("__PAYLOAD_JSON__", payload_json)


async def render_png(html_path: str, png_path: str) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = await browser.new_page(viewport={"width": 1240, "height": 900}, device_scale_factor=2)
        await page.goto(f"file://{os.path.abspath(html_path)}", wait_until="networkidle")
        await page.wait_for_timeout(1200)
        await page.screenshot(path=png_path, full_page=True)
        await browser.close()


def send_photo_only(png_path: str, caption: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(png_path, "rb") as f:
        resp = requests.post(
            url,
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
            files={"photo": (os.path.basename(png_path), f, "image/png")},
            timeout=60,
        )
    data = resp.json()
    if not resp.ok or not data.get("ok"):
        raise RuntimeError(f"Telegram sendPhoto error: {data}")


def main() -> None:
    state = load_json(STATE_JSON_PATH)
    now_tehran = datetime.now(TEHRAN_TZ)
    should_send_tg, slot_key = is_telegram_slot(now_tehran, state)
    if FORCE_TELEGRAM:
        should_send_tg = True
        slot_key = f"manual_{now_tehran.strftime('%Y-%m-%d_%H-%M')}"

    wait_budget = MAX_WAIT_SECONDS if should_send_tg else 0
    deadline = time.monotonic() + wait_budget
    ds = None
    fingerprint = ""

    while True:
        ds = fetch_zq_dataset()
        if ds is not None:
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "labels": ds["labels"],
                        "live": ds["values"]["LIVE"],
                        "d_live": ds["dates"]["LIVE"],
                        "tick": ds["tick_tehran"],
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            if FORCE_TELEGRAM or fingerprint != state.get("last_fingerprint"):
                break
            print("Data unchanged since last snapshot.")
        else:
            print("Data empty/incomplete.")

        if time.monotonic() >= deadline:
            break
        time.sleep(POLL_INTERVAL_SECONDS)

    if ds is None:
        print("No valid dataset available; exiting without overwrite.")
        return

    now_tehran = datetime.now(TEHRAN_TZ)
    updated_tehran_str = ds["tick_tehran"] or now_tehran.strftime("%Y-%m-%d %H:%M:%S Tehran")

    if fingerprint != state.get("last_fingerprint") or not os.path.exists(LATEST_JSON_PATH):
        d, v = ds["dates"], ds["values"]
        live_payload = {
            "meta": {
                "updated_tehran": updated_tehran_str,
                "dates": d,
            },
            "labels": ds["labels"],
            "curves": [
                {"name": f"LIVE ({d['LIVE']})", "short": "LIVE", "color": "#FB8B1E", "values": v["LIVE"]},
                {"name": f"1D AGO ({d['1D']})", "short": "1D",   "color": "#00BFFF", "values": v["1D"]},
                {"name": f"1W AGO ({d['1W']})", "short": "1W",   "color": "#00E676", "values": v["1W"]},
                {"name": f"1M AGO ({d['1M']})", "short": "1M",   "color": "#C792EA", "values": v["1M"]},
                {"name": f"3M AGO ({d['3M']})", "short": "3M",   "color": "#FF5370", "values": v["3M"]},
            ],
            "bps": ds["bps"],
        }
        save_json(LATEST_JSON_PATH, live_payload)
        state["last_fingerprint"] = fingerprint
        state["last_site_update"] = updated_tehran_str
        print("Updated live site JSON.")

    if should_send_tg:
        os.makedirs(TMP_DIR, exist_ok=True)
        html_path = os.path.join(TMP_DIR, "wirp_live_1d.html")
        png_path = os.path.join(TMP_DIR, "wirp_live_1d.png")

        html_content = build_telegram_live_1d_html(ds, updated_tehran_str)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        asyncio.run(render_png(html_path, png_path))

        caption = (
            "WIRP <GO> — LIVE vs 1D AGO\n"
            f"{updated_tehran_str}"
        )
        send_photo_only(png_path, caption)
        state["last_telegram_slot"] = slot_key
        state["last_telegram_sent"] = updated_tehran_str
        print(f"Sent Telegram photo for slot {slot_key}.")

    save_json(STATE_JSON_PATH, state)


if __name__ == "__main__":
    main()
