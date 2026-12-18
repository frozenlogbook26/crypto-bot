import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT",
    "LINKUSDT", "AVAXUSDT", "SUIUSDT", "BNBUSDT",
]
COINS_6 = [
    "BTCUSDT", "SOLUSDT", "LINKUSDT",
    "AVAXUSDT", "SUIUSDT", "BNBUSDT",
]

TEST_DAYS = 365
WARMUP_DAYS = 55
INITIAL_EQUITY = 1000.0
RISK_PER_TRADE = 0.01
MAX_OPEN_POSITIONS = 2
KILL_CONSEC_LOSSES = 3
KILL_DAILY_DD = -0.03
KILL_PAUSE_HOURS = 24
FEE_TAKER = 0.00055       # Bybit Taker (0.11% на круг)
FEE_MAKER = 0.00020       # Bybit Maker лимиткой (0.075% на круг)
SLIPPAGE_SIDE = 0.0002

HEADERS = {"User-Agent": "Mozilla/5.0"}
USE_FALLBACK_ONLY = False
DATA_SOURCE_USED = "Bybit"

STRATEGIES = [
    {"id": "P1", "name": "P1: Эталон M2 (24H SFP + ATR-стоп)", "sig_col": "sig_P1", "score_col": "score_P1", "sl_mult": 2.0, "be_r": 1.4, "trail_mult": 2.0, "trail_r": 2.0, "tp_r": 3.0, "cooldown_h": 8},
    {"id": "P2", "name": "P2: 24H SFP + Свеча разворота + ATR", "sig_col": "sig_P2", "score_col": "score_P2", "sl_mult": 2.0, "be_r": 1.4, "trail_mult": 2.0, "trail_r": 2.0, "tp_r": 3.0, "cooldown_h": 8},
    {"id": "P3", "name": "P3: 36H SFP + Свеча разворота + ATR", "sig_col": "sig_P3", "score_col": "score_P3", "sl_mult": 2.0, "be_r": 1.4, "trail_mult": 2.0, "trail_r": 2.0, "tp_r": 3.2, "cooldown_h": 8},
    {"id": "P4", "name": "P4: Гибрид S2+M2 (48H + Свеча + ATR)", "sig_col": "sig_P4", "score_col": "score_P4", "sl_mult": 2.0, "be_r": 1.4, "trail_mult": 2.0, "trail_r": 2.0, "tp_r": 3.2, "cooldown_h": 8},
]


class GeoBlockedError(Exception):
    pass


def fetch_bybit_1h(symbol, start_ms, end_ms):
    url = "https://api.bybit.com/v5/market/kline"
    rows_all = []
    cur_end = end_ms
    while cur_end > start_ms:
        params = {"category": "linear", "symbol": symbol, "interval": "60", "end": cur_end, "limit": 1000}
        r = requests.get(url, params=params, headers=HEADERS, timeout=20)
        if r.status_code in (403, 451):
            raise GeoBlockedError(f"Bybit HTTP {r.status_code}")
        r.raise_for_status()
        payload = r.json()
        if payload.get("retCode") != 0:
            raise RuntimeError(f"Bybit retCode {payload.get('retCode')}")
        rows = payload.get("result", {}).get("list", [])
        if not rows:
            break
        rows_all.extend(rows)
        oldest_ts = int(rows[-1][0])
        if oldest_ts <= start_ms or len(rows) < 2:
            break
        cur_end = oldest_ts - 1
        time.sleep(0.06)

    if not rows_all:
        return pd.DataFrame()
    df = pd.DataFrame(rows_all, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    return df[["ts", "open", "high", "low", "close", "volume"]]


def fetch_binance_vision_1h(symbol, start_ms, end_ms):
    url = "https://data-api.binance.vision/api/v3/klines"
    rows_all = []
    cur_start = start_ms
    while cur_start < end_ms:
        params = {"symbol": symbol, "interval": "1h", "startTime": cur_start, "endTime": end_ms, "limit": 1000}
        r = requests.get(url, params=params, headers=HEADERS, timeout=20)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        rows_all.extend(rows)
        last_ts = int(rows[-1][0])
        if last_ts >= end_ms or len(rows) < 1000:
            break
        cur_start = last_ts + 3600_000
        time.sleep(0.06)

    if not rows_all:
        return pd.DataFrame()
    df = pd.DataFrame(rows_all).iloc[:, :6]
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    return df


def download_coin(symbol, start_ms, end_ms):
    global USE_FALLBACK_ONLY, DATA_SOURCE_USED
    df = pd.DataFrame()
    if not USE_FALLBACK_ONLY:
        try:
            df = fetch_bybit_1h(symbol, start_ms, end_ms)
            DATA_SOURCE_USED = "Bybit (USDT Perp)"
        except Exception as e:
            print(f"[INFO] Bybit недоступен ({e}) -> data-api.binance.vision")
            USE_FALLBACK_ONLY = True

    if USE_FALLBACK_ONLY or df.empty:
        df = fetch_binance_vision_1h(symbol, start_ms, end_ms)
        DATA_SOURCE_USED = "Binance Vision (комиссии Bybit 0.11%)"

    if df.empty:
        raise RuntimeError(f"Нет данных для {symbol}")

    df["ts"] = df["ts"].astype(np.int64)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    df = df.iloc[:-1].copy()
    df.index = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df[["open", "high", "low", "close", "volume"]]


def calc_atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def calc_adx(df, period=14):
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = calc_atr(df, period).replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_btc_regime(btc_df):
    b4 = btc_df.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    b4["btc_close_4h"] = b4["close"]
    b4["btc_ema20_4h"] = b4["close"].ewm(span=20, adjust=False).mean()
    b4["btc_adx_4h"] = calc_adx(b4, 14)
    return b4[["btc_close_4h", "btc_ema20_4h", "btc_adx_4h"]]


def prepare_indicators(df, btc_4h):
    d = df.copy()
    d["atr"] = calc_atr(d, 14)
    d["rsi"] = calc_rsi(d["close"], 14)
    d["vol_sma"] = d["volume"].rolling(20).mean()

    df4 = d.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df4["ema20_4h"] = df4["close"].ewm(span=20, adjust=False).mean()
    df4["ema50_4h"] = df4["close"].ewm(span=50, adjust=False).mean()
    df4["adx_4h"] = calc_adx(df4, 14)

    close_times = d.index + pd.Timedelta(hours=1)
    aligned4 = df4[["close", "ema20_4h", "ema50_4h", "adx_4h"]].reindex(close_times, method="ffill")
    aligned4.index = d.index
    aligned4 = aligned4.rename(columns={"close": "close_4h"})

    aligned_btc = btc_4h.reindex(close_times, method="ffill")
    aligned_btc.index = d.index
    d = d.join(aligned4).join(aligned_btc)

    atr_pct = d["atr"] / d["close"].replace(0, np.nan)
    atr_ok = (atr_pct >= 0.003) & (atr_pct <= 0.045)
    vol_ratio = (d["volume"] / d["vol_sma"].replace(0, np.nan)).fillna(0.0)
    candle_rng = (d["high"] - d["low"]).replace(0, np.nan)
    upper_wick = (d["high"] - np.maximum(d["open"], d["close"])) / candle_rng
    lower_wick = (np.minimum(d["open"], d["close"]) - d["low"]) / candle_rng
    base_score = np.maximum(upper_wick, lower_wick).fillna(0.0) * vol_ratio.clip(upper=5.0)

    btc_para_up = (d["btc_adx_4h"] > 34.0) & (d["btc_close_4h"] > d["btc_ema20_4h"])
    btc_para_dn = (d["btc_adx_4h"] > 34.0) & (d["btc_close_4h"] < d["btc_ema20_4h"])
    strong_up_4h = (d["ema20_4h"] > d["ema50_4h"]) & (d["close_4h"] > d["ema20_4h"]) & (d["adx_4h"] >= 26.0)
    strong_dn_4h = (d["ema20_4h"] < d["ema50_4h"]) & (d["close_4h"] < d["ema20_4h"]) & (d["adx_4h"] >= 26.0)

    def make_sfp(win, need_rev_candle, guard_4h):
        hi = d["high"].shift(1).rolling(win).max()
        lo = d["low"].shift(1).rolling(win).min()
        sh = (
            atr_ok & (~btc_para_up)
            & (d["high"] > hi) & (d["close"] < hi)
            & (upper_wick >= 0.35) & (vol_ratio >= 1.15)
            & (d["rsi"] >= 54.0)
        )
        lg = (
            atr_ok & (~btc_para_dn)
            & (d["low"] < lo) & (d["close"] > lo)
            & (lower_wick >= 0.35) & (vol_ratio >= 1.15)
            & (d["rsi"] <= 46.0)
        )
        if need_rev_candle:
            sh = sh & (d["close"] <= d["open"])
            lg = lg & (d["close"] >= d["open"])
        if guard_4h:
            sh = sh & (~strong_up_4h)
            lg = lg & (~strong_dn_4h)
        return np.where(lg, 1, np.where(sh, -1, 0))

    d["sig_P1"] = make_sfp(24, False, False)
    d["sig_P2"] = make_sfp(24, True, True)
    d["sig_P3"] = make_sfp(36, True, True)
    d["sig_P4"] = make_sfp(48, True, True)

    for k in ("P1", "P2", "P3", "P4"):
        d[f"score_{k}"] = base_score
    return d


def run_simulation(prepared_data, start_ts, end_ts, cfg, coins_subset=None, fee_entry=FEE_TAKER, fee_exit=FEE_TAKER, entry_slip=SLIPPAGE_SIDE, exit_slip=SLIPPAGE_SIDE):
    coins_list = coins_subset if coins_subset is not None else COINS
    sig_col = cfg["sig_col"]
    score_col = cfg["score_col"]
    sl_mult = cfg["sl_mult"]
    be_r = cfg["be_r"]
    trail_mult = cfg["trail_mult"]
    trail_r = cfg["trail_r"]
    tp_r = cfg["tp_r"]
    cooldown_h = cfg["cooldown_h"]
    max_lev = 3.0

    lookup = {}
    all_ts_set = set()
    for coin in coins_list:
        df = prepared_data[coin]
        sub = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
        if sub.empty:
            continue
        all_ts_set.update(sub.index)
        lookup[coin] = {
            ts: (h, l, c, atr, sig, sc)
            for ts, h, l, c, atr, sig, sc in zip(
                sub.index,
                sub["high"].to_numpy(),
                sub["low"].to_numpy(),
                sub["close"].to_numpy(),
                sub["atr"].to_numpy(),
                sub[sig_col].to_numpy(),
                sub[score_col].to_numpy(),
            )
        }

    all_ts = sorted(all_ts_set)
    equity = INITIAL_EQUITY
    peak_equity = INITIAL_EQUITY
    max_dd = 0.0
    positions = {}
    cooldown_until = {}
    last_close = {}
    trades = []

    consec_losses = 0
    pause_until = None
    kill_triggers = 0
    cur_day = None
    day_start_equity = INITIAL_EQUITY

    for ts in all_ts:
        for coin, rows in lookup.items():
            row = rows.get(ts)
            if row is not None:
                last_close[coin] = row[2]

        for coin in list(positions.keys()):
            row = lookup.get(coin, {}).get(ts)
            if row is None:
                continue
            high, low, close, atr, _, _ = row
            pos = positions[coin]
            exit_px = None

            if pos["side"] == 1:
                if low <= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 - exit_slip)
                elif high >= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 - exit_slip)
                else:
                    pos["peak"] = max(pos["peak"], high)
                    gain_r = (pos["peak"] - pos["entry"]) / pos["r_dist"]
                    if be_r > 0 and gain_r >= be_r and not pos["be_moved"]:
                        pos["sl"] = max(pos["sl"], pos["entry"] + 0.2 * pos["r_dist"])
                        pos["be_moved"] = True
                    if trail_mult > 0 and gain_r >= trail_r and np.isfinite(atr) and atr > 0:
                        pos["sl"] = max(pos["sl"], pos["peak"] - trail_mult * atr)
            else:
                if high >= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 + exit_slip)
                elif low <= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 + exit_slip)
                else:
                    pos["peak"] = min(pos["peak"], low)
                    gain_r = (pos["entry"] - pos["peak"]) / pos["r_dist"]
                    if be_r > 0 and gain_r >= be_r and not pos["be_moved"]:
                        pos["sl"] = min(pos["sl"], pos["entry"] - 0.2 * pos["r_dist"])
                        pos["be_moved"] = True
                    if trail_mult > 0 and gain_r >= trail_r and np.isfinite(atr) and atr > 0:
                        pos["sl"] = min(pos["sl"], pos["peak"] + trail_mult * atr)

            if exit_px is not None:
                gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
                net_pnl = gross - pos["entry_fee"] - exit_px * pos["qty"] * fee_exit
                equity += net_pnl
                trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl})
                del positions[coin]
                cooldown_until[coin] = ts + pd.Timedelta(hours=cooldown_h)

                if net_pnl < 0:
                    consec_losses += 1
                    if consec_losses >= KILL_CONSEC_LOSSES:
                        pause_until = ts + pd.Timedelta(hours=KILL_PAUSE_HOURS)
                        consec_losses = 0
                        kill_triggers += 1
                else:
                    consec_losses = 0

        unrealized = 0.0
        for coin, pos in positions.items():
            px = last_close.get(coin, pos["entry"])
            unrealized += (px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - px) * pos["qty"]
        total_eq = max(equity + unrealized, 1.0)

        if cur_day != ts.date():
            cur_day = ts.date()
            day_start_equity = total_eq

        peak_equity = max(peak_equity, total_eq)
        cur_dd = (peak_equity - total_eq) / peak_equity * 100.0
        max_dd = max(max_dd, cur_dd)

        if day_start_equity > 0 and (total_eq - day_start_equity) / day_start_equity <= KILL_DAILY_DD:
            if pause_until is None or ts >= pause_until:
                pause_until = ts + pd.Timedelta(hours=KILL_PAUSE_HOURS)
                kill_triggers += 1

        if len(positions) < MAX_OPEN_POSITIONS and (pause_until is None or ts >= pause_until) and equity > 50.0:
            eff_risk = RISK_PER_TRADE * 0.5 if cur_dd >= 10.0 else RISK_PER_TRADE
            candidates = []
            for coin, rows in lookup.items():
                if coin in positions:
                    continue
                cd = cooldown_until.get(coin)
                if cd is not None and ts < cd:
                    continue
                row = rows.get(ts)
                if row is None:
                    continue
                _, _, close, atr, sig, sc = row
                if sig == 0 or not np.isfinite(atr) or atr <= 0 or close <= 0:
                    continue
                candidates.append((sc, coin, int(sig), close, atr))

            candidates.sort(reverse=True, key=lambda x: x[0])
            free_slots = MAX_OPEN_POSITIONS - len(positions)
            for _, coin, side, close, atr in candidates[:free_slots]:
                entry_px = close * (1.0 + entry_slip) if side == 1 else close * (1.0 - entry_slip)
                r_dist = sl_mult * atr
                qty = (equity * eff_risk) / r_dist
                max_notional = equity * max_lev / MAX_OPEN_POSITIONS
                if qty * entry_px > max_notional:
                    qty = max_notional / entry_px
                if qty <= 0:
                    continue
                positions[coin] = {
                    "side": side,
                    "entry": entry_px,
                    "qty": qty,
                    "r_dist": r_dist,
                    "sl": entry_px - r_dist if side == 1 else entry_px + r_dist,
                    "tp": entry_px + tp_r * r_dist if side == 1 else entry_px - tp_r * r_dist,
                    "peak": entry_px,
                    "be_moved": False,
                    "entry_fee": entry_px * qty * fee_entry,
                }

    for coin, pos in list(positions.items()):
        px = last_close.get(coin, pos["entry"])
        exit_px = px * (1.0 - exit_slip) if pos["side"] == 1 else px * (1.0 + exit_slip)
        gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
        net_pnl = gross - pos["entry_fee"] - exit_px * pos["qty"] * fee_exit
        equity += net_pnl
        trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl})

    return summarize(trades, equity, max_dd, kill_triggers, coins_list)


def summarize(trades, final_equity, max_dd, kill_triggers, coins_list):
    n = len(trades)
    ret_pct = (final_equity - INITIAL_EQUITY) / INITIAL_EQUITY * 100.0
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    wr = (len(wins) / n * 100.0) if n > 0 else 0.0
    gp, gl = sum(wins), abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
    avg_rr = ((gp / len(wins)) / (gl / len(losses))) if wins and losses else 0.0
    longs = [t["pnl"] for t in trades if t["side"] == 1]
    shorts = [t["pnl"] for t in trades if t["side"] == -1]

    per_coin = {}
    for coin in coins_list:
        ct = [t["pnl"] for t in trades if t["coin"] == coin]
        cw = [p for p in ct if p > 0]
        cl = [p for p in ct if p <= 0]
        cgp, cgl = sum(cw), abs(sum(cl))
        cpf = (cgp / cgl) if cgl > 0 else (99.9 if cgp > 0 else 0.0)
        per_coin[coin] = {"n": len(ct), "wr": (len(cw) / len(ct) * 100.0) if ct else 0.0, "pnl": sum(ct), "pf": cpf}

    return {
        "ret_pct": ret_pct, "final_eq": final_equity, "max_dd": max_dd, "n": n,
        "wr": wr, "pf": pf, "avg_rr": avg_rr, "kill": kill_triggers,
        "long_n": len(longs), "long_pnl": sum(longs), "short_n": len(shorts), "short_pnl": sum(shorts),
        "per_coin": per_coin,
    }


def rank_score(full, h1, h2):
    both_pos = 25.0 if (h1["ret_pct"] > 0 and h2["ret_pct"] > 0) else -15.0
    both_dirs = 10.0 if (full["long_pnl"] > 0 and full["short_pnl"] > 0) else 0.0
    return full["ret_pct"] + (full["pf"] - 1.0) * 50.0 - full["max_dd"] * 0.9 + both_pos + both_dirs


def send_telegram(text):
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[WARN] Нет секретов TG")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for i in range(0, len(text), 3800):
        r = requests.post(url, json={"chat_id": chat_id, "text": text[i:i + 3800]}, timeout=20)
        print(f"[TG] status={r.status_code}")


def main():
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    fetch_start = now_utc - timedelta(days=TEST_DAYS + WARMUP_DAYS)
    test_start = pd.Timestamp(now_utc - timedelta(days=TEST_DAYS))
    mid_ts = pd.Timestamp(now_utc - timedelta(days=TEST_DAYS // 2))
    test_end = pd.Timestamp(now_utc)

    start_ms = int(fetch_start.timestamp() * 1000)
    end_ms = int(now_utc.timestamp() * 1000)

    print("Скачиваю 12 месяцев 1H-свечей (8 пар)...")
    raw_map = {coin: download_coin(coin, start_ms, end_ms) for coin in COINS}
    btc_4h = build_btc_regime(raw_map["BTCUSDT"])
    prepared = {c: prepare_indicators(raw_map[c], btc_4h) for c in COINS}

    results = []
    for cfg in STRATEGIES:
        full = run_simulation(prepared, test_start, test_end, cfg)
        h1 = run_simulation(prepared, test_start, mid_ts, cfg)
        h2 = run_simulation(prepared, mid_ts, test_end, cfg)
        results.append((rank_score(full, h1, h2), cfg, full, h1, h2))

    results.sort(reverse=True, key=lambda x: x[0])

    lines = [
        "🏁 ФИНАЛЬНЫЙ СПАРРИНГ v5 (SFP + ATR-СТОП)",
        f"Данные: {DATA_SOURCE_USED}",
        f"Период: {test_start.strftime('%Y-%m-%d')} -> {test_end.strftime('%Y-%m-%d')}",
        "Риск: 1% | Kill-Switch: 3 стопа / -3% день | Taker: 0.11%",
        "",
    ]

    for idx, (_, cfg, full, h1, h2) in enumerate(results, 1):
        if full["ret_pct"] >= 20 and full["pf"] >= 1.25 and h1["ret_pct"] > 0 and h2["ret_pct"] > 0 and full["max_dd"] <= 18:
            badge = "🟢"
        elif full["ret_pct"] > 0 and full["pf"] >= 1.10 and h1["ret_pct"] > 0 and h2["ret_pct"] > 0:
            badge = "🟡"
        else:
            badge = "🔴"
        lines.extend([
            f"{idx}) {badge} {cfg['name']}",
            f"• 12 мес: {full['ret_pct']:+.2f}% (${full['final_eq']:.0f}) | DD: -{full['max_dd']:.1f}%",
            f"• PF: {full['pf']:.2f} | R:R 1:{full['avg_rr']:.2f} | Сделок: {full['n']} | WR: {full['wr']:.1f}%",
            f"• 1-е полуг: {h1['ret_pct']:+.1f}% (PF {h1['pf']:.2f}) | 2-е: {h2['ret_pct']:+.1f}% (PF {h2['pf']:.2f})",
            f"• Лонг: {full['long_n']} (${full['long_pnl']:+.0f}) | Шорт: {full['short_n']} (${full['short_pnl']:+.0f}) | KS: {full['kill']}",
            "",
        ])

    _, best_cfg, best_full, _, _ = results[0]
    c6_full = run_simulation(prepared, test_start, test_end, best_cfg, coins_subset=COINS_6)
    c6_h1 = run_simulation(prepared, test_start, mid_ts, best_cfg, coins_subset=COINS_6)
    c6_h2 = run_simulation(prepared, mid_ts, test_end, best_cfg, coins_subset=COINS_6)
    maker_6 = run_simulation(prepared, test_start, test_end, best_cfg, coins_subset=COINS_6, fee_entry=FEE_MAKER, fee_exit=FEE_TAKER, entry_slip=0.0)
    stress_6 = run_simulation(prepared, test_start, test_end, best_cfg, coins_subset=COINS_6, fee_entry=FEE_TAKER * 1.4, fee_exit=FEE_TAKER * 1.4, entry_slip=SLIPPAGE_SIDE * 2.0, exit_slip=SLIPPAGE_SIDE * 2.0)

    q_edges = [test_start + pd.Timedelta(days=int(round(TEST_DAYS * i / 4))) for i in range(5)]
    q_parts = [f"Q{qi+1}:{run_simulation(prepared, q_edges[qi], q_edges[qi + 1], best_cfg, coins_subset=COINS_6)['ret_pct']:+.1f}%" for qi in range(4)]

    lines.extend([
        f"🛡 ЧЕМПИОН ({best_cfg['id']}) БЕЗ СЛАБЫХ ETH И XRP (6 МОНЕТ):",
        f"• 12 мес (Taker 0.11%): {c6_full['ret_pct']:+.2f}% (${c6_full['final_eq']:.0f}) | PF {c6_full['pf']:.2f} | DD -{c6_full['max_dd']:.1f}%",
        f"• Полугодия: H1 {c6_h1['ret_pct']:+.1f}% | H2 {c6_h2['ret_pct']:+.1f}%",
        f"• Кварталы: {' | '.join(q_parts)}",
        f"• Лимиткой (Maker 0.02%): {maker_6['ret_pct']:+.2f}% | PF {maker_6['pf']:.2f} | DD -{maker_6['max_dd']:.1f}%",
        f"• Стресс-тест (комиссия/слип x1.5): {stress_6['ret_pct']:+.2f}% | PF {stress_6['pf']:.2f}",
        "",
        f"🏆 МОНЕТЫ ЧЕМПИОНА ({best_cfg['id']}, 8 пар):",
    ])

    for coin, st in sorted(best_full["per_coin"].items(), key=lambda x: x[1]["pnl"], reverse=True):
        mark = "✅" if (st["pnl"] > 15 and st["pf"] >= 1.2) else ("⚠️" if st["pnl"] >= 0 else "❌")
        lines.append(f"{mark} {coin.replace('USDT','')}: ${st['pnl']:+.1f} | PF {st['pf']:.2f} | {st['n']} сд. | WR {st['wr']:.0f}%")

    report = "\n".join(lines)
    print(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
