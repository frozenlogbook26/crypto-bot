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

TEST_DAYS = 365
WARMUP_DAYS = 55
INITIAL_EQUITY = 1000.0
RISK_PER_TRADE = 0.01
MAX_OPEN_POSITIONS = 2
KILL_CONSEC_LOSSES = 3
KILL_DAILY_DD = -0.03
KILL_PAUSE_HOURS = 24
FEE_SIDE = 0.00055        # Bybit USDT Perp (0.11% на круг)
SLIPPAGE_SIDE = 0.0002    # 0.04% проскальзывание на круг

HEADERS = {"User-Agent": "Mozilla/5.0"}
USE_FALLBACK_ONLY = False
DATA_SOURCE_USED = "Bybit"

STRATEGIES = [
    {
        "id": "A",
        "name": "A: Пробой 1H (Donchian + BTC)",
        "sig_col": "sig_A",
        "score_col": "score_A",
        "atr_col": "atr",
        "sl_mult": 2.5,
        "trail_mult": 2.8,
        "trail_start_r": 1.5,
        "be_start_r": 2.0,
        "tp_r": 6.0,
        "cooldown_h": 8,
    },
    {
        "id": "B",
        "name": "B: Тренд-пробой 4H (Мало шума)",
        "sig_col": "sig_B",
        "score_col": "score_B",
        "atr_col": "atr_4h",
        "sl_mult": 2.2,
        "trail_mult": 2.6,
        "trail_start_r": 1.5,
        "be_start_r": 2.2,
        "tp_r": 6.5,
        "cooldown_h": 12,
    },
    {
        "id": "C",
        "name": "C: Откат 1H v2 (Фильтр BTC)",
        "sig_col": "sig_C",
        "score_col": "score_C",
        "atr_col": "atr",
        "sl_mult": 2.5,
        "trail_mult": 2.5,
        "trail_start_r": 1.8,
        "be_start_r": 2.0,
        "tp_r": 5.0,
        "cooldown_h": 8,
    },
    {
        "id": "D",
        "name": "D: Отскок 1H (BB + RSI)",
        "sig_col": "sig_D",
        "score_col": "score_D",
        "atr_col": "atr",
        "sl_mult": 2.0,
        "trail_mult": 0.0,
        "trail_start_r": 99.0,
        "be_start_r": 1.5,
        "tp_r": 2.8,
        "cooldown_h": 8,
    },
]


class GeoBlockedError(Exception):
    pass


def fetch_bybit_1h(symbol, start_ms, end_ms):
    url = "https://api.bybit.com/v5/market/kline"
    rows_all = []
    cur_end = end_ms
    while cur_end > start_ms:
        params = {
            "category": "linear",
            "symbol": symbol,
            "interval": "60",
            "end": cur_end,
            "limit": 1000,
        }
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
        params = {
            "symbol": symbol,
            "interval": "1h",
            "startTime": cur_start,
            "endTime": end_ms,
            "limit": 1000,
        }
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
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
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
    b4["btc_ema50_4h"] = b4["close"].ewm(span=50, adjust=False).mean()
    b4["btc_ema100_4h"] = b4["close"].ewm(span=100, adjust=False).mean()
    b4["btc_ema200_4h"] = b4["close"].ewm(span=200, adjust=False).mean()
    return b4[["btc_close_4h", "btc_ema20_4h", "btc_ema50_4h", "btc_ema100_4h", "btc_ema200_4h"]]


def prepare_indicators(df, btc_4h):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["atr"] = calc_atr(d, 14)
    d["adx"] = calc_adx(d, 14)
    d["rsi"] = calc_rsi(d["close"], 14)
    d["vol_sma"] = d["volume"].rolling(20).mean()

    sma20 = d["close"].rolling(20).mean()
    std20 = d["close"].rolling(20).std()
    bb_up = sma20 + 2.0 * std20
    bb_dn = sma20 - 2.0 * std20

    # 4H свечи строго без заглядывания в будущее
    df4 = d.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df4["ema20_4h"] = df4["close"].ewm(span=20, adjust=False).mean()
    df4["ema50_4h"] = df4["close"].ewm(span=50, adjust=False).mean()
    df4["ema200_4h"] = df4["close"].ewm(span=200, adjust=False).mean()
    df4["adx_4h"] = calc_adx(df4, 14)
    df4["atr_4h"] = calc_atr(df4, 14)
    df4["hi20_4h"] = df4["high"].shift(1).rolling(20).max()
    df4["lo20_4h"] = df4["low"].shift(1).rolling(20).min()
    df4["vol_sma_4h"] = df4["volume"].rolling(20).mean()

    close_times = d.index + pd.Timedelta(hours=1)
    aligned4 = df4[
        ["close", "volume", "ema20_4h", "ema50_4h", "ema200_4h",
         "adx_4h", "atr_4h", "hi20_4h", "lo20_4h", "vol_sma_4h"]
    ].reindex(close_times, method="ffill")
    aligned4.index = d.index
    aligned4 = aligned4.rename(columns={"close": "close_4h", "volume": "vol_4h"})

    aligned_btc = btc_4h.reindex(close_times, method="ffill")
    aligned_btc.index = d.index

    d = d.join(aligned4).join(aligned_btc)

    atr_pct = d["atr"] / d["close"].replace(0, np.nan)
    atr_ok = (atr_pct >= 0.003) & (atr_pct <= 0.045)
    vol_ratio = (d["volume"] / d["vol_sma"].replace(0, np.nan)).fillna(0.0)
    vol_ratio_4h = (d["vol_4h"] / d["vol_sma_4h"].replace(0, np.nan)).fillna(0.0)
    body_ratio = (d["close"] - d["open"]).abs() / (d["high"] - d["low"]).replace(0, np.nan)

    # --- СТРАТЕГИЯ A: 1H Donchian Пробой (36ч) + тренд 4H + фильтр BTC ---
    hi36 = d["high"].shift(1).rolling(36).max()
    lo36 = d["low"].shift(1).rolling(36).min()
    long_a = (
        atr_ok
        & (d["close"] > hi36)
        & (d["ema20_4h"] > d["ema50_4h"])
        & (d["btc_close_4h"] > d["btc_ema50_4h"])
        & (d["adx"] >= 20.0)
        & (vol_ratio >= 1.15)
    )
    short_a = (
        atr_ok
        & (d["close"] < lo36)
        & (d["ema20_4h"] < d["ema50_4h"])
        & (d["btc_close_4h"] < d["btc_ema50_4h"])
        & (d["adx"] >= 20.0)
        & (vol_ratio >= 1.15)
    )
    d["sig_A"] = np.where(long_a, 1, np.where(short_a, -1, 0))
    d["score_A"] = (d["adx"] * vol_ratio.clip(upper=5.0)).fillna(0.0)

    # --- СТРАТЕГИЯ B: Чистый 4H Пробой (20 свечей 4H = 80ч) ---
    is_4h_close = pd.Series(close_times.hour % 4 == 0, index=d.index)
    long_b = (
        is_4h_close
        & (d["close_4h"] > d["hi20_4h"])
        & (d["ema20_4h"] > d["ema50_4h"])
        & (d["adx_4h"] >= 18.0)
        & (d["btc_close_4h"] >= d["btc_ema100_4h"] * 0.98)
    )
    short_b = (
        is_4h_close
        & (d["close_4h"] < d["lo20_4h"])
        & (d["ema20_4h"] < d["ema50_4h"])
        & (d["adx_4h"] >= 18.0)
        & (d["btc_close_4h"] <= d["btc_ema100_4h"] * 1.02)
    )
    d["sig_B"] = np.where(long_b, 1, np.where(short_b, -1, 0))
    d["score_B"] = (d["adx_4h"] * vol_ratio_4h.clip(upper=5.0)).fillna(0.0)

    # --- СТРАТЕГИЯ C: Откат 1H v2 (починенная v1 + сильная свеча + BTC) ---
    low3 = d["low"].rolling(3).min()
    high3 = d["high"].rolling(3).max()
    long_c = (
        atr_ok
        & (d["ema50_4h"] > d["ema200_4h"])
        & (d["close_4h"] > d["ema50_4h"])
        & (d["btc_ema20_4h"] > d["btc_ema50_4h"])
        & (d["adx_4h"] >= 22.0)
        & (d["ema20"] > d["ema50"])
        & (low3 <= d["ema20"])
        & (d["close"] > d["ema20"])
        & (d["close"] > d["open"])
        & (body_ratio >= 0.45)
        & (d["rsi"] >= 45.0) & (d["rsi"] <= 66.0)
    )
    short_c = (
        atr_ok
        & (d["ema50_4h"] < d["ema200_4h"])
        & (d["close_4h"] < d["ema50_4h"])
        & (d["btc_ema20_4h"] < d["btc_ema50_4h"])
        & (d["adx_4h"] >= 22.0)
        & (d["ema20"] < d["ema50"])
        & (high3 >= d["ema20"])
        & (d["close"] < d["ema20"])
        & (d["close"] < d["open"])
        & (body_ratio >= 0.45)
        & (d["rsi"] >= 34.0) & (d["rsi"] <= 55.0)
    )
    d["sig_C"] = np.where(long_c, 1, np.where(short_c, -1, 0))
    d["score_C"] = (d["adx_4h"] * vol_ratio.clip(upper=4.0)).fillna(0.0)

    # --- СТРАТЕГИЯ D: Отскок 1H (Bollinger 2.0 + RSI крайности по макротренду) ---
    touched_dn = (d["low"] <= bb_dn) | (d["low"].shift(1) <= bb_dn.shift(1))
    touched_up = (d["high"] >= bb_up) | (d["high"].shift(1) >= bb_up.shift(1))
    rsi_os = (d["rsi"] <= 35.0) | (d["rsi"].shift(1) <= 33.0)
    rsi_ob = (d["rsi"] >= 65.0) | (d["rsi"].shift(1) >= 67.0)
    long_d = (
        atr_ok
        & (d["close_4h"] > d["ema200_4h"])
        & (d["btc_close_4h"] > d["btc_ema200_4h"])
        & (d["adx"] < 32.0)
        & touched_dn & rsi_os
        & (d["close"] > d["open"])
        & (d["close"] > bb_dn)
    )
    short_d = (
        atr_ok
        & (d["close_4h"] < d["ema200_4h"])
        & (d["btc_close_4h"] < d["btc_ema200_4h"])
        & (d["adx"] < 32.0)
        & touched_up & rsi_ob
        & (d["close"] < d["open"])
        & (d["close"] < bb_up)
    )
    d["sig_D"] = np.where(long_d, 1, np.where(short_d, -1, 0))
    d["score_D"] = (50.0 - d["rsi"]).abs().fillna(0.0)

    return d


def run_simulation(prepared_data, start_ts, end_ts, cfg, coins_subset=None):
    coins_list = coins_subset if coins_subset is not None else COINS
    sig_col = cfg["sig_col"]
    score_col = cfg["score_col"]
    atr_col = cfg["atr_col"]
    sl_mult = cfg["sl_mult"]
    trail_mult = cfg["trail_mult"]
    trail_start_r = cfg["trail_start_r"]
    be_start_r = cfg["be_start_r"]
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
                sub[atr_col].to_numpy(),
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

        # 1. Сопровождение открытых сделок
        for coin in list(positions.keys()):
            row = lookup.get(coin, {}).get(ts)
            if row is None:
                continue
            high, low, close, atr, _, _ = row
            pos = positions[coin]
            exit_px = None

            if pos["side"] == 1:
                if low <= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 - SLIPPAGE_SIDE)
                elif high >= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 - SLIPPAGE_SIDE)
                else:
                    pos["peak"] = max(pos["peak"], high)
                    gain_r = (pos["peak"] - pos["entry"]) / pos["r_dist"]
                    if be_start_r > 0 and gain_r >= be_start_r and not pos["be_moved"]:
                        pos["sl"] = max(pos["sl"], pos["entry"] + 0.25 * pos["r_dist"])
                        pos["be_moved"] = True
                    if trail_mult > 0 and gain_r >= trail_start_r and np.isfinite(atr) and atr > 0:
                        pos["sl"] = max(pos["sl"], pos["peak"] - trail_mult * atr)
            else:
                if high >= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 + SLIPPAGE_SIDE)
                elif low <= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 + SLIPPAGE_SIDE)
                else:
                    pos["peak"] = min(pos["peak"], low)
                    gain_r = (pos["entry"] - pos["peak"]) / pos["r_dist"]
                    if be_start_r > 0 and gain_r >= be_start_r and not pos["be_moved"]:
                        pos["sl"] = min(pos["sl"], pos["entry"] - 0.25 * pos["r_dist"])
                        pos["be_moved"] = True
                    if trail_mult > 0 and gain_r >= trail_start_r and np.isfinite(atr) and atr > 0:
                        pos["sl"] = min(pos["sl"], pos["peak"] + trail_mult * atr)

            if exit_px is not None:
                gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
                net_pnl = gross - pos["entry_fee"] - exit_px * pos["qty"] * FEE_SIDE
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

        # 2. Текущая просадка и Kill-Switch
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

        # 3. Новые входы (авто-тормоз риска при просадке > 10%)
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
                entry_px = close * (1.0 + SLIPPAGE_SIDE) if side == 1 else close * (1.0 - SLIPPAGE_SIDE)
                r_dist = sl_mult * atr
                qty = (equity * eff_risk) / r_dist
                max_notional = equity * max_lev / MAX_OPEN_POSITIONS
                if qty * entry_px > max_notional:
                    qty = max_notional / entry_px
                if qty <= 0:
                    continue
                entry_fee = entry_px * qty * FEE_SIDE
                positions[coin] = {
                    "side": side,
                    "entry": entry_px,
                    "qty": qty,
                    "r_dist": r_dist,
                    "sl": entry_px - r_dist if side == 1 else entry_px + r_dist,
                    "tp": entry_px + tp_r * r_dist if side == 1 else entry_px - tp_r * r_dist,
                    "peak": entry_px,
                    "be_moved": False,
                    "entry_fee": entry_fee,
                }

    # Закрываем остаток в конце периода
    for coin, pos in list(positions.items()):
        px = last_close.get(coin, pos["entry"])
        exit_px = px * (1.0 - SLIPPAGE_SIDE) if pos["side"] == 1 else px * (1.0 + SLIPPAGE_SIDE)
        gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
        net_pnl = gross - pos["entry_fee"] - exit_px * pos["qty"] * FEE_SIDE
        equity += net_pnl
        trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl})

    return summarize(trades, equity, max_dd, kill_triggers, coins_list)


def summarize(trades, final_equity, max_dd, kill_triggers, coins_list):
    n = len(trades)
    ret_pct = (final_equity - INITIAL_EQUITY) / INITIAL_EQUITY * 100.0
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    wr = (len(wins) / n * 100.0) if n > 0 else 0.0
    gp = sum(wins)
    gl = abs(sum(losses))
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
        per_coin[coin] = {
            "n": len(ct),
            "wr": (len(cw) / len(ct) * 100.0) if ct else 0.0,
            "pnl": sum(ct),
            "pf": cpf,
        }

    return {
        "ret_pct": ret_pct,
        "final_eq": final_equity,
        "max_dd": max_dd,
        "n": n,
        "wr": wr,
        "pf": pf,
        "avg_rr": avg_rr,
        "kill": kill_triggers,
        "long_n": len(longs),
        "long_pnl": sum(longs),
        "short_n": len(shorts),
        "short_pnl": sum(shorts),
        "per_coin": per_coin,
    }


def rank_score(full, h1, h2):
    both_pos = 15.0 if (h1["ret_pct"] > 0 and h2["ret_pct"] > 0) else -10.0
    return full["ret_pct"] + (full["pf"] - 1.0) * 30.0 - full["max_dd"] * 0.7 + both_pos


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
    raw_map = {}
    for coin in COINS:
        print(f" -> {coin}")
        raw_map[coin] = download_coin(coin, start_ms, end_ms)

    btc_4h = build_btc_regime(raw_map["BTCUSDT"])
    prepared = {coin: prepare_indicators(raw_map[coin], btc_4h) for coin in COINS}

    results = []
    for cfg in STRATEGIES:
        full = run_simulation(prepared, test_start, test_end, cfg)
        h1 = run_simulation(prepared, test_start, mid_ts, cfg)
        h2 = run_simulation(prepared, mid_ts, test_end, cfg)
        sc = rank_score(full, h1, h2)
        results.append((sc, cfg, full, h1, h2))

    results.sort(reverse=True, key=lambda x: x[0])

    lines = [
        "⚔️ АРЕНА 4 СТРАТЕГИЙ (12 МЕС, ФЬЮЧЕРСЫ BYBIT)",
        f"Данные: {DATA_SOURCE_USED}",
        f"Период: {test_start.strftime('%Y-%m-%d')} -> {test_end.strftime('%Y-%m-%d')}",
        "Риск: 1% (0.5% при DD>10%) | Макс. позиций: 2 | Комиссия: 0.11%",
        "",
    ]

    for idx, (_, cfg, full, h1, h2) in enumerate(results, 1):
        if full["ret_pct"] >= 15 and full["pf"] >= 1.3 and h1["ret_pct"] > 0 and h2["ret_pct"] > 0 and full["max_dd"] <= 20:
            badge = "🟢"
        elif full["ret_pct"] > 0 and full["pf"] >= 1.05:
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

    # Разбор лидера по монетам + честный OOS-тест отбора монет
    _, best_cfg, best_full, best_h1, _ = results[0]
    lines.append(f"🏆 МОНЕТЫ ЛИДЕРА ({best_cfg['id']}):")
    for coin, st in sorted(best_full["per_coin"].items(), key=lambda x: x[1]["pnl"], reverse=True):
        mark = "✅" if (st["pnl"] > 15 and st["pf"] >= 1.2) else ("⚠️" if st["pnl"] >= 0 else "❌")
        lines.append(f"{mark} {coin.replace('USDT','')}: ${st['pnl']:+.1f} | PF {st['pf']:.2f} | {st['n']} сд. | WR {st['wr']:.0f}%")

    # Честный тест без подгонки: отбираем прибыльные монеты в 1-м полугодии и проверяем их вслепую во 2-м
    h1_winners = [c for c, st in best_h1["per_coin"].items() if st["pnl"] > 0]
    if len(h1_winners) >= 2:
        oos_h2 = run_simulation(prepared, mid_ts, test_end, best_cfg, coins_subset=h1_winners)
        short_names = ",".join(c.replace("USDT", "") for c in h1_winners)
        lines.extend([
            "",
            f"🧪 ЧЕСТНЫЙ OOS-ОТБОР (победители H1 -> тест в H2):",
            f"Монеты из H1: {short_names}",
            f"Итог во 2-м полугодии: {oos_h2['ret_pct']:+.2f}% | PF {oos_h2['pf']:.2f} | DD -{oos_h2['max_dd']:.1f}%",
        ])

    report = "\n".join(lines)
    print(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
