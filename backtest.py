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
KILL_CONSEC_LOSSES = 4
KILL_DAILY_DD = -0.035
KILL_PAUSE_HOURS = 24
FEE_TAKER = 0.00055       # Bybit Taker (0.11% на круг)
FEE_MAKER = 0.00020       # Bybit Maker лимиткой (0.075% на круг при выходе рынком)
SLIPPAGE_SIDE = 0.0002

HEADERS = {"User-Agent": "Mozilla/5.0"}
USE_FALLBACK_ONLY = False
DATA_SOURCE_USED = "Bybit"

STYLE_PARAMS = {
    "mr": {"sl_mult": 1.8, "tp_r": 2.2, "be_r": 1.2, "trail_mult": 0.0, "trail_r": 99.0, "exit_mid": True},
    "sfp": {"sl_mult": 2.0, "tp_r": 3.0, "be_r": 1.4, "trail_mult": 2.0, "trail_r": 2.0, "exit_mid": False},
    "trend": {"sl_mult": 2.3, "tp_r": 5.0, "be_r": 1.8, "trail_mult": 2.5, "trail_r": 1.8, "exit_mid": False},
    "rs4h": {"sl_mult": 2.0, "tp_r": 5.5, "be_r": 1.8, "trail_mult": 2.4, "trail_r": 1.8, "exit_mid": False},
}

STRATEGIES = [
    {"id": "M1", "name": "M1: Умный Отскок D2 (Боковик + SMA20)", "sig_col": "sig_M1", "score_col": "score_M1", "type_col": None, "default_style": "mr", "atr_col": "atr", "cooldown_h": 6},
    {"id": "M2", "name": "M2: Ловец Ложных Пробоев (SFP 1H)", "sig_col": "sig_M2", "score_col": "score_M2", "type_col": None, "default_style": "sfp", "atr_col": "atr", "cooldown_h": 8},
    {"id": "M3", "name": "M3: Лидеры vs Аутсайдеры (RS 4H)", "sig_col": "sig_M3", "score_col": "score_M3", "type_col": None, "default_style": "rs4h", "atr_col": "atr_4h", "cooldown_h": 16},
    {"id": "M4", "name": "M4: Гибрид-Переключатель (Тренд + Пила)", "sig_col": "sig_M4", "score_col": "score_M4", "type_col": "type_M4", "default_style": "mr", "atr_col": "atr", "cooldown_h": 6},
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


def calc_er(series, period=12):
    change = (series - series.shift(period)).abs()
    vol = series.diff().abs().rolling(period).sum()
    return (change / vol.replace(0, np.nan)).fillna(0.0)


def build_btc_regime(btc_df):
    b4 = btc_df.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    b4["btc_close_4h"] = b4["close"]
    b4["btc_ema20_4h"] = b4["close"].ewm(span=20, adjust=False).mean()
    b4["btc_ema50_4h"] = b4["close"].ewm(span=50, adjust=False).mean()
    b4["btc_ema200_4h"] = b4["close"].ewm(span=200, adjust=False).mean()
    b4["btc_adx_4h"] = calc_adx(b4, 14)
    b4["btc_er_4h"] = calc_er(b4["close"], 12)
    return b4[["btc_close_4h", "btc_ema20_4h", "btc_ema50_4h", "btc_ema200_4h", "btc_adx_4h", "btc_er_4h"]]


def prepare_indicators(df, btc_4h, rs_rank_series):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["atr"] = calc_atr(d, 14)
    d["adx"] = calc_adx(d, 14)
    d["rsi"] = calc_rsi(d["close"], 14)
    d["vol_sma"] = d["volume"].rolling(20).mean()
    d["rs_rank"] = rs_rank_series.reindex(d.index).fillna(4.5)

    sma20 = d["close"].rolling(20).mean()
    std20 = d["close"].rolling(20).std()
    d["sma20"] = sma20
    bb_up = sma20 + 2.05 * std20
    bb_dn = sma20 - 2.05 * std20

    # 4H свечи без заглядывания в будущее
    df4 = d.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df4["ema20_4h"] = df4["close"].ewm(span=20, adjust=False).mean()
    df4["ema50_4h"] = df4["close"].ewm(span=50, adjust=False).mean()
    df4["ema200_4h"] = df4["close"].ewm(span=200, adjust=False).mean()
    df4["adx_4h"] = calc_adx(df4, 14)
    df4["atr_4h"] = calc_atr(df4, 14)
    df4["rsi_4h"] = calc_rsi(df4["close"], 14)
    df4["er_4h"] = calc_er(df4["close"], 12)

    close_times = d.index + pd.Timedelta(hours=1)
    aligned4 = df4[
        ["close", "ema20_4h", "ema50_4h", "ema200_4h", "adx_4h", "atr_4h", "rsi_4h", "er_4h"]
    ].reindex(close_times, method="ffill")
    aligned4.index = d.index
    aligned4 = aligned4.rename(columns={"close": "close_4h"})

    aligned_btc = btc_4h.reindex(close_times, method="ffill")
    aligned_btc.index = d.index
    d = d.join(aligned4).join(aligned_btc)

    atr_pct = d["atr"] / d["close"].replace(0, np.nan)
    atr_ok = (atr_pct >= 0.003) & (atr_pct <= 0.045)
    vol_ratio = (d["volume"] / d["vol_sma"].replace(0, np.nan)).fillna(0.0)
    candle_rng = (d["high"] - d["low"]).replace(0, np.nan)
    body_ratio = (d["close"] - d["open"]).abs() / candle_rng
    upper_wick = (d["high"] - np.maximum(d["open"], d["close"])) / candle_rng
    lower_wick = (np.minimum(d["open"], d["close"]) - d["low"]) / candle_rng

    # === M1: Умный Отскок D2 (Боковик / Efficiency Ratio + возврат к SMA20) ===
    chop_ok = (d["adx_4h"] < 28.0) & (d["er_4h"] < 0.42) & (d["adx"] < 32.0)
    touched_dn = (d["low"] <= bb_dn) | (d["low"].shift(1) <= bb_dn.shift(1))
    touched_up = (d["high"] >= bb_up) | (d["high"].shift(1) >= bb_up.shift(1))
    rsi_os = (d["rsi"] <= 34.0) | (d["rsi"].shift(1) <= 32.0)
    rsi_ob = (d["rsi"] >= 66.0) | (d["rsi"].shift(1) >= 68.0)

    long_m1 = (
        atr_ok & chop_ok
        & (d["close_4h"] >= d["ema50_4h"] * 0.94)
        & (d["btc_close_4h"] >= d["btc_ema50_4h"] * 0.96)
        & touched_dn & rsi_os
        & (d["close"] > d["open"]) & (d["close"] > bb_dn)
    )
    short_m1 = (
        atr_ok & chop_ok
        & (d["close_4h"] <= d["ema50_4h"] * 1.06)
        & (d["btc_close_4h"] <= d["btc_ema50_4h"] * 1.04)
        & touched_up & rsi_ob
        & (d["close"] < d["open"]) & (d["close"] < bb_up)
    )
    d["sig_M1"] = np.where(long_m1, 1, np.where(short_m1, -1, 0))
    d["score_M1"] = (50.0 - d["rsi"]).abs().fillna(0.0)

    # === M2: Ловец Ложных Пробоев (Liquidity Sweep / SFP 1H) ===
    hi24 = d["high"].shift(1).rolling(24).max()
    lo24 = d["low"].shift(1).rolling(24).min()
    btc_parabolic_up = (d["btc_adx_4h"] > 34.0) & (d["btc_close_4h"] > d["btc_ema20_4h"])
    btc_waterfall_dn = (d["btc_adx_4h"] > 34.0) & (d["btc_close_4h"] < d["btc_ema20_4h"])

    short_m2 = (
        atr_ok & (~btc_parabolic_up)
        & (d["high"] > hi24) & (d["close"] < hi24)
        & (upper_wick >= 0.35) & (vol_ratio >= 1.15)
        & (d["rsi"] >= 54.0)
    )
    long_m2 = (
        atr_ok & (~btc_waterfall_dn)
        & (d["low"] < lo24) & (d["close"] > lo24)
        & (lower_wick >= 0.35) & (vol_ratio >= 1.15)
        & (d["rsi"] <= 46.0)
    )
    d["sig_M2"] = np.where(long_m2, 1, np.where(short_m2, -1, 0))
    d["score_M2"] = (np.maximum(upper_wick, lower_wick).fillna(0.0) * vol_ratio.clip(upper=5.0))

    # === M3: Лидеры vs Аутсайдеры (Relative Strength 4H) ===
    is_4h_close = pd.Series(close_times.hour % 4 == 0, index=d.index)
    long_m3 = (
        is_4h_close
        & (d["rs_rank"] >= 7.0)
        & (d["btc_close_4h"] > d["btc_ema50_4h"]) & (d["btc_ema20_4h"] > d["btc_ema50_4h"])
        & (d["close_4h"] > d["ema20_4h"]) & (d["ema20_4h"] > d["ema50_4h"])
        & (d["adx_4h"] >= 18.0) & (d["rsi_4h"] >= 50.0) & (d["rsi_4h"] <= 72.0)
    )
    short_m3 = (
        is_4h_close
        & (d["rs_rank"] <= 2.0)
        & (d["btc_close_4h"] < d["btc_ema50_4h"]) & (d["btc_ema20_4h"] < d["btc_ema50_4h"])
        & (d["close_4h"] < d["ema20_4h"]) & (d["ema20_4h"] < d["ema50_4h"])
        & (d["adx_4h"] >= 18.0) & (d["rsi_4h"] <= 50.0) & (d["rsi_4h"] >= 28.0)
    )
    d["sig_M3"] = np.where(long_m3, 1, np.where(short_m3, -1, 0))
    d["score_M3"] = (d["adx_4h"] * (d["rs_rank"] - 4.5).abs()).fillna(0.0)

    # === M4: Гибрид-Переключатель Режимов (Тренд C + Пила M1) ===
    trend_regime = (d["adx_4h"] >= 24.0) & (d["er_4h"] >= 0.35)
    low3 = d["low"].rolling(3).min()
    high3 = d["high"].rolling(3).max()
    trend_long = (
        atr_ok & trend_regime
        & (d["ema20_4h"] > d["ema50_4h"]) & (d["close_4h"] > d["ema50_4h"])
        & (d["btc_close_4h"] > d["btc_ema50_4h"])
        & (d["ema20"] > d["ema50"]) & (low3 <= d["ema20"])
        & (d["close"] > d["ema20"]) & (d["close"] > d["open"]) & (body_ratio >= 0.42)
        & (d["rsi"] >= 45.0) & (d["rsi"] <= 66.0)
    )
    trend_short = (
        atr_ok & trend_regime
        & (d["ema20_4h"] < d["ema50_4h"]) & (d["close_4h"] < d["ema50_4h"])
        & (d["btc_close_4h"] < d["btc_ema50_4h"])
        & (d["ema20"] < d["ema50"]) & (high3 >= d["ema20"])
        & (d["close"] < d["ema20"]) & (d["close"] < d["open"]) & (body_ratio >= 0.42)
        & (d["rsi"] >= 34.0) & (d["rsi"] <= 55.0)
    )
    tr_sig = np.where(trend_long, 1, np.where(trend_short, -1, 0))
    mr_sig = np.where(~trend_regime, d["sig_M1"], 0)

    d["sig_M4"] = np.where(tr_sig != 0, tr_sig, mr_sig)
    d["type_M4"] = np.where(tr_sig != 0, 1, np.where(mr_sig != 0, 2, 0))
    d["score_M4"] = np.where(tr_sig != 0, d["adx_4h"].fillna(0.0), d["score_M1"])

    return d


def run_simulation(prepared_data, start_ts, end_ts, cfg, coins_subset=None, fee_entry=FEE_TAKER, fee_exit=FEE_TAKER, entry_slip=SLIPPAGE_SIDE):
    coins_list = coins_subset if coins_subset is not None else COINS
    sig_col = cfg["sig_col"]
    score_col = cfg["score_col"]
    type_col = cfg["type_col"]
    atr_col = cfg["atr_col"]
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
        t_arr = sub[type_col].to_numpy() if type_col is not None else np.zeros(len(sub), dtype=int)
        lookup[coin] = {
            ts: (h, l, c, atr, mid, sig, sc, stype)
            for ts, h, l, c, atr, mid, sig, sc, stype in zip(
                sub.index,
                sub["high"].to_numpy(),
                sub["low"].to_numpy(),
                sub["close"].to_numpy(),
                sub[atr_col].to_numpy(),
                sub["sma20"].to_numpy(),
                sub[sig_col].to_numpy(),
                sub[score_col].to_numpy(),
                t_arr,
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
            high, low, close, atr, mid, _, _, _ = row
            pos = positions[coin]
            exit_px = None

            if pos["side"] == 1:
                if low <= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 - SLIPPAGE_SIDE)
                elif high >= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 - SLIPPAGE_SIDE)
                elif pos["exit_mid"] and np.isfinite(mid) and close >= mid and (close - pos["entry"]) >= 0.7 * pos["r_dist"]:
                    exit_px = close * (1.0 - SLIPPAGE_SIDE)
                else:
                    pos["peak"] = max(pos["peak"], high)
                    gain_r = (pos["peak"] - pos["entry"]) / pos["r_dist"]
                    if pos["be_r"] > 0 and gain_r >= pos["be_r"] and not pos["be_moved"]:
                        pos["sl"] = max(pos["sl"], pos["entry"] + 0.2 * pos["r_dist"])
                        pos["be_moved"] = True
                    if pos["trail_mult"] > 0 and gain_r >= pos["trail_r"] and np.isfinite(atr) and atr > 0:
                        pos["sl"] = max(pos["sl"], pos["peak"] - pos["trail_mult"] * atr)
            else:
                if high >= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 + SLIPPAGE_SIDE)
                elif low <= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 + SLIPPAGE_SIDE)
                elif pos["exit_mid"] and np.isfinite(mid) and close <= mid and (pos["entry"] - close) >= 0.7 * pos["r_dist"]:
                    exit_px = close * (1.0 + SLIPPAGE_SIDE)
                else:
                    pos["peak"] = min(pos["peak"], low)
                    gain_r = (pos["entry"] - pos["peak"]) / pos["r_dist"]
                    if pos["be_r"] > 0 and gain_r >= pos["be_r"] and not pos["be_moved"]:
                        pos["sl"] = min(pos["sl"], pos["entry"] - 0.2 * pos["r_dist"])
                        pos["be_moved"] = True
                    if pos["trail_mult"] > 0 and gain_r >= pos["trail_r"] and np.isfinite(atr) and atr > 0:
                        pos["sl"] = min(pos["sl"], pos["peak"] + pos["trail_mult"] * atr)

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

        # 2. Просадка и Kill-Switch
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

        # 3. Новые входы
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
                _, _, close, atr, _, sig, sc, stype = row
                if sig == 0 or not np.isfinite(atr) or atr <= 0 or close <= 0:
                    continue
                candidates.append((sc, coin, int(sig), close, atr, int(stype)))

            candidates.sort(reverse=True, key=lambda x: x[0])
            free_slots = MAX_OPEN_POSITIONS - len(positions)
            for _, coin, side, close, atr, stype in candidates[:free_slots]:
                if type_col is not None:
                    p = STYLE_PARAMS["trend"] if stype == 1 else STYLE_PARAMS["mr"]
                else:
                    p = STYLE_PARAMS[cfg["default_style"]]

                entry_px = close * (1.0 + entry_slip) if side == 1 else close * (1.0 - entry_slip)
                r_dist = p["sl_mult"] * atr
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
                    "tp": entry_px + p["tp_r"] * r_dist if side == 1 else entry_px - p["tp_r"] * r_dist,
                    "be_r": p["be_r"],
                    "trail_mult": p["trail_mult"],
                    "trail_r": p["trail_r"],
                    "exit_mid": p["exit_mid"],
                    "peak": entry_px,
                    "be_moved": False,
                    "entry_fee": entry_px * qty * fee_entry,
                }

    for coin, pos in list(positions.items()):
        px = last_close.get(coin, pos["entry"])
        exit_px = px * (1.0 - SLIPPAGE_SIDE) if pos["side"] == 1 else px * (1.0 + SLIPPAGE_SIDE)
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
    both_pos = 18.0 if (h1["ret_pct"] > 0 and h2["ret_pct"] > 0) else -10.0
    return full["ret_pct"] + (full["pf"] - 1.0) * 35.0 - full["max_dd"] * 0.7 + both_pos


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

    close_panel = pd.DataFrame({c: raw_map[c]["close"] for c in COINS}).ffill()
    ret72_panel = close_panel / close_panel.shift(72) - 1.0
    rank_panel = ret72_panel.rank(axis=1, ascending=True)

    btc_4h = build_btc_regime(raw_map["BTCUSDT"])
    prepared = {c: prepare_indicators(raw_map[c], btc_4h, rank_panel[c]) for c in COINS}

    results = []
    for cfg in STRATEGIES:
        full = run_simulation(prepared, test_start, test_end, cfg)
        h1 = run_simulation(prepared, test_start, mid_ts, cfg)
        h2 = run_simulation(prepared, mid_ts, test_end, cfg)
        results.append((rank_score(full, h1, h2), cfg, full, h1, h2))

    results.sort(reverse=True, key=lambda x: x[0])

    lines = [
        "🔥 АРЕНА v3: QUANT-ДВИЖКИ (12 МЕС, BYBIT)",
        f"Данные: {DATA_SOURCE_USED}",
        f"Период: {test_start.strftime('%Y-%m-%d')} -> {test_end.strftime('%Y-%m-%d')}",
        "Риск: 1% | Макс. позиций: 2 | Комиссия Taker: 0.11%",
        "",
    ]

    for idx, (_, cfg, full, h1, h2) in enumerate(results, 1):
        if full["ret_pct"] >= 15 and full["pf"] >= 1.3 and h1["ret_pct"] > 0 and h2["ret_pct"] > 0 and full["max_dd"] <= 20:
            badge = "🟢"
        elif full["ret_pct"] > 0 and full["pf"] >= 1.08:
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

    _, best_cfg, best_full, best_h1, _ = results[0]
    maker_full = run_simulation(prepared, test_start, test_end, best_cfg, fee_entry=FEE_MAKER, fee_exit=FEE_TAKER, entry_slip=0.0)
    lines.append(f"💡 Лидер ({best_cfg['id']}) при лимитном входе (Maker 0.02%): {maker_full['ret_pct']:+.2f}% | PF {maker_full['pf']:.2f} | DD -{maker_full['max_dd']:.1f}%")
    lines.append("")
    lines.append(f"🏆 МОНЕТЫ ЛИДЕРА ({best_cfg['id']}):")
    for coin, st in sorted(best_full["per_coin"].items(), key=lambda x: x[1]["pnl"], reverse=True):
        mark = "✅" if (st["pnl"] > 15 and st["pf"] >= 1.2) else ("⚠️" if st["pnl"] >= 0 else "❌")
        lines.append(f"{mark} {coin.replace('USDT','')}: ${st['pnl']:+.1f} | PF {st['pf']:.2f} | {st['n']} сд. | WR {st['wr']:.0f}%")

    h1_winners = [c for c, st in best_h1["per_coin"].items() if st["pnl"] > 0]
    if len(h1_winners) >= 2:
        oos_h2 = run_simulation(prepared, mid_ts, test_end, best_cfg, coins_subset=h1_winners)
        lines.extend([
            "",
            f"🧪 OOS-ОТБОР (победители H1 -> тест в H2): {','.join(c.replace('USDT','') for c in h1_winners)}",
            f"Итог H2: {oos_h2['ret_pct']:+.2f}% | PF {oos_h2['pf']:.2f} | DD -{oos_h2['max_dd']:.1f}%",
        ])

    report = "\n".join(lines)
    print(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
