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
KILL_CONSEC_LOSSES = 3
KILL_DAILY_DD = -0.03
KILL_PAUSE_HOURS = 24
FEE_TAKER = 0.00055       # Bybit Taker (0.11% на круг)
FEE_MAKER = 0.00020       # Bybit Maker лимиткой (0.075% на круг)
SLIPPAGE_SIDE = 0.0002

HEADERS = {"User-Agent": "Mozilla/5.0"}
USE_FALLBACK_ONLY = False
DATA_SOURCE_USED = "Bybit"

STYLE_PARAMS = {
    "sfp_struct": {"struct_sl": True, "sl_mult": 1.8, "tp_r": 3.4, "be_r": 1.7, "trail_mult": 2.1, "trail_r": 2.1},
    "sfp_wide":   {"struct_sl": True, "sl_mult": 2.0, "tp_r": 3.8, "be_r": 1.8, "trail_mult": 2.2, "trail_r": 2.2},
    "sfp_atr":    {"struct_sl": False, "sl_mult": 2.0, "tp_r": 3.5, "be_r": 1.8, "trail_mult": 2.1, "trail_r": 2.2},
    "rs4h":       {"struct_sl": False, "sl_mult": 2.0, "tp_r": 5.5, "be_r": 1.8, "trail_mult": 2.4, "trail_r": 1.8},
}

STRATEGIES = [
    {"id": "S1", "name": "S1: SFP-Снайпер 36H (Стоп за хвост + 4H)", "sig_col": "sig_S1", "score_col": "score_S1", "type_col": None, "default_style": "sfp_struct", "atr_col": "atr", "max_pos": 2, "cooldown_h": 8},
    {"id": "S2", "name": "S2: SFP-Крупняк 48H (Свеча + объём)", "sig_col": "sig_S2", "score_col": "score_S2", "type_col": None, "default_style": "sfp_wide", "atr_col": "atr", "max_pos": 2, "cooldown_h": 10},
    {"id": "S3", "name": "S3: SFP-Фильтр 24H (M2 без ножей)", "sig_col": "sig_S3", "score_col": "score_S3", "type_col": None, "default_style": "sfp_atr", "atr_col": "atr", "max_pos": 2, "cooldown_h": 8},
    {"id": "S4", "name": "S4: Двойной Двигатель (S1 SFP + M3 RS4H)", "sig_col": "sig_S4", "score_col": "score_S4", "type_col": "type_S4", "default_style": "sfp_struct", "atr_col": "atr", "max_pos": 3, "cooldown_h": 8},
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
    b4["btc_ema50_4h"] = b4["close"].ewm(span=50, adjust=False).mean()
    b4["btc_adx_4h"] = calc_adx(b4, 14)
    return b4[["btc_close_4h", "btc_ema20_4h", "btc_ema50_4h", "btc_adx_4h"]]


def prepare_indicators(df, btc_4h, rs_rank_series):
    d = df.copy()
    d["atr"] = calc_atr(d, 14)
    d["adx"] = calc_adx(d, 14)
    d["rsi"] = calc_rsi(d["close"], 14)
    d["vol_sma"] = d["volume"].rolling(20).mean()
    d["rs_rank"] = rs_rank_series.reindex(d.index).fillna(4.5)

    # 4H без заглядывания в будущее
    df4 = d.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df4["ema20_4h"] = df4["close"].ewm(span=20, adjust=False).mean()
    df4["ema50_4h"] = df4["close"].ewm(span=50, adjust=False).mean()
    df4["adx_4h"] = calc_adx(df4, 14)
    df4["atr_4h"] = calc_atr(df4, 14)
    df4["rsi_4h"] = calc_rsi(df4["close"], 14)

    close_times = d.index + pd.Timedelta(hours=1)
    aligned4 = df4[["close", "ema20_4h", "ema50_4h", "adx_4h", "atr_4h", "rsi_4h"]].reindex(
        close_times, method="ffill"
    )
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
    close_pos = (d["close"] - d["low"]) / candle_rng  # 0=закрытие у дна, 1=у вершины

    # Защита от ловли ножей против сильного 4H тренда
    strong_up_4h = (d["ema20_4h"] > d["ema50_4h"]) & (d["close_4h"] > d["ema20_4h"]) & (d["adx_4h"] >= 24.0)
    strong_dn_4h = (d["ema20_4h"] < d["ema50_4h"]) & (d["close_4h"] < d["ema20_4h"]) & (d["adx_4h"] >= 24.0)
    btc_strong_up = (d["btc_adx_4h"] >= 28.0) & (d["btc_close_4h"] > d["btc_ema20_4h"])
    btc_strong_dn = (d["btc_adx_4h"] >= 28.0) & (d["btc_close_4h"] < d["btc_ema20_4h"])

    # === S1: SFP-Снайпер 36H ===
    hi36 = d["high"].shift(1).rolling(36).max()
    lo36 = d["low"].shift(1).rolling(36).min()
    short_s1 = (
        atr_ok & (~strong_up_4h) & (~btc_strong_up)
        & (d["high"] > hi36) & (d["close"] < hi36)
        & (upper_wick >= 0.38) & (close_pos <= 0.45)
        & (vol_ratio >= 1.25) & (d["rsi"] >= 55.0)
    )
    long_s1 = (
        atr_ok & (~strong_dn_4h) & (~btc_strong_dn)
        & (d["low"] < lo36) & (d["close"] > lo36)
        & (lower_wick >= 0.38) & (close_pos >= 0.55)
        & (vol_ratio >= 1.25) & (d["rsi"] <= 45.0)
    )
    d["sig_S1"] = np.where(long_s1, 1, np.where(short_s1, -1, 0))
    d["score_S1"] = (np.maximum(upper_wick, lower_wick).fillna(0.0) * vol_ratio.clip(upper=5.0))

    # === S2: SFP-Крупняк 48H (разворотная свеча + 2-дневная ликвидность) ===
    hi48 = d["high"].shift(1).rolling(48).max()
    lo48 = d["low"].shift(1).rolling(48).min()
    short_s2 = (
        atr_ok & (~strong_up_4h) & (~btc_strong_up)
        & (d["high"] > hi48) & (d["close"] < hi48)
        & (d["close"] <= d["open"]) & (upper_wick >= 0.35)
        & (vol_ratio >= 1.20) & (d["rsi"] >= 54.0)
    )
    long_s2 = (
        atr_ok & (~strong_dn_4h) & (~btc_strong_dn)
        & (d["low"] < lo48) & (d["close"] > lo48)
        & (d["close"] >= d["open"]) & (lower_wick >= 0.35)
        & (vol_ratio >= 1.20) & (d["rsi"] <= 46.0)
    )
    d["sig_S2"] = np.where(long_s2, 1, np.where(short_s2, -1, 0))
    d["score_S2"] = (np.maximum(upper_wick, lower_wick).fillna(0.0) * vol_ratio.clip(upper=5.0))

    # === S3: SFP-Фильтр 24H (улучшенный M2 без ловли ножей) ===
    hi24 = d["high"].shift(1).rolling(24).max()
    lo24 = d["low"].shift(1).rolling(24).min()
    ban_long_24 = (d["ema20_4h"] < d["ema50_4h"]) & (d["adx_4h"] >= 20.0)
    ban_short_24 = (d["ema20_4h"] > d["ema50_4h"]) & (d["adx_4h"] >= 20.0)
    short_s3 = (
        atr_ok & (~ban_short_24) & (~btc_strong_up)
        & (d["high"] > hi24) & (d["close"] < hi24)
        & (upper_wick >= 0.38) & (vol_ratio >= 1.20)
        & (d["rsi"] >= 55.0)
    )
    long_s3 = (
        atr_ok & (~ban_long_24) & (~btc_strong_dn)
        & (d["low"] < lo24) & (d["close"] > lo24)
        & (lower_wick >= 0.38) & (vol_ratio >= 1.20)
        & (d["rsi"] <= 45.0)
    )
    d["sig_S3"] = np.where(long_s3, 1, np.where(short_s3, -1, 0))
    d["score_S3"] = (np.maximum(upper_wick, lower_wick).fillna(0.0) * vol_ratio.clip(upper=5.0))

    # === M3 (RS 4H) для сборки Двойного Двигателя S4 ===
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
    sig_m3 = np.where(long_m3, 1, np.where(short_m3, -1, 0))
    score_m3 = (d["adx_4h"] * (d["rs_rank"] - 4.5).abs()).fillna(0.0)

    # === S4: Двойной Двигатель (S1 SFP 1H + M3 RS 4H) ===
    d["sig_S4"] = np.where(d["sig_S1"] != 0, d["sig_S1"], sig_m3)
    d["type_S4"] = np.where(d["sig_S1"] != 0, 1, np.where(sig_m3 != 0, 2, 0))
    d["score_S4"] = np.where(d["sig_S1"] != 0, d["score_S1"] * 10.0, score_m3)

    return d


def run_simulation(prepared_data, start_ts, end_ts, cfg, coins_subset=None, fee_entry=FEE_TAKER, fee_exit=FEE_TAKER, entry_slip=SLIPPAGE_SIDE, exit_slip=SLIPPAGE_SIDE):
    coins_list = coins_subset if coins_subset is not None else COINS
    sig_col = cfg["sig_col"]
    score_col = cfg["score_col"]
    type_col = cfg["type_col"]
    max_pos = cfg["max_pos"]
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
            ts: (h, l, c, atr, atr4, sig, sc, stype)
            for ts, h, l, c, atr, atr4, sig, sc, stype in zip(
                sub.index,
                sub["high"].to_numpy(),
                sub["low"].to_numpy(),
                sub["close"].to_numpy(),
                sub["atr"].to_numpy(),
                sub["atr_4h"].to_numpy(),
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

        # 1. Сопровождение открытых позиций
        for coin in list(positions.keys()):
            row = lookup.get(coin, {}).get(ts)
            if row is None:
                continue
            high, low, close, atr, atr4, _, _, _ = row
            pos = positions[coin]
            cur_atr = atr4 if pos["use_atr4"] else atr
            exit_px = None

            if pos["side"] == 1:
                if low <= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 - exit_slip)
                elif high >= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 - exit_slip)
                else:
                    pos["peak"] = max(pos["peak"], high)
                    gain_r = (pos["peak"] - pos["entry"]) / pos["r_dist"]
                    if pos["be_r"] > 0 and gain_r >= pos["be_r"] and not pos["be_moved"]:
                        pos["sl"] = max(pos["sl"], pos["entry"] + 0.2 * pos["r_dist"])
                        pos["be_moved"] = True
                    if pos["trail_mult"] > 0 and gain_r >= pos["trail_r"] and np.isfinite(cur_atr) and cur_atr > 0:
                        pos["sl"] = max(pos["sl"], pos["peak"] - pos["trail_mult"] * cur_atr)
            else:
                if high >= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 + exit_slip)
                elif low <= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 + exit_slip)
                else:
                    pos["peak"] = min(pos["peak"], low)
                    gain_r = (pos["entry"] - pos["peak"]) / pos["r_dist"]
                    if pos["be_r"] > 0 and gain_r >= pos["be_r"] and not pos["be_moved"]:
                        pos["sl"] = min(pos["sl"], pos["entry"] - 0.2 * pos["r_dist"])
                        pos["be_moved"] = True
                    if pos["trail_mult"] > 0 and gain_r >= pos["trail_r"] and np.isfinite(cur_atr) and cur_atr > 0:
                        pos["sl"] = min(pos["sl"], pos["peak"] + pos["trail_mult"] * cur_atr)

            if exit_px is not None:
                gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
                net_pnl = gross - pos["entry_fee"] - exit_px * pos["qty"] * fee_exit
                equity += net_pnl
                trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl, "eng": pos["eng"]})
                del positions[coin]
                cooldown_until[coin] = ts + pd.Timedelta(hours=pos["cd_h"])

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

        # 3. Новые входы (авто-снижение риска вдвое при DD >= 10%)
        if len(positions) < max_pos and (pause_until is None or ts >= pause_until) and equity > 50.0:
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
                high, low, close, atr, atr4, sig, sc, stype = row
                if sig == 0 or close <= 0:
                    continue
                use_atr4 = (type_col is not None and stype == 2)
                use_atr = atr4 if use_atr4 else atr
                if not np.isfinite(use_atr) or use_atr <= 0:
                    continue
                candidates.append((sc, coin, int(sig), high, low, close, use_atr, int(stype), use_atr4))

            candidates.sort(reverse=True, key=lambda x: x[0])
            for _, coin, side, high, low, close, use_atr, stype, use_atr4 in candidates:
                if len(positions) >= max_pos:
                    break
                # Для S4 ограничиваем максимум 2 позиции на один движок
                if type_col is not None:
                    eng_name = "SFP" if stype == 1 else "RS4H"
                    if sum(1 for p in positions.values() if p["eng"] == eng_name) >= 2:
                        continue
                    p = STYLE_PARAMS["sfp_struct"] if stype == 1 else STYLE_PARAMS["rs4h"]
                    cd_h = 8 if stype == 1 else 16
                else:
                    eng_name = cfg["id"]
                    p = STYLE_PARAMS[cfg["default_style"]]
                    cd_h = cooldown_h

                entry_px = close * (1.0 + entry_slip) if side == 1 else close * (1.0 - entry_slip)
                if p["struct_sl"]:
                    raw_dist = (entry_px - (low - 0.35 * use_atr)) if side == 1 else ((high + 0.35 * use_atr) - entry_px)
                    r_dist = float(np.clip(raw_dist, 1.3 * use_atr, 2.8 * use_atr))
                else:
                    r_dist = p["sl_mult"] * use_atr

                qty = (equity * eff_risk) / r_dist
                max_notional = equity * max_lev / max_pos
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
                    "use_atr4": use_atr4,
                    "eng": eng_name,
                    "cd_h": cd_h,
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
        trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl, "eng": pos["eng"]})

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
    trade_pen = -20.0 if full["n"] < 70 else 0.0
    return full["ret_pct"] + (full["pf"] - 1.0) * 45.0 - full["max_dd"] * 0.9 + both_pos + trade_pen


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
        "🎯 АРЕНА v4: ПОЛИРОВКА ЧЕМПИОНОВ (12 МЕС, BYBIT)",
        f"Данные: {DATA_SOURCE_USED}",
        f"Период: {test_start.strftime('%Y-%m-%d')} -> {test_end.strftime('%Y-%m-%d')}",
        "Риск: 1% | Kill-Switch: 3 стопа / -3% день | Taker: 0.11%",
        "",
    ]

    for idx, (_, cfg, full, h1, h2) in enumerate(results, 1):
        if full["ret_pct"] >= 20 and full["pf"] >= 1.30 and h1["ret_pct"] > 0 and h2["ret_pct"] > 0 and full["max_dd"] <= 18:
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
    maker_full = run_simulation(prepared, test_start, test_end, best_cfg, fee_entry=FEE_MAKER, fee_exit=FEE_TAKER, entry_slip=0.0)
    stress_full = run_simulation(prepared, test_start, test_end, best_cfg, fee_entry=FEE_TAKER * 1.4, fee_exit=FEE_TAKER * 1.4, entry_slip=SLIPPAGE_SIDE * 2.0, exit_slip=SLIPPAGE_SIDE * 2.0)

    # Проверка по 4 независимым кварталам
    q_edges = [test_start + pd.Timedelta(days=int(round(TEST_DAYS * i / 4))) for i in range(5)]
    q_parts = []
    for qi in range(4):
        qr = run_simulation(prepared, q_edges[qi], q_edges[qi + 1], best_cfg)
        q_parts.append(f"Q{qi+1}:{qr['ret_pct']:+.1f}%")

    lines.extend([
        f"🛡 ПРОВЕРКА ЧЕМПИОНА ({best_cfg['id']}):",
        f"• По кварталам: {' | '.join(q_parts)}",
        f"• Лимитный вход (Maker 0.02%): {maker_full['ret_pct']:+.2f}% | PF {maker_full['pf']:.2f} | DD -{maker_full['max_dd']:.1f}%",
        f"• Стресс-тест (комиссия/слип x1.5): {stress_full['ret_pct']:+.2f}% | PF {stress_full['pf']:.2f}",
        "",
        f"🏆 МОНЕТЫ ЧЕМПИОНА ({best_cfg['id']}):",
    ])

    for coin, st in sorted(best_full["per_coin"].items(), key=lambda x: x[1]["pnl"], reverse=True):
        mark = "✅" if (st["pnl"] > 15 and st["pf"] >= 1.25) else ("⚠️" if st["pnl"] >= 0 else "❌")
        lines.append(f"{mark} {coin.replace('USDT','')}: ${st['pnl']:+.1f} | PF {st['pf']:.2f} | {st['n']} сд. | WR {st['wr']:.0f}%")

    report = "\n".join(lines)
    print(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
