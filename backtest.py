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
WARMUP_DAYS = 45
INITIAL_EQUITY = 1000.0
RISK_PER_TRADE = 0.01
MAX_OPEN_POSITIONS = 3
COOLDOWN_HOURS = 6
KILL_CONSEC_LOSSES = 3
KILL_DAILY_DD = -0.03
KILL_PAUSE_HOURS = 24
SLIPPAGE_SIDE = 0.0002

HEADERS = {"User-Agent": "Mozilla/5.0"}
USE_FALLBACK_ONLY = False
DATA_SOURCE_USED = "Bybit"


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
            raise RuntimeError(f"Bybit retCode {payload.get('retCode')}: {payload.get('retMsg')}")
        rows = payload.get("result", {}).get("list", [])
        if not rows:
            break
        rows_all.extend(rows)
        oldest_ts = int(rows[-1][0])
        if oldest_ts <= start_ms or len(rows) < 2:
            break
        cur_end = oldest_ts - 1
        time.sleep(0.08)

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
        time.sleep(0.08)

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
            print(f"[INFO] Bybit недоступен с IP сервера ({e}) -> переключаюсь на data-api.binance.vision")
            USE_FALLBACK_ONLY = True

    if USE_FALLBACK_ONLY or df.empty:
        df = fetch_binance_vision_1h(symbol, start_ms, end_ms)
        DATA_SOURCE_USED = "Binance Vision (зеркало котировок, комиссии Bybit)"

    if df.empty:
        raise RuntimeError(f"Не удалось скачать свечи для {symbol}")

    df["ts"] = df["ts"].astype(np.int64)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    df = df.iloc[:-1].copy()  # строго отбрасываем текущую незакрытую свечу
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


def prepare_indicators(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["atr"] = calc_atr(d, 14)
    d["adx"] = calc_adx(d, 14)
    d["rsi"] = calc_rsi(d["close"], 14)
    d["vol_sma"] = d["volume"].rolling(20).mean()

    # Старший таймфрейм 4H строго без заглядывания в будущее
    df4 = d.resample("4h", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df4["ema50_4h"] = df4["close"].ewm(span=50, adjust=False).mean()
    df4["ema200_4h"] = df4["close"].ewm(span=200, adjust=False).mean()
    df4["adx_4h"] = calc_adx(df4, 14)
    df4["ema50_slope"] = df4["ema50_4h"] - df4["ema50_4h"].shift(3)

    close_times = d.index + pd.Timedelta(hours=1)
    aligned4 = df4[["close", "ema50_4h", "ema200_4h", "adx_4h", "ema50_slope"]].reindex(
        close_times, method="ffill"
    )
    aligned4.index = d.index
    aligned4 = aligned4.rename(columns={"close": "close_4h"})
    d = d.join(aligned4)

    low3 = d["low"].rolling(3).min()
    high3 = d["high"].rolling(3).max()
    atr_pct = d["atr"] / d["close"].replace(0, np.nan)
    vol_ratio = d["volume"] / d["vol_sma"].replace(0, np.nan)

    # Фильтр режима рынка: пропускаем боковик и аномальную болтанку
    regime_ok = (
        (d["adx"] >= 20.0)
        & (d["adx_4h"] >= 18.0)
        & (atr_pct >= 0.003)
        & (atr_pct <= 0.045)
        & (vol_ratio >= 0.90)
    )

    trend_up = (d["ema50_4h"] > d["ema200_4h"]) & (d["close_4h"] > d["ema50_4h"]) & (d["ema50_slope"] > 0)
    trend_dn = (d["ema50_4h"] < d["ema200_4h"]) & (d["close_4h"] < d["ema50_4h"]) & (d["ema50_slope"] < 0)

    long_sig = (
        regime_ok & trend_up
        & (d["ema20"] > d["ema50"])
        & (low3 <= d["ema20"] * 1.003)
        & (d["close"] > d["open"])
        & (d["close"] > d["ema20"])
        & (d["rsi"] >= 42.0) & (d["rsi"] <= 68.0)
    )
    short_sig = (
        regime_ok & trend_dn
        & (d["ema20"] < d["ema50"])
        & (high3 >= d["ema20"] * 0.997)
        & (d["close"] < d["open"])
        & (d["close"] < d["ema20"])
        & (d["rsi"] >= 32.0) & (d["rsi"] <= 58.0)
    )

    d["signal"] = np.where(long_sig, 1, np.where(short_sig, -1, 0))
    d["score"] = (d["adx"] * vol_ratio.clip(upper=5.0)).fillna(0.0)
    return d


def run_simulation(prepared_data, start_ts, end_ts, mode="futures"):
    allow_short = mode == "futures"
    fee_side = 0.00055 if mode == "futures" else 0.0010  # 0.11% vs 0.20% на круг
    max_lev = 3.0 if mode == "futures" else 1.0

    lookup = {}
    all_ts_set = set()
    for coin, df in prepared_data.items():
        sub = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
        if sub.empty:
            continue
        all_ts_set.update(sub.index)
        lookup[coin] = {
            ts: (o, h, l, c, atr, sig, sc)
            for ts, o, h, l, c, atr, sig, sc in zip(
                sub.index,
                sub["open"].to_numpy(),
                sub["high"].to_numpy(),
                sub["low"].to_numpy(),
                sub["close"].to_numpy(),
                sub["atr"].to_numpy(),
                sub["signal"].to_numpy(),
                sub["score"].to_numpy(),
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
                last_close[coin] = row[3]

        # 1. Сопровождение открытых сделок
        for coin in list(positions.keys()):
            row = lookup.get(coin, {}).get(ts)
            if row is None:
                continue
            _, high, low, close, atr, _, _ = row
            pos = positions[coin]
            exit_px = None
            reason = None

            if pos["side"] == 1:
                if low <= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 - SLIPPAGE_SIDE)
                    reason = "TRAIL/BE" if pos["be_moved"] else "SL"
                elif high >= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 - SLIPPAGE_SIDE)
                    reason = "TP"
                else:
                    pos["peak"] = max(pos["peak"], high)
                    gain_r = (pos["peak"] - pos["entry"]) / pos["r_dist"]
                    if gain_r >= 1.5 and not pos["be_moved"]:
                        pos["sl"] = max(pos["sl"], pos["entry"] + 0.15 * pos["r_dist"])
                        pos["be_moved"] = True
                    if gain_r >= 2.0 and np.isfinite(atr) and atr > 0:
                        pos["sl"] = max(pos["sl"], pos["peak"] - 1.8 * atr)
            else:
                if high >= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 + SLIPPAGE_SIDE)
                    reason = "TRAIL/BE" if pos["be_moved"] else "SL"
                elif low <= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 + SLIPPAGE_SIDE)
                    reason = "TP"
                else:
                    pos["peak"] = min(pos["peak"], low)
                    gain_r = (pos["entry"] - pos["peak"]) / pos["r_dist"]
                    if gain_r >= 1.5 and not pos["be_moved"]:
                        pos["sl"] = min(pos["sl"], pos["entry"] - 0.15 * pos["r_dist"])
                        pos["be_moved"] = True
                    if gain_r >= 2.0 and np.isfinite(atr) and atr > 0:
                        pos["sl"] = min(pos["sl"], pos["peak"] + 1.8 * atr)

            if exit_px is not None:
                gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
                exit_fee = exit_px * pos["qty"] * fee_side
                net_pnl = gross - pos["entry_fee"] - exit_fee
                equity += net_pnl
                trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl, "reason": reason})
                del positions[coin]
                cooldown_until[coin] = ts + pd.Timedelta(hours=COOLDOWN_HOURS)

                if net_pnl < 0:
                    consec_losses += 1
                    if consec_losses >= KILL_CONSEC_LOSSES:
                        pause_until = ts + pd.Timedelta(hours=KILL_PAUSE_HOURS)
                        consec_losses = 0
                        kill_triggers += 1
                else:
                    consec_losses = 0

        # 2. Пересчёт просадки и дневного Kill-Switch
        unrealized = 0.0
        for coin, pos in positions.items():
            px = last_close.get(coin, pos["entry"])
            unrealized += (px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - px) * pos["qty"]
        total_eq = max(equity + unrealized, 1.0)

        if cur_day != ts.date():
            cur_day = ts.date()
            day_start_equity = total_eq

        peak_equity = max(peak_equity, total_eq)
        dd = (peak_equity - total_eq) / peak_equity * 100.0
        max_dd = max(max_dd, dd)

        if day_start_equity > 0 and (total_eq - day_start_equity) / day_start_equity <= KILL_DAILY_DD:
            if pause_until is None or ts >= pause_until:
                pause_until = ts + pd.Timedelta(hours=KILL_PAUSE_HOURS)
                kill_triggers += 1

        # 3. Новые входы (максимум MAX_OPEN_POSITIONS, берём самые сильные сигналы)
        if len(positions) < MAX_OPEN_POSITIONS and (pause_until is None or ts >= pause_until) and equity > 50.0:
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
                _, _, _, close, atr, sig, sc = row
                if sig == 0 or (sig == -1 and not allow_short):
                    continue
                if not np.isfinite(atr) or atr <= 0 or close <= 0:
                    continue
                candidates.append((sc, coin, int(sig), close, atr))

            candidates.sort(reverse=True, key=lambda x: x[0])
            free_slots = MAX_OPEN_POSITIONS - len(positions)
            for _, coin, side, close, atr in candidates[:free_slots]:
                entry_px = close * (1.0 + SLIPPAGE_SIDE) if side == 1 else close * (1.0 - SLIPPAGE_SIDE)
                r_dist = 2.0 * atr
                risk_usd = equity * RISK_PER_TRADE
                qty = risk_usd / r_dist
                max_notional = equity * max_lev / MAX_OPEN_POSITIONS
                if qty * entry_px > max_notional:
                    qty = max_notional / entry_px
                if qty <= 0:
                    continue
                entry_fee = entry_px * qty * fee_side
                positions[coin] = {
                    "side": side,
                    "entry": entry_px,
                    "qty": qty,
                    "r_dist": r_dist,
                    "sl": entry_px - r_dist if side == 1 else entry_px + r_dist,
                    "tp": entry_px + 5.0 * r_dist if side == 1 else entry_px - 5.0 * r_dist,
                    "peak": entry_px,
                    "be_moved": False,
                    "entry_fee": entry_fee,
                }

    # Закрываем остаток позиций по последней цене
    for coin, pos in list(positions.items()):
        px = last_close.get(coin, pos["entry"])
        exit_px = px * (1.0 - SLIPPAGE_SIDE) if pos["side"] == 1 else px * (1.0 + SLIPPAGE_SIDE)
        gross = (exit_px - pos["entry"]) * pos["qty"] if pos["side"] == 1 else (pos["entry"] - exit_px) * pos["qty"]
        net_pnl = gross - pos["entry_fee"] - exit_px * pos["qty"] * fee_side
        equity += net_pnl
        trades.append({"coin": coin, "side": pos["side"], "pnl": net_pnl, "reason": "END"})

    return summarize(trades, equity, max_dd, kill_triggers)


def summarize(trades, final_equity, max_dd, kill_triggers):
    n = len(trades)
    ret_pct = (final_equity - INITIAL_EQUITY) / INITIAL_EQUITY * 100.0
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    winrate = (len(wins) / n * 100.0) if n > 0 else 0.0
    gross_p = sum(wins)
    gross_l = abs(sum(losses))
    pf = (gross_p / gross_l) if gross_l > 0 else (99.9 if gross_p > 0 else 0.0)
    avg_win = (gross_p / len(wins)) if wins else 0.0
    avg_loss = (gross_l / len(losses)) if losses else 0.0
    avg_rr = (avg_win / avg_loss) if avg_loss > 0 else 0.0

    longs = [t["pnl"] for t in trades if t["side"] == 1]
    shorts = [t["pnl"] for t in trades if t["side"] == -1]

    per_coin = {}
    for coin in COINS:
        ct = [t["pnl"] for t in trades if t["coin"] == coin]
        cw = [p for p in ct if p > 0]
        cl = [p for p in ct if p <= 0]
        gp = sum(cw)
        gl = abs(sum(cl))
        cpf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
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
        "winrate": winrate,
        "pf": pf,
        "avg_rr": avg_rr,
        "kill": kill_triggers,
        "long_n": len(longs),
        "long_pnl": sum(longs),
        "short_n": len(shorts),
        "short_pnl": sum(shorts),
        "per_coin": per_coin,
    }


def send_telegram(text):
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[WARN] TG_BOT_TOKEN или TG_CHAT_ID не заданы, печатаю только в лог.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text[i:i + 3800] for i in range(0, len(text), 3800)]
    for ch in chunks:
        r = requests.post(url, json={"chat_id": chat_id, "text": ch}, timeout=20)
        print(f"[TG] status={r.status_code}")
        if r.status_code != 200:
            print(f"[TG ERROR] {r.text}")


def verdict_label(full_res, h1_res, h2_res):
    if full_res["ret_pct"] >= 15 and full_res["pf"] >= 1.3 and h1_res["ret_pct"] > 0 and h2_res["ret_pct"] > 0 and full_res["max_dd"] <= 20:
        return "🟢 ХОРОШО: уверенный плюс в обоих полугодиях! Отсеиваем слабые монеты и идём в Paper Trading."
    if full_res["ret_pct"] > 0 and full_res["pf"] >= 1.05:
        return "🟡 СРЕДНЕ: есть плюс, но нужна докрутка параметров и отсев слабых монет."
    return "🔴 СЛАБО / МИНУС: в таком виде не запускаем — докручиваем логику входа."


def main():
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    fetch_start = now_utc - timedelta(days=TEST_DAYS + WARMUP_DAYS)
    test_start = pd.Timestamp(now_utc - timedelta(days=TEST_DAYS))
    mid_ts = pd.Timestamp(now_utc - timedelta(days=TEST_DAYS // 2))
    test_end = pd.Timestamp(now_utc)

    start_ms = int(fetch_start.timestamp() * 1000)
    end_ms = int(now_utc.timestamp() * 1000)

    print("Скачиваю 12 месяцев 1H-свечей по 8 парам...")
    prepared = {}
    for coin in COINS:
        print(f" -> {coin}")
        raw = download_coin(coin, start_ms, end_ms)
        prepared[coin] = prepare_indicators(raw)

    fut_full = run_simulation(prepared, test_start, test_end, mode="futures")
    fut_h1 = run_simulation(prepared, test_start, mid_ts, mode="futures")
    fut_h2 = run_simulation(prepared, mid_ts, test_end, mode="futures")

    spot_full = run_simulation(prepared, test_start, test_end, mode="spot")
    spot_h1 = run_simulation(prepared, test_start, mid_ts, mode="spot")
    spot_h2 = run_simulation(prepared, mid_ts, test_end, mode="spot")

    v_text = verdict_label(fut_full, fut_h1, fut_h2)

    lines = [
        "📊 БЭКТЕСТ CRYPTO-BOT (12 МЕСЯЦЕВ, 1H + 4H)",
        f"Источник свечей: {DATA_SOURCE_USED}",
        f"Период: {test_start.strftime('%Y-%m-%d')} -> {test_end.strftime('%Y-%m-%d')}",
        f"Депозит: $1000 | Риск: 1% | Макс. позиций: {MAX_OPEN_POSITIONS}",
        "",
        f"ВЕРДИКТ (ФЬЮЧЕРСЫ): {v_text}",
        "",
        "═══ 1. ФЬЮЧЕРСЫ (Лонг + Шорт, комиссия 0.11%) ═══",
        f"• Итог 12 мес: {fut_full['ret_pct']:+.2f}% (${fut_full['final_eq']:.0f})",
        f"• Макс. просадка: -{fut_full['max_dd']:.2f}%",
        f"• Profit Factor: {fut_full['pf']:.2f} | Avg R:R: 1:{fut_full['avg_rr']:.2f}",
        f"• Сделок: {fut_full['n']} (~{fut_full['n']/365:.2f}/день) | Винрейт: {fut_full['winrate']:.1f}%",
        f"• Лонги: {fut_full['long_n']} (${fut_full['long_pnl']:+.1f}) | Шорты: {fut_full['short_n']} (${fut_full['short_pnl']:+.1f})",
        f"• Kill-Switch срабатывал: {fut_full['kill']} раз",
        f"• 1-е полугодие: {fut_h1['ret_pct']:+.2f}% (PF {fut_h1['pf']:.2f}, DD -{fut_h1['max_dd']:.1f}%)",
        f"• 2-е полугодие: {fut_h2['ret_pct']:+.2f}% (PF {fut_h2['pf']:.2f}, DD -{fut_h2['max_dd']:.1f}%)",
        "",
        "═══ 2. СПОТ (Только Лонг, комиссия 0.20%) ═══",
        f"• Итог 12 мес: {spot_full['ret_pct']:+.2f}% (${spot_full['final_eq']:.0f})",
        f"• Макс. просадка: -{spot_full['max_dd']:.2f}%",
        f"• Profit Factor: {spot_full['pf']:.2f} | Сделок: {spot_full['n']} | Винрейт: {spot_full['winrate']:.1f}%",
        f"• 1-е полугодие: {spot_h1['ret_pct']:+.2f}% | 2-е полугодие: {spot_h2['ret_pct']:+.2f}%",
        "",
        "═══ РАЗБОР ПО 8 МОНЕТАМ (ФЬЮЧЕРСЫ) ═══",
    ]

    sorted_coins = sorted(fut_full["per_coin"].items(), key=lambda x: x[1]["pnl"], reverse=True)
    for coin, st in sorted_coins:
        if st["pnl"] > 20 and st["pf"] >= 1.25:
            mark = "✅"
        elif st["pnl"] >= 0:
            mark = "⚠️"
        else:
            mark = "❌"
        short_name = coin.replace("USDT", "")
        lines.append(
            f"{mark} {short_name}: ${st['pnl']:+.1f} | PF {st['pf']:.2f} | {st['n']} сд. | WR {st['wr']:.0f}%"
        )

    report = "\n".join(lines)
    print(report)
    send_telegram(report)


if __name__ == "__main__":
    main()
