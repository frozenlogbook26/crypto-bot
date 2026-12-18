import json, os, re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests

COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "LINKUSDT", "AVAXUSDT", "SUIUSDT", "BNBUSDT"]
STATE_FILE = Path("paper_state.json")
INIT_EQ, BASE_RISK, DD_BRAKE = 1000.0, 0.01, 10.0
MAX_POS, MAX_LEV, COOLDOWN_H = 2, 3.0, 8
KILL_LOSSES, KILL_DAILY_DD, KILL_PAUSE_H = 3, -0.03, 24
FEE, SLIP = 0.00055, 0.0002  # Bybit Taker 0.11% + проскальзывание
SL_ATR, BE_R, TRAIL_R, TRAIL_ATR, TP_R = 2.0, 1.4, 2.0, 2.0, 3.2
HDR = {"User-Agent": "Mozilla/5.0 (CryptoBot/1.0)"}
USE_FB, SRC_NAME = False, "Bybit"
FEEDS = [("CoinTelegraph", "https://cointelegraph.com/rss"), ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/")]
KWS = {"BTCUSDT": ["btc", "bitcoin"], "ETHUSDT": ["eth", "ethereum"], "SOLUSDT": ["sol", "solana"], "XRPUSDT": ["xrp", "ripple"], "LINKUSDT": ["link", "chainlink"], "AVAXUSDT": ["avax", "avalanche"], "SUIUSDT": ["sui"], "BNBUSDT": ["bnb", "binance"]}


def send_tg(txt):
    tk, cid = os.environ.get("TG_BOT_TOKEN", "").strip(), os.environ.get("TG_CHAT_ID", "").strip()
    if not tk or not cid: return
    for i in range(0, len(txt), 3800):
        try: requests.post(f"https://api.telegram.org/bot{tk}/sendMessage", json={"chat_id": cid, "text": txt[i:i + 3800]}, timeout=20)
        except Exception: pass


def get_1h(sym):
    global USE_FB, SRC_NAME
    df = pd.DataFrame()
    if not USE_FB:
        try:
            r = requests.get("https://api.bybit.com/v5/market/kline", params={"category": "linear", "symbol": sym, "interval": "60", "limit": 600}, headers=HDR, timeout=20)
            if r.status_code in (403, 451): raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            d = r.json()
            if d.get("retCode") != 0: raise RuntimeError(d.get("retMsg"))
            df = pd.DataFrame(d["result"]["list"], columns=["ts", "open", "high", "low", "close", "volume", "t"])[["ts", "open", "high", "low", "close", "volume"]]
            SRC_NAME = "Bybit (USDT Perp)"
        except Exception:
            USE_FB = True
    if USE_FB or df.empty:
        r = requests.get("https://data-api.binance.vision/api/v3/klines", params={"symbol": sym, "interval": "1h", "limit": 600}, headers=HDR, timeout=20)
        r.raise_for_status()
        df = pd.DataFrame(r.json()).iloc[:, :6]
        df.columns = ["ts", "open", "high", "low", "close", "volume"]
        SRC_NAME = "Binance Vision (комиссии Bybit 0.11%)"
    df["ts"] = df["ts"].astype(np.int64)
    for c in ["open", "high", "low", "close", "volume"]: df[c] = df[c].astype(float)
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    df = df[df["ts"] + 3600_000 <= now_ms].copy()
    df.index = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df[["open", "high", "low", "close", "volume"]]


def calc_atr(df, p=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / p, adjust=False).mean()


def calc_adx(df, p=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = calc_atr(df, p).replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / p, adjust=False).mean() / atr
    mdi = 100.0 * pd.Series(mdm, index=df.index).ewm(alpha=1.0 / p, adjust=False).mean() / atr
    return (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).ewm(alpha=1.0 / p, adjust=False).mean()


def calc_rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0.0).ewm(alpha=1.0 / p, adjust=False).mean()
    l = (-d.clip(upper=0.0)).ewm(alpha=1.0 / p, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + g / l.replace(0, np.nan)))


def prep_p4(df, btc4):
    d = df.copy()
    d["atr"], d["rsi"], d["vsma"] = calc_atr(d), calc_rsi(d["close"]), d["volume"].rolling(20).mean()
    df4 = d.resample("4h", label="right", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    df4["e20_4"], df4["e50_4"], df4["adx_4"] = df4["close"].ewm(span=20, adjust=False).mean(), df4["close"].ewm(span=50, adjust=False).mean(), calc_adx(df4)
    ct = d.index + pd.Timedelta(hours=1)
    a4 = df4[["close", "e20_4", "e50_4", "adx_4"]].reindex(ct, method="ffill"); a4.index = d.index; a4 = a4.rename(columns={"close": "c4"})
    ab = btc4.reindex(ct, method="ffill"); ab.index = d.index
    d = d.join(a4).join(ab)
    vr = (d["volume"] / d["vsma"].replace(0, np.nan)).fillna(0.0)
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    uw, lw = (d["high"] - np.maximum(d["open"], d["close"])) / rng, (np.minimum(d["open"], d["close"]) - d["low"]) / rng
    atr_ok = ((d["atr"] / d["close"].replace(0, np.nan)) >= 0.003) & ((d["atr"] / d["close"].replace(0, np.nan)) <= 0.045)
    bp_up = (d["b_adx4"] > 34.0) & (d["b_c4"] > d["b_e20_4"])
    bp_dn = (d["b_adx4"] > 34.0) & (d["b_c4"] < d["b_e20_4"])
    su4 = (d["e20_4"] > d["e50_4"]) & (d["c4"] > d["e20_4"]) & (d["adx_4"] >= 26.0)
    sd4 = (d["e20_4"] < d["e50_4"]) & (d["c4"] < d["e20_4"]) & (d["adx_4"] >= 26.0)
    hi48, lo48 = d["high"].shift(1).rolling(48).max(), d["low"].shift(1).rolling(48).min()
    sh = atr_ok & (~bp_up) & (~su4) & (d["high"] > hi48) & (d["close"] < hi48) & (d["close"] <= d["open"]) & (uw >= 0.35) & (vr >= 1.15) & (d["rsi"] >= 54.0)
    lg = atr_ok & (~bp_dn) & (~sd4) & (d["low"] < lo48) & (d["close"] > lo48) & (d["close"] >= d["open"]) & (lw >= 0.35) & (vr >= 1.15) & (d["rsi"] <= 46.0)
    d["sig"] = np.where(lg, 1, np.where(sh, -1, 0))
    d["score"] = np.maximum(uw, lw).fillna(0.0) * vr.clip(upper=5.0)
    d["vr"] = vr
    return d


def get_fng():
    try:
        x = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10).json()["data"][0]
        return f"{x['value']}/100 ({x['value_classification']})"
    except Exception: return "н/д"


def get_funding(sym):
    for url, params, fn in [
        ("https://api.bybit.com/v5/market/tickers", {"category": "linear", "symbol": sym}, lambda j: f"{float(j['result']['list'][0]['fundingRate'])*100:+.4f}% (Bybit)"),
        ("https://fapi.binance.com/fapi/v1/premiumIndex", {"symbol": sym}, lambda j: f"{float(j['lastFundingRate'])*100:+.4f}%"),
    ]:
        try:
            r = requests.get(url, params=params, headers=HDR, timeout=8)
            if r.status_code == 200: return fn(r.json())
        except Exception: pass
    return "н/д"


def get_news():
    out, seen = [], set()
    for name, url in FEEDS:
        try:
            root = ET.fromstring(requests.get(url, headers=HDR, timeout=12).content)
            for it in root.findall(".//item")[:8]:
                t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", (it.findtext("title") or "").strip()))
                if t and t.lower()[:50] not in seen:
                    seen.add(t.lower()[:50]); out.append(f"[{name}] {t}")
        except Exception: pass
    return out[:10]


def call_gemini(prompt, json_mode=False):
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key: return None, None
    gws = ["https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent", "https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent"]
    for gw in gws:
        blocked = False
        for m in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
            cfg = {"temperature": 0.2, "maxOutputTokens": 500}
            if json_mode: cfg["responseMimeType"] = "application/json"
            try:
                r = requests.post(gw.format(m=m), headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}, timeout=30)
                if r.status_code == 400 and json_mode:
                    cfg.pop("responseMimeType", None)
                    r = requests.post(gw.format(m=m), headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}, timeout=30)
                if r.status_code in (401, 403): blocked = True; break
                if r.status_code != 200: continue
                txt = "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"] if not p.get("thought")).strip()
                if txt: return txt, m
            except Exception: pass
        if not blocked: break
    return None, None


def ai_veto(coin, side, px, rsi, vr, fng, fr, news):
    kws = KWS.get(coin, [coin[:-4].lower()])
    sel = ([h for h in news if any(k in h.lower() for k in kws)][:4] + [h for h in news if not any(k in h.lower() for k in kws)][:5])[:8]
    nb = "\n".join(f"- {h}" for h in sel) or "- Нет срочных новостей"
    pr = f"Ты риск-менеджер крипто-бота (48H SFP). Сигнал: {coin} {'LONG' if side==1 else 'SHORT'} по {px:.6g}, RSI {rsi:.1f}, Vol x{vr:.2f}, F&G: {fng}, Funding: {fr}.\nНовости:\n{nb}\nПо умолчанию APPROVE. Ставь VETO только при взломе, иске SEC/CFTC, экстренном макро-шоке ФРС/CPI или мощной новости против сделки. Верни JSON: {{\"decision\":\"APPROVE или VETO\",\"reason\":\"причина на русском до 110 символов\"}}"
    raw, mod = call_gemini(pr, True)
    if not raw: return "APPROVE", "Gemini офлайн — вход по чистой математике P4", "offline"
    try:
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        return ("VETO" if "VETO" in str(j.get("decision", "")).upper() else "APPROVE"), str(j.get("reason", "Спокойный фон"))[:150], mod
    except Exception: return "APPROVE", "Фон без угроз", mod


def load_state():
    base = {"init": False, "eq": INIT_EQ, "peak": INIT_EQ, "max_dd": 0.0, "day": None, "day_eq": INIT_EQ, "closs": 0, "pause": None, "ks": 0, "veto": 0, "last_ts": None, "last_rep": None, "pos": {}, "cd": {}, "trades": []}
    if STATE_FILE.exists():
        try: base.update(json.loads(STATE_FILE.read_text(encoding="utf-8")))
        except Exception: pass
    return base


def main():
    ev_name, now = os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch").lower(), datetime.now(timezone.utc)
    st = load_state()
    first = not st["init"]
    raw = {c: get_1h(c) for c in COINS}
    b4 = raw["BTCUSDT"].resample("4h", label="right", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    b4 = pd.DataFrame({"b_c4": b4["close"], "b_e20_4": b4["close"].ewm(span=20, adjust=False).mean(), "b_adx4": calc_adx(b4)})
    prep = {c: prep_p4(raw[c], b4) for c in COINS}
    lts = min(df.index[-1] for df in prep.values())
    liso = lts.isoformat()
    evs = []

    for coin in list(st["pos"].keys()):
        p = st["pos"][coin]
        for ts, r in prep[coin].loc[prep[coin].index > pd.Timestamp(p["chk"])].iterrows():
            hi, lo, atr, ex, rsn = float(r["high"]), float(r["low"]), float(r["atr"]), None, None
            if p["side"] == 1:
                if lo <= p["sl"]: ex, rsn = p["sl"] * (1 - SLIP), ("TRAIL/BE" if p["be"] else "SL")
                elif hi >= p["tp"]: ex, rsn = p["tp"] * (1 - SLIP), "TP"
                else:
                    p["pk"] = max(p["pk"], hi)
                    gr = (p["pk"] - p["en"]) / p["rd"]
                    if gr >= BE_R and not p["be"]:
                        p["sl"] = max(p["sl"], p["en"] + 0.2 * p["rd"]); p["be"] = True
                        evs.append(f"🛡 {coin[:-4]} LONG переведён в безубыток (SL {p['sl']:.6g})")
                    if gr >= TRAIL_R and np.isfinite(atr) and atr > 0: p["sl"] = max(p["sl"], p["pk"] - TRAIL_ATR * atr)
            else:
                if hi >= p["sl"]: ex, rsn = p["sl"] * (1 + SLIP), ("TRAIL/BE" if p["be"] else "SL")
                elif lo <= p["tp"]: ex, rsn = p["tp"] * (1 + SLIP), "TP"
                else:
                    p["pk"] = min(p["pk"], lo)
                    gr = (p["en"] - p["pk"]) / p["rd"]
                    if gr >= BE_R and not p["be"]:
                        p["sl"] = min(p["sl"], p["en"] - 0.2 * p["rd"]); p["be"] = True
                        evs.append(f"🛡 {coin[:-4]} SHORT переведён в безубыток (SL {p['sl']:.6g})")
                    if gr >= TRAIL_R and np.isfinite(atr) and atr > 0: p["sl"] = min(p["sl"], p["pk"] + TRAIL_ATR * atr)
            p["chk"] = ts.isoformat()
            if ex is not None:
                gross = (ex - p["en"]) * p["qty"] if p["side"] == 1 else (p["en"] - ex) * p["qty"]
                pnl = gross - p["fee"] - ex * p["qty"] * FEE
                st["eq"] += pnl
                st["trades"].append({"coin": coin, "side": p["side"], "pnl": round(pnl, 4), "rsn": rsn, "ts": ts.isoformat()})
                del st["pos"][coin]
                st["cd"][coin] = (ts + pd.Timedelta(hours=COOLDOWN_H)).isoformat()
                evs.append(f"{'🟢' if pnl>0 else '🔴'} ЗАКРЫТА {coin[:-4]} {'LONG' if p['side']==1 else 'SHORT'} ({rsn})\n• Вход {p['en']:.6g} -> Выход {ex:.6g} | Итог: ${pnl:+.2f} | Баланс: ${st['eq']:.2f}")
                if pnl < 0:
                    st["closs"] += 1
                    if st["closs"] >= KILL_LOSSES:
                        st["pause"] = (ts + pd.Timedelta(hours=KILL_PAUSE_H)).isoformat(); st["closs"] = 0; st["ks"] += 1
                        evs.append(f"⛔ KILL-SWITCH: {KILL_LOSSES} стопа подряд -> пауза {KILL_PAUSE_H}ч")
                else: st["closs"] = 0
                break

    unr = sum(((float(prep[c]["close"].iloc[-1]) - p["en"]) if p["side"] == 1 else (p["en"] - float(prep[c]["close"].iloc[-1]))) * p["qty"] for c, p in st["pos"].items())
    tot = max(st["eq"] + unr, 1.0)
    today = now.strftime("%Y-%m-%d")
    if st["day"] != today: st["day"], st["day_eq"] = today, tot
    st["peak"] = max(st["peak"], tot)
    dd = (st["peak"] - tot) / st["peak"] * 100.0
    st["max_dd"] = max(st["max_dd"], dd)
    pts = pd.Timestamp(st["pause"]) if st["pause"] else None
    if st["day_eq"] > 0 and (tot - st["day_eq"]) / st["day_eq"] <= KILL_DAILY_DD and (pts is None or lts >= pts):
        pts = lts + pd.Timedelta(hours=KILL_PAUSE_H); st["pause"] = pts.isoformat(); st["ks"] += 1
        evs.append(f"⛔ KILL-SWITCH: дневная просадка -> пауза {KILL_PAUSE_H}ч")

    news, fng = None, None
    if st["last_ts"] != liso and len(st["pos"]) < MAX_POS and (pts is None or lts >= pts):
        cands = []
        for c in COINS:
            if c in st["pos"] or (st["cd"].get(c) and lts < pd.Timestamp(st["cd"][c])): continue
            row = prep[c].iloc[-1]
            if int(row["sig"]) != 0 and np.isfinite(row["atr"]) and row["atr"] > 0:
                cands.append((float(row["score"]), c, int(row["sig"]), float(row["close"]), float(row["atr"]), float(row["rsi"]), float(row["vr"])))
        cands.sort(reverse=True)
        if cands:
            news, fng = get_news(), get_fng()
            risk = BASE_RISK * 0.5 if dd >= DD_BRAKE else BASE_RISK
            for _, c, side, cl, atr, rsi, vr in cands:
                if len(st["pos"]) >= MAX_POS: break
                fr = get_funding(c)
                dec, rsn, mod = ai_veto(c, side, cl, rsi, vr, fng, fr, news)
                dt = "LONG 🟢" if side == 1 else "SHORT 🔴"
                if dec == "VETO":
                    st["veto"] += 1; st["cd"][c] = (lts + pd.Timedelta(hours=4)).isoformat()
                    evs.append(f"✋ ВЕТО GEMINI ({mod}): {c[:-4]} {dt}\n• Причина: {rsn} | F&G: {fng} | Фандинг: {fr}")
                    continue
                en = cl * (1 + SLIP) if side == 1 else cl * (1 - SLIP)
                rd = SL_ATR * atr
                qty = min((st["eq"] * risk) / rd, (st["eq"] * MAX_LEV / MAX_POS) / en)
                sl, tp = (en - rd, en + TP_R * rd) if side == 1 else (en + rd, en - TP_R * rd)
                st["pos"][c] = {"side": side, "en": en, "qty": qty, "rd": rd, "sl": sl, "tp": tp, "pk": en, "be": False, "fee": en * qty * FEE, "chk": liso}
                evs.append(f"🚀 НОВАЯ СДЕЛКА (PAPER): {c[:-4]} {dt}\n• Вход: {en:.6g} | SL: {sl:.6g} | TP: {tp:.6g} | Риск: ${st['eq']*risk:.2f}\n• Gemini ({mod}): ✅ {rsn} | F&G: {fng}")

    st["last_ts"], st["init"] = liso, True
    if evs: send_tg("\n\n".join(evs))

    daily = now.hour >= 18 and st["last_rep"] != today
    if daily or first or (ev_name == "workflow_dispatch" and not evs):
        news = news if news is not None else get_news()
        fng = fng if fng is not None else get_fng()
        ntxt, mod = call_gemini("Выбери 3 главные крипто-новости и напиши каждую короткой строкой на русском с эмодзи. Без вступлений:\n" + "\n".join(news[:8]))
        if not ntxt: ntxt, mod = "\n".join(f"• {h}" for h in news[:3]) or "Нет новостей", "rss-only"
        w = [t["pnl"] for t in st["trades"] if t["pnl"] > 0]
        l = [t["pnl"] for t in st["trades"] if t["pnl"] <= 0]
        n = len(st["trades"])
        pf = (sum(w) / abs(sum(l))) if l else (99.9 if w else 0.0)
        pl = "\n".join(f"• {c[:-4]} {'LONG' if p['side']==1 else 'SHORT'}: ${(((float(prep[c]['close'].iloc[-1])-p['en']) if p['side']==1 else (p['en']-float(prep[c]['close'].iloc[-1])))*p['qty']):+.2f} (SL {p['sl']:.6g})" for c, p in st["pos"].items()) or "• Нет открытых позиций"
        hdr = "🚀 PAPER TRADING ЗАПУЩЕН 24/7!" if first else ("📊 ВЕЧЕРНИЙ ОТЧЁТ CRYPTO-BOT" if daily else "🔎 СТАТУС CRYPTO-BOT")
        send_tg(f"{hdr}\nСтратегия: Чемпион P4 (48H SFP, риск 1%) | 8 пар\nСвечи: {SRC_NAME}\nGemini AI: {'🟢 активен ('+mod+')' if mod!='rss-only' else '⚠️ проверь ключ'}\n\n💰 Вирт. счёт: ${tot:.2f} ({(tot-INIT_EQ)/INIT_EQ*100:+.2f}%)\n📉 Просадка тек/макс: -{dd:.2f}% / -{st['max_dd']:.2f}%\n📈 Сделок: {n} | WR: {(len(w)/n*100 if n else 0):.1f}% | PF: {pf:.2f}\n🛡 ВЕТО: {st['veto']} | Kill-Switch: {st['ks']}\n🌡 Страх/Жадность: {fng}\n\n📌 ПОЗИЦИИ:\n{pl}\n\n📰 КРИПТОНОВОСТИ:\n{ntxt}")
        if daily: st["last_rep"] = today

    STATE_FILE.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try: main()
    except Exception as e:
        send_tg(f"❌ Ошибка Paper-бота: {e}"); raise
