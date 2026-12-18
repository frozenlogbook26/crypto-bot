import os, requests
import paper_bot as pb

LAST_ERR = "нет ответа"


def pick_models(key):
    bad = ("tts", "image", "audio", "live", "native", "robotics", "custom", "embedding")
    out = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", headers={"x-goog-api-key": key}, timeout=15)
        if r.status_code == 200:
            cands = []
            for m in r.json().get("models", []):
                n = m.get("name", "").replace("models/", "")
                lo = n.lower()
                if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in lo and not any(x in lo for x in bad):
                    sc = 100 if "3.8" in lo else 95 if "3.6" in lo else 90 if "3.5-flash-lite" in lo else 85 if "3.1" in lo else 80 if "2.5" in lo else 60
                    if "preview" in lo or "exp" in lo: sc -= 15
                    cands.append((sc, n))
            out = [n for _, n in sorted(cands, reverse=True)]
    except Exception:
        pass
    for fb in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash"):
        if fb not in out: out.append(fb)
    return out[:6]


def fixed_gemini(prompt, json_mode=False):
    global LAST_ERR
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        LAST_ERR = "пустой GEMINI_API_KEY"
        return None, None
    models = pick_models(key)
    gws = [
        "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
        "https://aiplatform.googleapis.com/v1beta1/publishers/google/models/{m}:generateContent",
    ]
    for gw in gws:
        blocked = False
        for m in models:
            cfg = {"maxOutputTokens": 2048}
            if json_mode: cfg["responseMimeType"] = "application/json"
            try:
                r = requests.post(gw.format(m=m), headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}, timeout=35)
                if r.status_code == 400 and json_mode:
                    cfg.pop("responseMimeType", None)
                    r = requests.post(gw.format(m=m), headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}, timeout=35)
                if r.status_code in (401, 403):
                    LAST_ERR = f"HTTP {r.status_code}"
                    print(f"[AI] {m} {LAST_ERR}: {r.text[:180]}", flush=True)
                    blocked = True; break
                if r.status_code != 200:
                    LAST_ERR = f"{m} HTTP {r.status_code}"
                    print(f"[AI] {LAST_ERR}: {r.text[:180]}", flush=True)
                    continue
                parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                if txt:
                    return txt, m
                LAST_ERR = f"{m} пустой ответ"
            except Exception as e:
                LAST_ERR = str(e)[:60]
        if not blocked: break
    return None, None


_orig_tg = pb.send_tg
pb.send_tg = lambda txt: _orig_tg(txt.replace("⚠️ проверь ключ", f"⚠️ проверь ключ ({LAST_ERR})"))
pb.call_gemini = fixed_gemini

if __name__ == "__main__":
    try:
        pb.main()
    except Exception as e:
        pb.send_tg(f"❌ Ошибка Paper-бота: {e}")
        raise
