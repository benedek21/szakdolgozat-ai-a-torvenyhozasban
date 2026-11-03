import os
import re
import json
import time
import torch
from contextlib import contextmanager
import requests
from dotenv import load_dotenv

load_dotenv()
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5:7b")    # bíró; cseréje előtt bírók összevetése kell (munkanapló)

# NLI Model neve
NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

# az NLI a GPU-n fut, de csak üres Ollamánál (6 GB VRAM): a nli_session előbb kiüríti az Ollamát, utána a
# GPU-t felszabadítja; NLI_DEVICE=cpu kényszeríti a CPU-t (egy gráfos rekord így percekig tart)
NLI_DEVICE = os.getenv("NLI_DEVICE", "cuda")
OLLAMA_UNLOAD_TIMEOUT_S = 30
JUDGE_NUM_PREDICT = 512
JUDGE_NUM_CTX_MIN = 8192
JUDGE_NUM_CTX_MAX = 16384
JUDGE_CHARS_PER_TOKEN = 1.9

# groundedness: NLI-párok, premissza = kontextus-ablak, hipotézis = a válasz egy mondata (SummaC-ZS-szerű)
# az mDeBERTa 512 tokenje a [CLS] p [SEP] h [SEP] párra vonatkozik; a paraméterek előre rögzítve (2026-11-03)
NLI_MAX_TOKENS = 512
NLI_HYP_TOKENS = 128        # egy válaszmondat ennél hosszabb része levágódik
NLI_WINDOW_TOKENS = NLI_MAX_TOKENS - NLI_HYP_TOKENS - 3
NLI_STRIDE = NLI_WINDOW_TOKENS // 2
NLI_MIN_SENTENCE_CHARS = 20
NLI_BATCH = 16
GROUNDEDNESS_METHOD = f"nli-window-v1 (ablak {NLI_WINDOW_TOKENS} tok, lépés {NLI_STRIDE}, mondatonként max, átlag)"
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÖŐÚÜŰ\"„(])")

# lazy loading: csak az első groundedness híváskor töltődik be, CPU-ra; a GPU-ra a nli_session viszi
_nli = None
_nli_active = False

def nli_device() -> str:
    return "cuda" if NLI_DEVICE == "cuda" and torch.cuda.is_available() else "cpu"

def get_nli():
    global _nli
    if _nli is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        print(f"NLI modell betöltése: {NLI_MODEL_NAME}")
        tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).eval()
        labels = {v.lower(): k for k, v in model.config.id2label.items()}
        _nli = (tok, model, labels)
        print("NLI modell betöltve.")
    return _nli

def ollama_unload():
    # minden betöltött Ollama-modell azonnali kiürítése (keep_alive 0), majd várakozás, amíg a VRAM felszabadul
    names = [m["name"] for m in requests.get(f"{OLLAMA_HOST}/api/ps", timeout=10).json().get("models", [])]
    if not names:
        return names
    for name in names:
        requests.post(f"{OLLAMA_HOST}/api/generate", json={"model": name, "keep_alive": 0}, timeout=60)
    deadline = time.time() + OLLAMA_UNLOAD_TIMEOUT_S
    while time.time() < deadline:
        if not requests.get(f"{OLLAMA_HOST}/api/ps", timeout=10).json().get("models"):
            return names
        time.sleep(0.5)
    raise RuntimeError(f"az Ollama {OLLAMA_UNLOAD_TIMEOUT_S} s alatt sem ürült ki: {names}")

@contextmanager
def nli_session():
    # az NLI-modell a blokk idejére a GPU-n (előtte az Ollama kiürül), utána vissza a CPU-ra, a VRAM felszabadul
    global _nli_active
    if _nli_active:
        yield
        return
    model = get_nli()[1]
    device = nli_device()
    if device == "cuda":
        unloaded = ollama_unload()
        if unloaded:
            print(f"Ollama kiürítve az NLI előtt: {', '.join(unloaded)}")
    model.to(device)
    _nli_active = True
    try:
        yield
    finally:
        _nli_active = False
        model.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()

def _judge_num_ctx(prompt: str):
    needed = int(len(prompt) / JUDGE_CHARS_PER_TOKEN) + JUDGE_NUM_PREDICT + 256
    if needed > JUDGE_NUM_CTX_MAX:
        return None
    return max(JUDGE_NUM_CTX_MIN, needed)

_judge_caps = None

def _judge_thinks():
    # gondolkodó bírónál (qwen3.x) a gondolkodást kikapcsoljuk: a JSON-formátummal együtt lassú és csonkol;
    # a nem gondolkodó modellnek (qwen2.5) a think kulcs nem megy el, így a kérés változatlan
    global _judge_caps
    if _judge_caps is None:
        try:
            r = requests.post(f"{OLLAMA_HOST}/api/show", json={"model": LLM_MODEL}, timeout=30)
            _judge_caps = r.json().get("capabilities") or []
        except (requests.RequestException, ValueError):
            _judge_caps = []
    return "thinking" in _judge_caps

def ask_llm_json(prompt: str):
    # chain-of-thought és strukturált JSON kimenet kérése az LLM-től
    # hiba esetén None-t ad vissza
    num_ctx = _judge_num_ctx(prompt)
    if num_ctx is None:
        print(f"Hiba: a prompt tul hosszu a birohoz ({len(prompt)} kar, "
              f"max num_ctx {JUDGE_NUM_CTX_MAX})")
        return None
    body = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "top_k": 1,
            "num_predict": JUDGE_NUM_PREDICT,
            "num_ctx": num_ctx
        }
    }
    if _judge_thinks():
        body["think"] = False
    try:
        response = requests.post(f"{OLLAMA_HOST}/api/generate", json=body, timeout=300)
        response.raise_for_status()
        data = response.json()
        result_text = (data.get("response") or "{}").strip()
        try:
            return json.loads(result_text)
        except json.JSONDecodeError as e:
            print(f"JSON parse hiba: {e} (prompt {len(prompt)} kar, num_ctx {num_ctx}, "
                  f"beolvasott token {data.get('prompt_eval_count')})")
            return None
    except Exception as e:
        print(f"Hiba: {e}")
        return None

def score_context_relevance(query: str, context: str):
    # context relevance mérése chain-of-thought segítségével
    # az llm először végiggondolja a relevanciát, majd pontszámot ad
    # visszatérés: float [0,1], vagy None, ha a bíró modell hibázott
    prompt = f"""Értékeld, hogy a megadott forrásszöveg mennyire releváns a kérdés megválaszolásához.
Gondold végig lépésről lépésre (Chain-of-Thought), majd adj egy pontszámot 0.0 és 1.0 között.
0.0 = teljesen irreleváns, 1.0 = teljesen releváns.
A válaszod SZIGORÚAN egy JSON objektum legyen, a következő kulcsokkal:
- "reasoning": string, a lépésről lépésre való indoklásod
- "score": float, a végső pontszám 0.0 és 1.0 között
 
Kérdés: {query}
 
Szöveg: {context}
"""
    result = ask_llm_json(prompt)
    if result is None or "score" not in result:
        return None
    try:
        score = float(result["score"])
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(1.0, score)), 2)

def score_answer_relevance(query: str, answer: str):
    # answer relevance mérése chain-of-thought segítségével
    # az llm először végiggondolja hogy a válasz megválaszolja-e a kérdést, majd pontszámot ad
    # visszatérés: float [0,1], vagy None, ha a bíró modell hibázott
    prompt = f"""Értékeld, hogy a megadott válasz mennyire pontosan és relevánsan válaszolja meg a feltett kérdést.
Gondold végig lépésről lépésre (Chain-of-Thought), majd adj egy pontszámot 0.0 és 1.0 között.
0.0 = egyáltalán nem válaszolja meg, 1.0 = tökéletesen megválaszolja.
A válaszod SZIGORÚAN egy JSON objektum legyen, a következő kulcsokkal:
- "reasoning": string, a lépésről lépésre való indoklásod
- "score": float, a végső pontszám 0.0 és 1.0 között
 
Kérdés: {query}
 
Válasz: {answer[:4000]}
"""
    result = ask_llm_json(prompt)
    if result is None or "score" not in result:
        return None
    try:
        score = float(result["score"])
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(1.0, score)), 2)

def answer_sentences(answer: str) -> list:
    # a túl rövid darab (felsorolásjel, „Igen.”) nem állítás; ha semmi nem marad, a teljes válasz egy hipotézis
    parts = [s.strip() for s in _SENTENCE_RE.split(answer.strip())]
    sents = [s for s in parts if len(s) >= NLI_MIN_SENTENCE_CHARS]
    return sents or ([answer.strip()] if answer.strip() else [])

def context_windows(context: str, tok) -> list:
    # átfedő tokenablakok a teljes kontextuson, így a vége is premissza lehet (nem csak az első 512 token)
    ids = tok(context, add_special_tokens=False)["input_ids"]
    starts = range(0, max(1, len(ids) - NLI_WINDOW_TOKENS + NLI_STRIDE), NLI_STRIDE)
    return [tok.decode(ids[s:s + NLI_WINDOW_TOKENS]) for s in starts]

def score_groundedness_nli(context: str, answer: str):
    # groundedness mérése lokális NLI modellel (mDeBERTa, entailment/neutral/contradiction)
    # minden válaszmondatra: max a kontextus-ablakokon át; a végső pont a mondatok átlaga
    # mondatpontszám: entailment - 0,8 * contradiction - 0,3 * neutral, [0,1]-re vágva
    # nli_session nélkül hívva maga nyit egyet (kiüríti az Ollamát); sok rekordnál a hívó nyissa egyszer
    try:
        tok, model, labels = get_nli()
        sents = answer_sentences(answer)
        if not sents or not context.strip():
            return None
        windows = context_windows(context, tok)
        hyps = [tok.decode(tok(s, add_special_tokens=False)["input_ids"][:NLI_HYP_TOKENS]) for s in sents]
        pairs = [(w, h) for h in hyps for w in windows]
        probs = []
        with nli_session(), torch.no_grad():
            device = next(model.parameters()).device
            for i in range(0, len(pairs), NLI_BATCH):
                batch = pairs[i:i + NLI_BATCH]
                enc = tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first", max_length=NLI_MAX_TOKENS,
                          padding=True, return_tensors="pt").to(device)
                probs.extend(torch.softmax(model(**enc).logits, dim=-1).tolist())
        e, n, c = labels["entailment"], labels["neutral"], labels["contradiction"]
        pair_scores = [max(0.0, min(1.0, p[e] - 0.8 * p[c] - 0.3 * p[n])) for p in probs]
        k = len(windows)
        sent_scores = [max(pair_scores[j * k:(j + 1) * k]) for j in range(len(sents))]
        return round(sum(sent_scores) / len(sent_scores), 2)

    except Exception as e:
        print(f"NLI hiba: {e}")
        return None
    
def validate(query: str, context: str, answer: str) -> dict:
    # a három pontszám bármelyike lehet None, ha az adott mérő hibázott
    # sorrend: előbb a két LLM-bírós pont, utána az NLI (az kiüríti az Ollamát, a bírót ne kelljen újratölteni)
    context_relevance = score_context_relevance(query, context)
    answer_relevance = score_answer_relevance(query, answer)
    return {
        "context_relevance": context_relevance,
        "groundedness": score_groundedness_nli(context, answer),
        "answer_relevance": answer_relevance
    }