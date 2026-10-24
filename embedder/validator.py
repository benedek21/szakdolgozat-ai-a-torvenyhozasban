import os
import re
import json
import torch
import requests
from transformers import pipeline
from dotenv import load_dotenv

load_dotenv()
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = "qwen2.5:7b"

# NLI Model neve
NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

NLI_DEVICE = "cpu"

# lazy loading: csak az első groundedness híváskor töltödik be
_nli_pipeline = None

def get_nli_pipeline():
    global _nli_pipeline
    if _nli_pipeline is None:
        from transformers import pipeline
        if NLI_DEVICE == "cuda" and torch.cuda.is_available():
            device = 0
        else:
            device = -1
        print(f"NLI modell betöltése: {NLI_MODEL_NAME} (device={'cuda' if device == 0 else 'cpu'})")
        _nli_pipeline = pipeline(
            "zero-shot-classification",
            model = NLI_MODEL_NAME,
            device = device
        )
        print("NLI modell betöltve.")
    return _nli_pipeline

def ask_llm_json(prompt: str):
    # chain-of-thought és strukturált JSON kimenet kérése az LLM-től
    # hiba esetén None-t ad vissza
    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.0,
                    "seed": 42,
                    "top_k": 1,
                    "num_predict": 512,
                    "num_ctx": 8192
                }
            },
            # 300s: a J1 óta a bíró a teljes graphrag-kontextust kapja (~16k kar),
            # amit a qwen2.5:7b lassabban olvas be, mint a korábbi 1000 karaktert
            timeout=300
        )
        response.raise_for_status()
        result_text = response.json().get("response", "{}").strip()
        return json.loads(result_text)
    except json.JSONDecodeError as e:
        print(f"JSON parse hiba: {e}")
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

def score_groundedness_nli(context: str, answer: str) -> dict:
    # groundedness mérése lokális NLI modellel (mdBERTa)
    # azt vizsgálja, hogy a kontextus maga után vonja-e a választ
    # zero-shot-classification: a modell entailment/neutral/contradiction címkéket ad
    try:
        nli = get_nli_pipeline()
        candidate_labels = ["entailment", "neutral", "contradiction"]
        # az mDeBERTa 512 token hard limitje miatt a teljes graphrag-kontextus (~16800 kar)
        # nem fér be: a tokenizer levágja. 2500 kar a seedet + az első szomszédot fedi
        sequence = f"{context[:2500]} [SEP] {answer[:500]}"

        result = nli(sequence, candidate_labels= candidate_labels)

        # a scores lista a candidate_labels sorrendjében adja vissza a valószínűségeket
        score_dict = dict(zip(result["labels"], result["scores"]))

        entailment_score = score_dict.get("entailment", 0.0)
        contradiction_score = score_dict.get("contradiction", 0.0)
        neutral_score = score_dict.get("neutral", 0.0)

        # entailment: a válasz a kontextusból következik -> magas pontszám
        # contradiction: a válasz ellentmond a kontextusnak -> alacsony pontszám
        # neutral: a válasz nem következik egyértelműen a kontextusból, de nem is ellentmond -> alacsony pontszám
        final_score = entailment_score - (contradiction_score * 0.8) - (neutral_score * 0.3)
        return round(max(0.0, min(1.0, final_score)), 2)
    
    except Exception as e:
        print(f"NLI hiba: {e}")
        return None
    
def validate(query: str, context: str, answer: str) -> dict:
    # a három pontszám bármelyike lehet None, ha az adott mérő hibázott
    return {
        "context_relevance": score_context_relevance(query, context),
        "groundedness": score_groundedness_nli(context, answer),
        "answer_relevance": score_answer_relevance(query, answer)
    }