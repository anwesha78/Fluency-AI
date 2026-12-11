"""LLM-based disfluency removal through Groq (OpenAI-compatible chat API).

The key is read from GROQ_API_KEY in the environment or the repo's .env (which
is git-ignored); it is never logged. Responses are cached on disk by a hash of
(model, prompt, text) so evaluations are reproducible and cheap to re-run.

Two safety measures, because an LLM may paraphrase or "fix" grammar:
  * the prompt asks for deletions only and returns JSON;
  * project_to_source() aligns the output back onto the source words and keeps
    only words that were really said ("deletion-only projection"). The raw and
    projected outputs are both scored, and inserted words are counted.
"""

import difflib
import hashlib
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "llm_cache"
API = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = os.environ.get("FLUENCY_LLM_MODEL", "llama-3.3-70b-versatile")

SYSTEM = """You clean verbatim transcripts of people who stutter.
Remove ONLY disfluencies: filler sounds (um, uh, er, ah), repeated sounds or part-words
(e.g. "b- b- but" -> "but"), repeated words or phrases ("I I I want" -> "I want",
"I think I think" -> "I think"), and prolongation spellings ("sssso" -> "so").
Never paraphrase, reorder, add words, correct grammar, change names or numbers, or
summarise. Keep every word that carries meaning. If unsure, keep the word.
Reply with JSON only: {"corrected": "<text>"}"""


def api_key():
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GROQ_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None


def _hint_text(words, threshold):
    flagged = [f'"{w["text"]}" ({max((k for k in w["p"] if k != "NoStutteredWords"), key=w["p"].get)})'
               for w in words if w.get("p_dis", 0) >= threshold]
    if not flagged:
        return ""
    return ("\nAn acoustic stutter detector flagged these words as inside disfluent audio "
            "(coarse, about 1 s resolution; use as a hint only): " + ", ".join(flagged[:40]))


def llm_correct(words, model=DEFAULT_MODEL, hints=False, threshold=0.5, retries=4):
    text = " ".join(w["text"] for w in words)
    user = f"Transcript:\n{text}" + (_hint_text(words, threshold) if hints else "")
    key_hash = hashlib.sha256(json.dumps([model, SYSTEM, user]).encode()).hexdigest()[:24]
    cache = CACHE / f"{key_hash}.json"
    if cache.exists():
        out = json.loads(cache.read_text())
    else:
        import requests

        key = api_key()
        if not key:
            raise RuntimeError("GROQ_API_KEY not set (environment or .env)")
        body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
        for attempt in range(retries):
            t0 = time.time()
            r = requests.post(API, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("retry-after", 2 ** attempt * 5)))
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            try:
                corrected = json.loads(content)["corrected"]
            except (json.JSONDecodeError, KeyError):
                corrected = content.strip()
            out = {"corrected": corrected, "latency_s": round(time.time() - t0, 3), "model": model}
            break
        else:
            raise RuntimeError(f"Groq failed after {retries} attempts: {r.status_code}")
        CACHE.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
    proj = project_to_source(words, out["corrected"])
    return {**out, **proj}


def _n(t):
    return re.sub(r"[^\w']", "", t.lower())


def project_to_source(words, corrected):
    """Keep the source words the LLM kept; count words it invented."""
    src = [_n(w["text"]) for w in words]
    out = [_n(t) for t in corrected.split() if _n(t)]
    sm = difflib.SequenceMatcher(a=src, b=out, autojunk=False)
    keep, inserted = [], 0
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            keep += range(a0, a1)
        elif op in ("insert", "replace"):
            inserted += b1 - b0
    from fluency.correct import detokenize

    return {"keep": keep, "inserted_words": inserted,
            "text_projected": detokenize([words[i]["text"] for i in keep])}
