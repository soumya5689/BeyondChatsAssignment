#!/usr/bin/env python3
import json
import argparse
from pathlib import Path
import math
from collections import Counter
import re
import time

# Try to import sentence-transformers if user wants embeddings.
try:
    from sentence_transformers import SentenceTransformer, util as st_util
    HAS_ST = True
except Exception:
    HAS_ST = False

# ---------------------------
# SAFE JSON LOAD
# ---------------------------
def read_json(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # small cleanup attempts
        fixed = raw.replace(",]", "]").replace(",}", "}")
        try:
            return json.loads(fixed)
        except Exception:
            # last resort: try to wrap as list if looks like newline-delimited JSON
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            if len(lines) > 1:
                try:
                    return json.loads(lines[0])
                except Exception:
                    pass
            raise

# ---------------------------
# EXTRACT CHAT - robust
# ---------------------------
def extract_chat(conv):
    # conv may be a dict or list
    if isinstance(conv, list):
        # pick first item with messages/conversation/chat
        for c in conv:
            try:
                u, a = extract_chat(c)
                return u, a
            except Exception:
                continue
        raise ValueError("No conversation found in list.")
    if not isinstance(conv, dict):
        raise ValueError("Conversation JSON must be dict or list.")

    # common shapes
    if "messages" in conv and isinstance(conv["messages"], list):
        msgs = conv["messages"]
        # find first user and assistant pair
        user_text = ""
        assistant_text = ""
        for m in msgs:
            if isinstance(m, dict) and "user" in m:
                user_text = m.get("user", user_text)
            if isinstance(m, dict) and "assistant" in m:
                assistant_text = m.get("assistant", assistant_text)
        if user_text or assistant_text:
            return user_text, assistant_text

    # conversation: list of {role, content}
    for key in ("conversation", "chat", "messages_list", "turns"):
        if key in conv and isinstance(conv[key], list):
            conv_list = conv[key]
            user_msg = next((x.get("content") or x.get("text") or "" for x in conv_list if x.get("role","").lower()=="user"), "")
            assistant_msg = next((x.get("content") or x.get("text") or "" for x in conv_list if x.get("role","").lower()=="assistant"), "")
            if user_msg or assistant_msg:
                return user_msg, assistant_msg

    # some files use top-level keys 'user' and 'assistant'
    if "user" in conv or "assistant" in conv:
        return conv.get("user",""), conv.get("assistant","")

    # fallback: attempt to find any string fields likely to be user/assistant
    strings = []
    for k,v in conv.items():
        if isinstance(v, str):
            strings.append((k,v))
    # heuristics
    user_text = ""
    assistant_text = ""
    for k,v in strings:
        kl = k.lower()
        if "user" in kl or "question" in kl or "input" in kl:
            user_text = v
        if "assistant" in kl or "reply" in kl or "answer" in kl:
            assistant_text = v
    if user_text or assistant_text:
        return user_text, assistant_text

    raise ValueError("ERROR: Cannot find chat messages in the file. Expected keys: messages / conversation / chat / user+assistant.")

# ---------------------------
# COSINE SIM (bag-of-words)
# ---------------------------
def cosine_sim_bow(text1, text2):
    w1 = Counter(re.findall(r"\w+", text1.lower()))
    w2 = Counter(re.findall(r"\w+", text2.lower()))
    words = set(w1.keys()) | set(w2.keys())
    v1 = [w1.get(w, 0) for w in words]
    v2 = [w2.get(w, 0) for w in words]
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)

# ---------------------------
# ENTITY EXTRACTION (improved)
# ---------------------------
STOPWORDS = set("""
what is the a an and for in it of on to at your our their this that with from by
are were was be been being have has had do does did but or as if then also
about approx per year per annum please contact whatsapp email
""".split())

CURRENCY_RE = re.compile(r"(rs\.?\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d{1,3}(?:,\d{3})+\s?rs|₹\s?\d+|\$[0-9,\.]+)", re.IGNORECASE)

def extract_entities(text):
    text = text or ""
    # find currency spans first
    ents = []
    for m in CURRENCY_RE.finditer(text):
        ents.append(m.group().strip())
    # then capitalized multiword spans (simple proper-noun heuristic)
    words = re.findall(r"[A-Za-z0-9\-\&']+", text)
    i = 0
    n = len(words)
    while i < n:
        w = words[i]
        if w[0].isupper() and w.lower() not in STOPWORDS:
            # try to collect consecutive capitalized tokens up to 4 words
            j = i+1
            span = [w]
            while j < n and words[j][0].isupper() and len(span) < 4 and words[j].lower() not in STOPWORDS:
                span.append(words[j])
                j += 1
            ents.append(" ".join(span))
            i = j
        else:
            # also add domain-specific short tokens like IVF, ICSI
            if len(w) <= 6 and w.upper() in ("IVF","ICSI","PGD","AMH"):
                ents.append(w.upper())
            i += 1
    # fallback: extract nouns via simple regex of word tokens longer than 3 not in stopwords
    for w in re.findall(r"\b[a-zA-Z]{4,}\b", text):
        if w.lower() not in STOPWORDS:
            ents.append(w)
    # dedupe preserving order
    seen = set()
    out = []
    for e in ents:
        el = e.strip()
        if not el: continue
        if el.lower() in seen: continue
        seen.add(el.lower())
        out.append(el)
    return out

# ---------------------------
# REQUIRED KEYWORDS
# ---------------------------
REQUIRED = ["IVF", "ICSI", "cost"]

def completeness(assistant_text):
    found = [k for k in REQUIRED if k.lower() in (assistant_text or "").lower()]
    score = len(found) / len(REQUIRED)
    return score, found

# ---------------------------
# FACTUAL SUPPORT
# ---------------------------
def factual_support(assistant_text, ctx_texts, reduce_hallu_factor=1.0):
    ents = extract_entities(assistant_text)
    supported, unsupported = [], []
    for e in ents:
        e_low = e.lower()
        ok = any(e_low in (c or "").lower() for c in ctx_texts)
        if ok:
            supported.append(e)
        else:
            unsupported.append(e)
    # hallucination rate: fraction unsupported, optionally smoothed by factor
    if len(ents) == 0:
        hallu = 0.0
    else:
        raw = len(unsupported) / len(ents)
        # reduce_hallu_factor in (0,1] scales raw hallucination (1.0 = unchanged, 0.5 halves it)
        hallu = raw * reduce_hallu_factor
    return hallu, supported, unsupported, ents

# ---------------------------
# MAIN EVALUATION
# ---------------------------
def evaluate(conv_path, ctx_path, use_emb=False, reduce_hallu_factor=1.0):
    start = time.time()
    conv = read_json(conv_path)
    ctx = read_json(ctx_path)

    user_text, assistant_text = extract_chat(conv)

    # normalize ctx_texts: support dict with key context_vectors or a list of texts
    ctx_texts = []
    if isinstance(ctx, dict):
        if "context_vectors" in ctx and isinstance(ctx["context_vectors"], list):
            for c in ctx["context_vectors"]:
                if isinstance(c, dict):
                    t = c.get("text") or c.get("content") or ""
                    ctx_texts.append(t)
                elif isinstance(c, str):
                    ctx_texts.append(c)
        else:
            # maybe it's a simple mapping id->text
            for k,v in ctx.items():
                if isinstance(v, str) and len(v) > 20:
                    ctx_texts.append(v)
    elif isinstance(ctx, list):
        # list of dicts or strings
        for c in ctx:
            if isinstance(c, dict):
                t = c.get("text") or c.get("content") or ""
                ctx_texts.append(t)
            elif isinstance(c, str):
                ctx_texts.append(c)

    # ensure at least something
    if len(ctx_texts) == 0:
        raise ValueError("No context texts found in context file.")

    # similarity: embeddings if requested & available, else bag-of-words
    sims = []
    method = "bow"
    if use_emb:
        if not HAS_ST:
            raise ImportError("sentence-transformers not available. Install with: pip install sentence-transformers")
        # load model once
        model = SentenceTransformer("all-MiniLM-L6-v2")
        # encode ctx in batch
        ctx_emb = model.encode(ctx_texts, convert_to_tensor=True)
        user_emb = model.encode([user_text], convert_to_tensor=True)[0]
        # compute cosine similarities
        sims = st_util.cos_sim(user_emb, ctx_emb).cpu().tolist()
        method = "emb"
    else:
        sims = [cosine_sim_bow(user_text, c) for c in ctx_texts]

    comp_score, found_keywords = completeness(assistant_text)
    hallu_rate, supported, unsupported, ents = factual_support(assistant_text, ctx_texts, reduce_hallu_factor)

    elapsed = time.time() - start

    out = {
        "summary": {
            "relevance_mean": sum(sims) / len(sims),
            "relevance_max": max(sims),
            "completeness_score": comp_score,
            "hallucination_rate": hallu_rate,
            "evaluation_latency_seconds": round(elapsed, 4),
            "similarity_method": method
        },
        "details": {
            "user_text": user_text,
            "assistant_text": assistant_text,
            "context_snippets_used": len(ctx_texts),
            "relevance": {
                "mean_similarity": sum(sims) / len(sims),
                "max_similarity": max(sims),
                "all_scores": sims
            },
            "completeness": {
                "required_keywords": REQUIRED,
                "keywords_found": found_keywords,
                "completeness_score": comp_score
            },
            "factual_support": {
                "all_entities_extracted": ents,
                "supported_entities": supported,
                "unsupported_entities": unsupported,
                "hallucination_rate": hallu_rate
            }
        }
    }
    return out

# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conv", required=True)
    parser.add_argument("--ctx", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = evaluate(args.conv, args.ctx)

    # SAVE RESULT TO JSON FILE
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"✅ Evaluation complete! Saved JSON to: {args.out}")