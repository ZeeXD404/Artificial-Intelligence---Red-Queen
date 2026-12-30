#!/usr/bin/env python3
"""
Builds clean, zero-leakage Indonesian Fluency + Slang/Gaul + KBBI + Brain-Inspired <think> Reasoning corpus
for Red Queen v4.1 / v5 training.

Principles:
- NO canned/hardcoded response templates or fake heuristics.
- Pure real Indonesian data: casual/gaul multi-turn chat, KBBI dictionary definitions,
  kata baku/tidak baku, kamus_alay social contexts, IndoNLU emotion/sentiment discourse,
  FacQA Indonesian reading comprehension, Indonesian Wikipedia (logic/psychology/culture/tech),
  interleaved with real <think> reasoning chains & <idk> abstention (CLS replay).
- Strictly disjoint train / val splits with SHA-1 deduplication.
"""

import csv
import glob
import hashlib
import html
import json
import os
import random
import re

random.seed(20261230)

OUT_DIR = "data/v5_id"
os.makedirs(OUT_DIR, exist_ok=True)


def clean_ws(s: str) -> str:
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_tags(s: str) -> str:
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    return clean_ws(s)


def has_excessive_junk(s: str) -> bool:
    if not s or len(s) < 6:
        return True
    if "```" in s or "http://" in s or "https://" in s or "www." in s:
        return True
    # Filter overly symbol-dense code snippets
    sym = sum(1 for c in s if c in "{}[]<>|\\~^`")
    if sym > max(4, int(len(s) * 0.08)):
        return True
    # Filter extreme repetition
    if re.search(r"(.)\1{5,}", s):
        return True
    # Filter Twitter political flamewars & toxic insults so chat tone stays natural & helpful
    low = s.lower()
    if any(t in low for t in ["cebong", "kampret", "kadrun", "bangsat", "anjing", "kontol", "memek", "ngentot", "babi ", "goblok", "tolol", "pki ", "fitnah", "adu domba"]):
        return True
    return False


def format_chat(usr: str, bot: str, mem: str = "") -> str:
    usr = clean_ws(usr)
    bot = clean_ws(bot)
    mem = clean_ws(mem)
    return f"<mem> {mem} </mem> <usr> {usr} <bot> {bot} <eos>"


def load_lorth_chat(path: str):
    """Natural Indonesian casual/gaul multi-turn chat."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            conv = obj.get("conversations", [])
            hist = []
            for i in range(0, len(conv) - 1, 2):
                u = conv[i]
                a = conv[i + 1]
                if u.get("role") != "user" or a.get("role") != "assistant":
                    continue
                ut = clean_ws(u.get("content", ""))
                at = clean_ws(a.get("content", ""))
                if not ut or not at or len(at) > 420 or len(ut) > 260:
                    continue
                # Include immediate previous turn in <mem> for multi-turn grounding (no prompt leak!)
                mem = " | ".join(hist[-2:]) if hist else ""
                if len(mem) > 180:
                    mem = mem[-180:]
                rows.append(format_chat(ut, at, mem))
                hist.append(f"U: {ut[:90]}")
                hist.append(f"B: {at[:90]}")
    return rows


def load_alpaca_id(path: str, max_items: int = 24000):
    """Real Indonesian GPT-4 translated instructions & explanations (filtered for concise fluency)."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    random.shuffle(data)
    for obj in data:
        conv = obj.get("conversations", [])
        if len(conv) < 2:
            continue
        u = clean_ws(conv[0].get("value", ""))
        a = clean_ws(conv[1].get("value", ""))
        if not u or not a:
            continue
        if len(u) > 240 or len(a) > 380 or len(a) < 12:
            continue
        if has_excessive_junk(u) or has_excessive_junk(a):
            continue
        # Skip raw coding prompts to focus capacity on pure Indonesian language & reasoning
        low = u.lower()
        if any(k in low for k in ["python", "javascript", "java ", "html", "css", "sql ", "c++", "fungsi untuk mengurutkan", "regex", "array", "json"]):
            continue
        rows.append(format_chat(u, a, ""))
        if len(rows) >= max_items:
            break
    return rows


def load_kbbi_defs(path: str, max_items: int = 8500):
    """Clean KBBI definitions taught as natural lexical prose (<doc> [ID | KBBI] </hdr> ...)."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            w = clean_ws(r.get("word", "")).strip("- ")
            arti = strip_tags(r.get("arti", ""))
            if not w or not arti or len(w) > 26 or " " in w:
                continue
            if len(arti) < 18 or len(arti) > 260:
                continue
            # Prefer common root entries (avoid obscure archaic markers)
            if any(m in arti for m in [" ark ", " kl ", " cakark "]):
                continue
            # Remove leading headword duplicate numeric markers cleanly
            arti = re.sub(r"^\d+\s*", "", arti)
            rows.append(f"<doc> [ID | KBBI | {w}] </hdr> {arti} <eos>")
    random.shuffle(rows)
    return rows[:max_items]


def load_baku_pairs(path: str):
    """Standard vs non-standard Indonesian word mappings from KBBI companion CSV."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("salah;"):
                continue
            parts = line.split(";")
            if len(parts) < 2:
                continue
            salah = clean_ws(parts[0])
            benar = clean_ws(parts[1])
            if not salah or not benar or salah == benar:
                continue
            rows.append(f"<doc> [ID | Baku] </hdr> bentuk tidak baku: {salah}; bentuk baku: {benar}. <eos>")
    return rows


def load_kamus_alay(path: str, max_pairs: int = 5500, max_ctx: int = 4500):
    """Real Indonesian slang/alay pairs & social contexts from nasalsabila/kamus-alay."""
    pairs = []
    ctxs = []
    seen_ctx = set()
    if not os.path.exists(path):
        return pairs, ctxs
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sl = clean_ws(r.get("slang", ""))
            fm = clean_ws(r.get("formal", ""))
            ctx = clean_ws(r.get("context", ""))
            cat = clean_ws(r.get("category1", ""))
            if sl and fm and sl != fm and len(sl) <= 22 and len(fm) <= 26:
                if not re.search(r"[^a-zA-Z0-9\s\-']", sl):
                    pairs.append(f"<doc> [ID | Gaul | {cat or 'slang'}] </hdr> {sl} -> {fm} <eos>")
            if ctx and 25 <= len(ctx) <= 240 and not has_excessive_junk(ctx):
                # Strip noisy @mentions & hashtags only if leading/trailing clutter
                c_clean = re.sub(r"@\w+", "", ctx)
                c_clean = clean_ws(c_clean)
                if 20 <= len(c_clean) <= 220 and c_clean not in seen_ctx:
                    seen_ctx.add(c_clean)
                    ctxs.append(f"<doc> [ID | Santai] </hdr> {c_clean} <eos>")
    random.shuffle(pairs)
    random.shuffle(ctxs)
    return pairs[:max_pairs], ctxs[:max_ctx]


def load_facqa(path: str):
    """Indonesian reading comprehension QA (real newspaper passages, pure neural copying!)."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                q_toks = eval(r.get("question", "[]"), {"__builtins__": {}})
                p_toks = eval(r.get("passage", "[]"), {"__builtins__": {}})
                labels = eval(r.get("seq_label", "[]"), {"__builtins__": {}})
            except Exception:
                continue
            q = clean_ws(" ".join(q_toks))
            p = clean_ws(" ".join(p_toks))
            ans_toks = [t for t, l in zip(p_toks, labels) if l in ("B", "I")]
            ans = clean_ws(" ".join(ans_toks))
            if not q or not p or not ans or len(p) > 360:
                continue
            rows.append(format_chat(q, ans, p))
    random.shuffle(rows)
    return rows


def load_emot_and_smsa(emot_path: str, smsa_path: str, max_items: int = 5500):
    """Colloquial Indonesian social media & review prose."""
    rows = []
    if os.path.exists(emot_path):
        with open(emot_path, encoding="utf-8-sig", errors="ignore") as f:
            reader = csv.DictReader(f)
            for r in reader:
                t = clean_ws(r.get("tweet", ""))
                t = re.sub(r"\[USERNAME\]|\[URL\]|\[SENSITIVE-NO\]", "", t)
                t = clean_ws(t)
                if 20 <= len(t) <= 220 and not has_excessive_junk(t):
                    rows.append(f"<doc> [ID | Percakapan] </hdr> {t} <eos>")
    if os.path.exists(smsa_path):
        with open(smsa_path, encoding="utf-8-sig", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 1:
                    t = clean_ws(parts[0])
                    if 22 <= len(t) <= 240 and not has_excessive_junk(t):
                        rows.append(f"<doc> [ID | Ulasan] </hdr> {t} <eos>")
    random.shuffle(rows)
    return rows[:max_items]


def load_wiki_id():
    """Indonesian Wikipedia prose (science, logic, psychology, language, culture)."""
    rows = []
    for p in sorted(glob.glob("data/v4_corpus/raw/wiki_id_*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
            title = clean_ws(d.get("title", "Umum"))
            text = d.get("extract", "") or d.get("text", "")
            for para in re.split(r"\n+", text):
                para = clean_ws(para)
                if 45 <= len(para) <= 340 and not para.startswith("="):
                    rows.append(f"<doc> [ID | Wiki | {title[:32]}] </hdr> {para} <eos>")
        except Exception:
            pass
    extra = "data/external/id_v5/wiki_id_extra.jsonl"
    if os.path.exists(extra):
        with open(extra, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    title = clean_ws(d.get("title", "Umum"))
                    for para in re.split(r"\n+", d.get("extract", "")):
                        para = clean_ws(para)
                        if 45 <= len(para) <= 340 and not para.startswith("="):
                            rows.append(f"<doc> [ID | Wiki | {title[:32]}] </hdr> {para} <eos>")
                except Exception:
                    pass
    random.shuffle(rows)
    return rows


def load_reasoning_and_idk_replay(path: str, max_think: int = 12000, max_idk: int = 3800):
    """CLS Interleaved Replay of real <think> reasoning chains & honest <idk> abstention."""
    think_rows = []
    idk_rows = []
    if not os.path.exists(path):
        return think_rows, idk_rows
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "<bot>" not in line:
                continue
            if "<think>" in line and "</think>" in line:
                think_rows.append(line)
            elif "<idk>" in line:
                idk_rows.append(line)
    random.shuffle(think_rows)
    random.shuffle(idk_rows)
    return think_rows[:max_think], idk_rows[:max_idk]


def dedup_lines(lines):
    seen = set()
    out = []
    for l in lines:
        h = hashlib.sha1(l.encode("utf-8", "ignore")).digest()
        if h in seen:
            continue
        seen.add(h)
        out.append(l)
    return out


def main():
    lorth_tr = load_lorth_chat("data/external/id_v5/lorth_chat_train.jsonl")
    lorth_va = load_lorth_chat("data/external/id_v5/lorth_chat_val.jsonl")
    alpaca = load_alpaca_id("data/external/id_v5/alpaca_id.json", max_items=24000)
    kbbi = load_kbbi_defs("data/external/id_v5/kbbi.csv", max_items=8500)
    baku = load_baku_pairs("data/external/id_v5/kata_baku_tidak_baku.csv")
    alay_pairs, alay_ctxs = load_kamus_alay("data/external/kamus_alay.csv", max_pairs=5500, max_ctx=4500)
    facqa = load_facqa("data/external/facqa_id.csv")
    social = load_emot_and_smsa("data/external/emot_id.csv", "data/external/smsa_id.tsv", max_items=5500)
    wiki = load_wiki_id()
    think_rows, idk_rows = load_reasoning_and_idk_replay("data/rq_train_v5.txt", max_think=12000, max_idk=3800)

    # Strictly disjoint validation splits
    alpaca_val, alpaca_tr = alpaca[:120], alpaca[120:]
    kbbi_val, kbbi_tr = kbbi[:60], kbbi[60:]
    alay_ctx_val, alay_ctx_tr = alay_ctxs[:60], alay_ctxs[60:]
    think_val, think_tr = think_rows[:120], think_rows[120:]
    idk_val, idk_tr = idk_rows[:60], idk_rows[60:]
    facqa_val, facqa_tr = facqa[:60], facqa[60:]

    # Build val sets
    val_casual = dedup_lines(lorth_va + alay_ctx_val)
    val_id = dedup_lines(lorth_va + alpaca_val + kbbi_val + alay_ctx_val + facqa_val + think_val[:60] + idk_val[:30])
    val_think = dedup_lines(think_val + idk_val)

    # Build balanced training set (upweight genuine casual Indonesian chat 4x!)
    train_pool = (
        lorth_tr * 4
        + alpaca_tr
        + kbbi_tr
        + baku * 2
        + alay_pairs
        + alay_ctx_tr
        + facqa_tr
        + social
        + wiki
        + think_tr
        + idk_tr
    )
    random.shuffle(train_pool)

    # Ensure zero leakage between val and train (by exact hash)
    val_hashes = {hashlib.sha1(l.encode("utf-8", "ignore")).digest() for l in (val_id + val_casual + val_think)}
    train_clean = [l for l in train_pool if hashlib.sha1(l.encode("utf-8", "ignore")).digest() not in val_hashes]

    with open(f"{OUT_DIR}/train.txt", "w", encoding="utf-8") as f:
        for l in train_clean:
            f.write(l + "\n")
    with open(f"{OUT_DIR}/val_id.txt", "w", encoding="utf-8") as f:
        for l in val_id:
            f.write(l + "\n")
    with open(f"{OUT_DIR}/val_id_casual.txt", "w", encoding="utf-8") as f:
        for l in val_casual:
            f.write(l + "\n")
    with open(f"{OUT_DIR}/val_think.txt", "w", encoding="utf-8") as f:
        for l in val_think:
            f.write(l + "\n")

    stats = {
        "lorth_casual_tr_raw": len(lorth_tr),
        "lorth_casual_va": len(lorth_va),
        "alpaca_id_tr": len(alpaca_tr),
        "kbbi_defs_tr": len(kbbi_tr),
        "baku_pairs_raw": len(baku),
        "kamus_alay_pairs_tr": len(alay_pairs),
        "kamus_alay_ctx_tr": len(alay_ctx_tr),
        "facqa_id_tr": len(facqa_tr),
        "social_emot_smsa_tr": len(social),
        "wiki_id_tr": len(wiki),
        "think_cot_tr": len(think_tr),
        "idk_abstain_tr": len(idk_tr),
        "train_total_lines": len(train_clean),
        "train_bytes": os.path.getsize(f"{OUT_DIR}/train.txt"),
        "val_id_lines": len(val_id),
        "val_id_casual_lines": len(val_casual),
        "val_think_lines": len(val_think),
        "pct_chat_id": round(100.0 * (len(lorth_tr) * 4 + len(alpaca_tr) + len(facqa_tr)) / max(1, len(train_clean)), 1),
        "pct_slang_kbbi_discourse": round(100.0 * (len(kbbi_tr) + len(baku) * 2 + len(alay_pairs) + len(alay_ctx_tr) + len(social) + len(wiki)) / max(1, len(train_clean)), 1),
        "pct_think_cot": round(100.0 * len(think_tr) / max(1, len(train_clean)), 1),
        "pct_idk_abstain": round(100.0 * len(idk_tr) / max(1, len(train_clean)), 1),
    }
    with open(f"{OUT_DIR}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
