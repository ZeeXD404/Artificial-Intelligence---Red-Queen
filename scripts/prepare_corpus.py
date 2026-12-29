#!/usr/bin/env python3
"""
Clean, deduplicate, and assemble a stratified multilingual corpus:
- Indonesian formal & conversational (alpaca_id, oasst_id, facqa_id, corpus_id)
- Indonesian slang/gaul & colloquial prose (kamus_alay, smsa_id, emot_id, hoasa_id)
- English fluent dialogue/stories (tinystories, tinyshakespeare, oasst_id EN, alpaca_en)

Outputs:
- data/corpus_train.txt   (strictly disjoint from val)
- data/corpus_val.txt     (stratified held-out validation set)
- data/corpus_val_id_formal.txt
- data/corpus_val_id_slang.txt
- data/corpus_val_en.txt
- data/corpus_manifest.json
"""

import ast
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter

SEED = 42
random.seed(SEED)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]+")
WS_RE = re.compile(r"[ \t\r\f\v]+")
BRACKET_TAG_RE = re.compile(r"\[(?:USERNAME|URL|HASHTAG|EMAIL|NUMBER|PHONE)\]", re.IGNORECASE)


def clean_text(s: str, keep_newlines: bool = False) -> str:
    if not s:
        return ""
    s = s.replace("\u00a0", " ").replace("\ufeff", "")
    s = URL_RE.sub("", s)
    s = BRACKET_TAG_RE.sub("", s)
    s = MENTION_RE.sub("", s)
    s = HASHTAG_RE.sub("", s)
    s = s.replace("<|endoftext|>", "").replace("<usr_end>", "")
    if keep_newlines:
        lines = [WS_RE.sub(" ", ln).strip() for ln in s.splitlines()]
        s = "\n".join(ln for ln in lines if ln)
    else:
        s = WS_RE.sub(" ", s.replace("\n", " ")).strip()
    # Fix repeated punctuation clutter
    s = re.sub(r"([!?.,]){4,}", r"\1\1", s)
    return s.strip()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_good_len(s: str, min_len: int = 12, max_len: int = 600) -> bool:
    return min_len <= len(s) <= max_len


def load_local_corpus(path: str) -> list[str]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if "<usr>" in line and "<bot>" in line:
                if not line.endswith("<eos>"):
                    line = line + " <eos>"
                out.append(line)
    return out


def load_alpaca_id(path: str, limit: int = 16000) -> list[str]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    random.shuffle(data)
    for item in data:
        convs = item.get("conversations", [])
        if len(convs) < 2:
            continue
        turns = []
        valid = True
        for c in convs:
            role = c.get("from", "")
            val = clean_text(str(c.get("value", "")))
            if not val or len(val) > 480:
                valid = False
                break
            # Skip noisy code-block dumps to keep CPU conversational training crisp
            if "```" in val or "def " in val and "return " in val:
                valid = False
                break
            if role == "human":
                turns.append(f"<usr> {val}")
            elif role in ("gpt", "assistant"):
                turns.append(f"<bot> {val}")
        if valid and len(turns) >= 2 and turns[0].startswith("<usr>") and turns[1].startswith("<bot>"):
            joined = " ".join(turns) + " <eos>"
            if len(joined) <= 750:
                out.append(joined)
        if len(out) >= limit:
            break
    return out


def load_oasst_id(path: str, limit_id: int = 12000, limit_en: int = 6000) -> tuple[list[str], list[str]]:
    id_out, en_out = [], []
    if not os.path.exists(path):
        return id_out, en_out
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    random.shuffle(rows)
    for r in rows:
        q_id = clean_text(r.get("instruction_id", ""))
        a_id = clean_text(r.get("output_id", ""))
        if len(id_out) < limit_id and is_good_len(q_id, 6, 300) and is_good_len(a_id, 8, 420):
            if "```" not in a_id:
                id_out.append(f"<usr> {q_id} <bot> {a_id} <eos>")
        q_en = clean_text(r.get("instruction", ""))
        a_en = clean_text(r.get("output", ""))
        if len(en_out) < limit_en and is_good_len(q_en, 6, 300) and is_good_len(a_en, 8, 420):
            if "```" not in a_en:
                en_out.append(f"<usr> {q_en} <bot> {a_en} <eos>")
        if len(id_out) >= limit_id and len(en_out) >= limit_en:
            break
    return id_out, en_out


def load_facqa_id(path: str) -> list[str]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                q_toks = ast.literal_eval(r.get("question", "[]"))
                p_toks = ast.literal_eval(r.get("passage", "[]"))
                q = clean_text(" ".join(q_toks))
                p = clean_text(" ".join(p_toks))
                # Tighten spaces before punctuation
                q = re.sub(r"\s+([?.!,;:])", r"\1", q)
                p = re.sub(r"\s+([?.!,;:])", r"\1", p)
                if is_good_len(q, 10, 220) and is_good_len(p, 15, 420):
                    out.append(f"<usr> {q} <bot> {p} <eos>")
            except Exception:
                continue
    return out


def load_kamus_alay(path: str, limit_pairs: int = 4500, limit_ctx: int = 5000) -> tuple[list[str], list[str]]:
    pairs, ctxs = [], []
    seen_ctx = set()
    if not os.path.exists(path):
        return pairs, ctxs
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    random.shuffle(rows)
    for r in rows:
        slang = clean_text(r.get("slang", ""))
        formal = clean_text(r.get("formal", ""))
        ctx = clean_text(r.get("context", ""))
        if len(pairs) < limit_pairs and slang and formal and slang.lower() != formal.lower():
            if len(slang) <= 24 and len(formal) <= 32 and slang.isalpha() and formal.replace(" ", "").isalpha():
                pairs.append(f"<usr> apa arti kata gaul {slang}? <bot> {slang} itu bahasa gaul dari {formal}. <eos>")
        if len(ctxs) < limit_ctx and is_good_len(ctx, 18, 280):
            key = ctx.lower()
            if key not in seen_ctx:
                seen_ctx.add(key)
                ctxs.append(ctx + " <eos>")
    return pairs, ctxs


def load_smsa_tsv(paths: list[str], limit: int = 12000) -> list[str]:
    out = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if not parts:
                    continue
                txt = clean_text(parts[0])
                txt = re.sub(r"\s+([?.!,;:])", r"\1", txt)
                if is_good_len(txt, 20, 420):
                    out.append(txt + " <eos>")
    random.shuffle(out)
    return out[:limit]


def load_csv_col(path: str, col: str, limit: int = 5000) -> list[str]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            txt = clean_text(r.get(col, ""))
            if is_good_len(txt, 20, 320):
                out.append(txt + " <eos>")
    random.shuffle(out)
    return out[:limit]


def load_tinystories(path: str, limit: int = 6500) -> list[str]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    stories = raw.split("<|endoftext|>")
    random.shuffle(stories)
    for st in stories:
        txt = clean_text(st)
        if is_good_len(txt, 60, 580):
            out.append(txt + " <eos>")
        if len(out) >= limit:
            break
    return out


def load_tinyshakespeare(path: str, limit: int = 2200) -> list[str]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        blocks = [clean_text(b) for b in f.read().split("\n\n")]
    blocks = [b for b in blocks if is_good_len(b, 40, 380)]
    random.shuffle(blocks)
    return [b + " <eos>" for b in blocks[:limit]]


def load_alpaca_en_partial(path: str, limit: int = 4000) -> list[str]:
    """Safely parse complete JSON objects from a truncated range-downloaded alpaca JSON array."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    decoder = json.JSONDecoder()
    idx = raw.find("{")
    while idx != -1 and len(out) < limit:
        try:
            obj, end_idx = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict):
                inst = clean_text(str(obj.get("instruction", "")))
                inp = clean_text(str(obj.get("input", "")))
                ans = clean_text(str(obj.get("output", "")))
                q = f"{inst} {inp}".strip() if inp else inst
                if is_good_len(q, 8, 260) and is_good_len(ans, 10, 380) and "```" not in ans:
                    out.append(f"<usr> {q} <bot> {ans} <eos>")
            idx = raw.find("{", end_idx)
        except json.JSONDecodeError:
            break
    random.shuffle(out)
    return out


def dedup(items: list[str]) -> list[str]:
    seen = set()
    res = []
    for x in items:
        k = x.strip().lower()
        if k and k not in seen:
            seen.add(k)
            res.append(x.strip())
    return res


def split_train_val(items: list[str], val_count: int) -> tuple[list[str], list[str]]:
    shuffled = list(items)
    random.shuffle(shuffled)
    val_count = min(val_count, max(1, len(shuffled) // 10))
    return shuffled[val_count:], shuffled[:val_count]


def write_lines(path: str, lines: list[str]) -> int:
    with open(path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln.strip() + "\n")
    return os.path.getsize(path)


def main() -> None:
    ext = "data/external"
    local_id = dedup(load_local_corpus("data/corpus_id.txt"))
    alpaca_id = dedup(load_alpaca_id(f"{ext}/alpaca_id.json", limit=14000))
    oasst_id, oasst_en = load_oasst_id(f"{ext}/oasst_id.csv", limit_id=10000, limit_en=4500)
    oasst_id = dedup(oasst_id)
    oasst_en = dedup(oasst_en)
    facqa_id = dedup(load_facqa_id(f"{ext}/facqa_id.csv"))
    slang_pairs, slang_ctx = load_kamus_alay(f"{ext}/kamus_alay.csv", limit_pairs=4000, limit_ctx=4500)
    slang_pairs = dedup(slang_pairs)
    slang_ctx = dedup(slang_ctx)
    smsa_id = dedup(load_smsa_tsv([f"{ext}/smsa_id.tsv", f"{ext}/smsa_val.tsv"], limit=11000))
    emot_id = dedup(load_csv_col(f"{ext}/emot_id.csv", "tweet", limit=4400))
    hoasa_id = dedup(load_csv_col(f"{ext}/hoasa_id.csv", "review", limit=2800))
    tinystories = dedup(load_tinystories(f"{ext}/tinystories_4mb.txt", limit=4500))
    shakespeare = dedup(load_tinyshakespeare(f"{ext}/tinyshakespeare.txt", limit=1800))
    alpaca_en = dedup(load_alpaca_en_partial(f"{ext}/alpaca_en_4mb.json", limit=4000))

    # Build strict stratified splits
    id_formal_all = dedup(alpaca_id + oasst_id + facqa_id)
    id_slang_all = dedup(slang_pairs + slang_ctx + smsa_id + emot_id + hoasa_id)
    en_all = dedup(oasst_en + alpaca_en + tinystories + shakespeare)

    # Upsample curated MKB/domain dialogues modestly ONLY in train so core knowledge stays crisp
    id_formal_tr, id_formal_val = split_train_val(id_formal_all, 320)
    id_slang_tr, id_slang_val = split_train_val(id_slang_all, 320)
    en_tr, en_val = split_train_val(en_all, 320)
    local_tr, local_val = split_train_val(local_id, 18)

    # Balanced master training corpus (shuffled uniformly)
    # Keep 2x curated local_id dialogues inside id_formal stream
    train_lines = id_formal_tr + local_tr * 2 + id_slang_tr + en_tr
    random.shuffle(train_lines)

    val_lines = id_formal_val + local_val + id_slang_val + en_val
    random.shuffle(val_lines)

    tr_bytes = write_lines("data/corpus_train.txt", train_lines)
    val_bytes = write_lines("data/corpus_val.txt", val_lines)
    val_id_f_bytes = write_lines("data/corpus_val_id_formal.txt", id_formal_val + local_val)
    val_id_s_bytes = write_lines("data/corpus_val_id_slang.txt", id_slang_val)
    val_en_bytes = write_lines("data/corpus_val_en.txt", en_val)

    # Also build a compact high-density conversational corpus specifically for fine-tuning stage 2
    conv_only_tr = [ln for ln in train_lines if "<usr>" in ln and "<bot>" in ln]
    random.shuffle(conv_only_tr)
    conv_bytes = write_lines("data/corpus_conv_ft.txt", conv_only_tr)

    manifest = {
        "seed": SEED,
        "sources": {
            "local_corpus_id": {"lines": len(local_id), "origin": "data/corpus_id.txt"},
            "alpaca_gpt4_indonesian": {"lines": len(alpaca_id), "origin": "FreedomIntelligence/alpaca-gpt4-indonesian"},
            "oasst_top1_id": {"lines": len(oasst_id), "origin": "Ichsan2895/OASST_Top1_Indonesian (instruction_id/output_id)"},
            "oasst_top1_en": {"lines": len(oasst_en), "origin": "Ichsan2895/OASST_Top1_Indonesian (instruction/output)"},
            "indonlu_facqa": {"lines": len(facqa_id), "origin": "IndoNLP/indonlu facqa_qa-factoid-itb"},
            "kamus_alay_pairs": {"lines": len(slang_pairs), "origin": "nasalsabila/kamus-alay (slang->formal)"},
            "kamus_alay_contexts": {"lines": len(slang_ctx), "origin": "nasalsabila/kamus-alay (context)"},
            "indonlu_smsa": {"lines": len(smsa_id), "origin": "IndoNLP/indonlu smsa_doc-sentiment-prosa"},
            "indonlu_emot": {"lines": len(emot_id), "origin": "IndoNLP/indonlu emot_emotion-twitter"},
            "indonlu_hoasa": {"lines": len(hoasa_id), "origin": "IndoNLP/indonlu hoasa_absa-airy"},
            "alpaca_cleaned_en": {"lines": len(alpaca_en), "origin": "yahma/alpaca-cleaned (4MB slice)"},
            "tinystories_en": {"lines": len(tinystories), "origin": "roneneldan/TinyStories (valid 4MB slice)"},
            "tinyshakespeare_en": {"lines": len(shakespeare), "origin": "karpathy/char-rnn tinyshakespeare"},
        },
        "splits": {
            "train": {"path": "data/corpus_train.txt", "lines": len(train_lines), "bytes": tr_bytes, "sha256": sha256_file("data/corpus_train.txt")},
            "conv_ft": {"path": "data/corpus_conv_ft.txt", "lines": len(conv_only_tr), "bytes": conv_bytes, "sha256": sha256_file("data/corpus_conv_ft.txt")},
            "val_combined": {"path": "data/corpus_val.txt", "lines": len(val_lines), "bytes": val_bytes, "sha256": sha256_file("data/corpus_val.txt")},
            "val_id_formal": {"path": "data/corpus_val_id_formal.txt", "lines": len(id_formal_val) + len(local_val), "bytes": val_id_f_bytes},
            "val_id_slang": {"path": "data/corpus_val_id_slang.txt", "lines": len(id_slang_val), "bytes": val_id_s_bytes},
            "val_en": {"path": "data/corpus_val_en.txt", "lines": len(en_val), "bytes": val_en_bytes},
        },
        "category_counts_train": {
            "id_formal_and_conv": len(id_formal_tr) + len(local_tr) * 2,
            "id_slang_and_colloquial": len(id_slang_tr),
            "en_conv_and_stories": len(en_tr),
            "conv_turn_share_pct": round(100.0 * len(conv_only_tr) / max(1, len(train_lines)), 2),
        },
    }

    with open("data/corpus_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
