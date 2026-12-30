#!/usr/bin/env python3
"""Build Red Queen V4.2b Clean Pure-Indonesian Zero-IDK Stage-2 Refinement Corpus.

Fixes artifacts discovered by auditing V4.2 live probes at step 3,000:
  1. Removes 3,158 pipe-delimited (` | `) multi-turn concatenation lines.
  2. Strips robotic AI boilerplate inherited from old `rq_train_v5.txt` (`asisten AI`,
     `Tulis ulang kalimat`, `Edit kalimat`, etc.).
  3. Caps translated `Aku suka ...` persona openers (max 150 vs 1,595 in V4.2).
  4. Balances `<think>` traces so arithmetic traces don't hijack Indonesian slang chat.
  5. Upsamples clean `facqa_id` grounded reading comprehension so `<mem>` reading improves.
  6. Preserves strict ZERO `<idk>` and ZERO eval-set leakage across all 7 eval files.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "v4_corpus" / "splits"
MANIFESTS = ROOT / "data" / "v4_corpus" / "manifests"
V42_CURRICULUM = SPLITS / "v4_2_id_curriculum.txt"
EXT = ROOT / "data" / "external"
EXT42 = EXT / "id_v42"
OUT_PATH = SPLITS / "v4_2b_id_clean.txt"
MANIFEST_OUT = MANIFESTS / "v4_2b_id_clean_manifest.json"

EVAL_FILES = [
    ROOT / "data" / "rq_val_lm.txt",
    ROOT / "data" / "corpus_val_id_formal.txt",
    ROOT / "data" / "corpus_val_id_slang.txt",
    ROOT / "data" / "rq_val_grounded.jsonl",
    ROOT / "data" / "rq_test_v4_holdout.jsonl",
    EXT42 / "id_chat_lorthgyu_val.jsonl",
    EXT42 / "slang_val.jsonl",
]

BOILERPLATE_RE = re.compile(
    r"(asisten ai|sebagai ai|sebagai model|model bahasa|artificial intelligence assistant|"
    r"tulis ulang kalimat|edit kalimat|perbaiki kesalahan ejaan|terjemahkan kalimat|"
    r"i am an ai|as an ai)",
    re.I,
)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def extract_user_q(line: str) -> str:
    m = re.search(r"<usr>\s*(.*?)\s*<bot>", line)
    return m.group(1).strip() if m else ""


def load_eval_keys() -> set[str]:
    keys: set[str] = set()
    for p in EVAL_FILES:
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            if p.suffix == ".jsonl":
                try:
                    d = json.loads(raw)
                except Exception:
                    continue
                for k in ("prompt", "question", "query", "slang"):
                    if d.get(k):
                        keys.add(norm(str(d[k])))
                for c in d.get("conversations", []):
                    if c.get("role") == "user" and c.get("content"):
                        keys.add(norm(str(c["content"])))
            else:
                q = extract_user_q(raw)
                if q:
                    keys.add(norm(q))
    return keys


def main() -> None:
    rng = random.Random(2026422)
    eval_keys = load_eval_keys()

    out_chat_lorth: list[str] = []
    out_persona: list[str] = []
    out_slang_kbbi: list[str] = []
    out_facqa: list[str] = []
    out_mem_clean: list[str] = []
    out_think_arith: list[str] = []
    out_think_verbal: list[str] = []
    out_wiki: list[str] = []

    dropped = {"pipe": 0, "boilerplate": 0, "idk": 0, "leak": 0, "aku_suka_cap": 0}
    aku_suka_cnt = 0

    def is_clean(line: str) -> bool:
        if "<idk>" in line:
            dropped["idk"] += 1
            return False
        if BOILERPLATE_RE.search(line):
            dropped["boilerplate"] += 1
            return False
        if "<usr>" in line and " | " in line:
            dropped["pipe"] += 1
            return False
        q = extract_user_q(line)
        if q and norm(q) in eval_keys:
            dropped["leak"] += 1
            return False
        return True

    # 1. Clean LorthGyu authentic Indonesian casual chat (no pipe concat!)
    lp = EXT42 / "id_chat_lorthgyu.jsonl"
    if lp.exists():
        seen_c: set[str] = set()
        for raw in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            d = json.loads(raw)
            convs = d.get("conversations", [])
            for i in range(0, len(convs) - 1, 2):
                if convs[i].get("role") == "user" and convs[i + 1].get("role") == "assistant":
                    u = clean_ws(convs[i]["content"]).replace("|", ",")
                    a = clean_ws(convs[i + 1]["content"]).replace("|", ",")
                    if 4 <= len(u) <= 220 and 10 <= len(a) <= 420:
                        line = f"<mem> </mem> <usr> {u} <bot> {a} <eos>"
                        if norm(line) not in seen_c and is_clean(line):
                            seen_c.add(norm(line))
                            out_chat_lorth.append(line)

    # 2. Clean remaining buckets from V4.2 curriculum
    seen_other: set[str] = set()
    for raw in V42_CURRICULUM.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if not is_clean(line):
            continue
        if line.startswith("<hdr>"):
            if norm(line) not in seen_other:
                seen_other.add(norm(line))
                out_wiki.append(line)
            continue
        if "<think>" in line:
            if any(k in line for k in ("satuan ", "puluhan ", "pad ", "ratusan ")):
                out_think_arith.append(line)
            else:
                out_think_verbal.append(line)
            continue
        if "<mem> </mem>" in line:
            # Skip already-collected LorthGyu duplicates inside persona check
            bot = line.split("<bot>", 1)[1].strip().lower() if "<bot>" in line else ""
            if "artinya " in line or "bentuk baku" in line or "bentuk santai" in line or "bahasa gaulnya" in line:
                if norm(line) not in seen_other:
                    seen_other.add(norm(line))
                    out_slang_kbbi.append(line)
            else:
                if bot.startswith("aku suka "):
                    aku_suka_cnt += 1
                    if aku_suka_cnt > 120:
                        dropped["aku_suka_cap"] += 1
                        continue
                if norm(line) not in seen_other:
                    seen_other.add(norm(line))
                    out_persona.append(line)
        elif line.startswith("<mem> "):
            if norm(line) not in seen_other:
                seen_other.add(norm(line))
                out_mem_clean.append(line)

    # 3. Extra clean `facqa_id` reading comprehension grounded examples (full natural sentence where possible)
    fp = EXT / "facqa_id.csv"
    if fp.exists():
        seen_fq: set[str] = set()
        with fp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                try:
                    q_toks = ast.literal_eval(row["question"])
                    p_toks = ast.literal_eval(row["passage"])
                    labels = ast.literal_eval(row["seq_label"])
                except Exception:
                    continue
                if len(p_toks) != len(labels):
                    continue
                q = clean_ws(" ".join(q_toks)).replace(" ?", "?").replace(" ,", ",").replace("|", ",")
                p = clean_ws(" ".join(p_toks)).replace(" .", ".").replace(" ,", ",").replace(" - ", "-").replace("|", ",")
                ans_toks = [t for t, l in zip(p_toks, labels) if l in ("B", "I")]
                ans = clean_ws(" ".join(ans_toks)).replace("|", ",")
                if 8 <= len(q) <= 180 and 25 <= len(p) <= 320 and 2 <= len(ans) <= 140:
                    line = f"<mem> {p} </mem> <usr> {q} <bot> {ans}. <eos>"
                    if norm(line) not in seen_fq and is_clean(line):
                        seen_fq.add(norm(line))
                        out_facqa.append(line)

    rng.shuffle(out_chat_lorth)
    rng.shuffle(out_persona)
    rng.shuffle(out_slang_kbbi)
    rng.shuffle(out_facqa)
    rng.shuffle(out_mem_clean)
    rng.shuffle(out_think_arith)
    rng.shuffle(out_wiki)

    # Balanced Stage-2 Refinement mix (clean, zero pipe, capped "Aku suka", strong grounded reading & slang!)
    rows: list[str] = []
    # Authentic casual/slang multi-turn ID chat ×3
    rows.extend(out_chat_lorth * 3)
    # Natural Indonesian chat (filtered, no "Aku suka" spam)
    rows.extend(out_persona[:3600])
    # Slang/gaul lexicon + IndoCollex + KBBI definitions
    rows.extend(out_slang_kbbi[:4200])
    # Clean grounded reading comprehension (`facqa_id` ×2 + clean `<mem>` rows)
    rows.extend(out_facqa[:1800] * 2)
    rows.extend(out_mem_clean[:1800])
    # Balanced `<think>`: keep ALL verbal logic `<think>` ×3, cap arithmetic traces to 1,400 so chat stays conversational
    rows.extend(out_think_verbal * 3)
    rows.extend(out_think_arith[:1400])
    # Clean Indonesian Wikipedia prose for grammar diversity
    rows.extend(out_wiki[:1400])

    rng.shuffle(rows)
    OUT_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Post-verification assertions
    idk_hits = sum(1 for r in rows if "<idk>" in r)
    pipe_hits = sum(1 for r in rows if "<usr>" in r and " | " in r)
    bp_hits = sum(1 for r in rows if BOILERPLATE_RE.search(r))
    leak_hits = sum(1 for r in rows if (extract_user_q(r) and norm(extract_user_q(r)) in eval_keys))
    aku_hits = sum(1 for r in rows if "<bot> aku suka " in r.lower())
    assert idk_hits == 0, f"IDK hit: {idk_hits}"
    assert pipe_hits == 0, f"Pipe hit: {pipe_hits}"
    assert bp_hits == 0, f"Boilerplate hit: {bp_hits}"
    assert leak_hits == 0, f"Leak hit: {leak_hits}"

    raw_bytes = OUT_PATH.read_bytes()
    manifest = {
        "name": "Red Queen V4.2b Clean Stage-2 Indonesian Refinement",
        "output_path": str(OUT_PATH.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "total_lines": len(rows),
        "total_bytes": len(raw_bytes),
        "est_bpe_tokens": len(raw_bytes) // 4,
        "buckets": {
            "lorthgyu_clean_unique": len(out_chat_lorth),
            "lorthgyu_clean_x3": len(out_chat_lorth) * 3,
            "persona_filtered": min(len(out_persona), 3600),
            "slang_kbbi": min(len(out_slang_kbbi), 4200),
            "facqa_id_x2": min(len(out_facqa), 1800) * 2,
            "clean_mem_qa": min(len(out_mem_clean), 1800),
            "think_verbal_x3": len(out_think_verbal) * 3,
            "think_arith_capped": min(len(out_think_arith), 1400),
            "wiki_id_prose": min(len(out_wiki), 1400),
        },
        "dropped": dropped,
        "post_verify": {
            "idk_hits": idk_hits,
            "pipe_hits": pipe_hits,
            "boilerplate_hits": bp_hits,
            "leak_hits": leak_hits,
            "aku_suka_bot_openers": aku_hits,
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
