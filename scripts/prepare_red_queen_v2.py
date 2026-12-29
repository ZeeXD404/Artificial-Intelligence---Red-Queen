#!/usr/bin/env python3
"""
Prepare expanded MKB 1024-bit knowledge bank & zero-leakage training corpus for Red Queen v2:
- data/rq_mkb_facts_v2.jsonl : ~18K-22K real factual entries across ID formal, OASST ID/EN, FacQA, Kamus Alay, Alpaca ID/EN, local core_id
- data/rq_train_v3.txt       : Grounded multi-clause QA + Wrong/Empty-Mem <idk> + Base-10 Column Math & Logic <think> + Multilingual ID/Slang/EN prose/multi-turn dialogue
Strictly preserves data/rq_val_grounded.jsonl & data/rq_val_lm.txt untouched and asserts ZERO overlap!
"""

import ast
import csv
import json
import os
import random
import re
from pathlib import Path

SEED = 202602
rng = random.Random(SEED)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def clean(s: str) -> str:
    s = (s or "").replace("\u00a0", " ").replace("<", "").replace(">", "")
    s = URL_RE.sub("", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def norm(s: str) -> str:
    return " ".join(s.lower().strip().split())


def parse_truncated_json_array(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    dec = json.JSONDecoder()
    objs = []
    i = raw.find("{")
    while i != -1 and i < len(raw):
        try:
            obj, end = dec.raw_decode(raw, i)
            if isinstance(obj, dict):
                objs.append(obj)
            i = raw.find("{", end)
        except json.JSONDecodeError:
            i = raw.find("{", i + 1)
    return objs


def load_existing_mkb() -> list[dict]:
    p = DATA / "rq_mkb_facts.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def load_oasst(limit_id: int = 4500, limit_en: int = 2500) -> list[dict]:
    p = DATA / "external" / "oasst_id.csv"
    if not p.exists():
        return []
    out_id, out_en = [], []
    with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
        for r in csv.DictReader(f):
            qi = clean(r.get("instruction_id", ""))
            ai = clean(r.get("output_id", ""))
            if "```" not in ai and 10 <= len(qi) <= 150 and 16 <= len(ai) <= 300:
                out_id.append({"domain": "oasst_id", "q": qi, "a": ai})
            qe = clean(r.get("instruction", ""))
            ae = clean(r.get("output", ""))
            if "```" not in ae and 10 <= len(qe) <= 150 and 16 <= len(ae) <= 280:
                out_en.append({"domain": "oasst_en", "q": qe, "a": ae})
    rng.shuffle(out_id)
    rng.shuffle(out_en)
    return out_id[:limit_id] + out_en[:limit_en]


def load_alpaca_id(limit: int = 6500) -> list[dict]:
    p = DATA / "external" / "alpaca_id.json"
    if not p.exists():
        return []
    data = json.load(open(p, "r", encoding="utf-8", errors="ignore"))
    rng.shuffle(data)
    out = []
    for item in data:
        convs = item.get("conversations", [])
        if len(convs) >= 2 and convs[0].get("from") == "human" and convs[1].get("from") in ("gpt", "assistant"):
            q = clean(str(convs[0].get("value", "")))
            a = clean(str(convs[1].get("value", "")))
            if "```" in q or "```" in a or "sebagai model bahasa" in a.lower():
                continue
            if 10 <= len(q) <= 150 and 14 <= len(a) <= 280:
                out.append({"domain": "alpaca_id", "q": q, "a": a})
        if len(out) >= limit:
            break
    return out


def load_alpaca_en(limit: int = 2500) -> list[dict]:
    p = DATA / "external" / "alpaca_en_4mb.json"
    if not p.exists():
        return []
    objs = parse_truncated_json_array(p)
    rng.shuffle(objs)
    out = []
    for item in objs:
        instr = clean(str(item.get("instruction", "")))
        inp = clean(str(item.get("input", "")))
        q = f"{instr} {inp}".strip() if inp else instr
        a = clean(str(item.get("output", "")))
        if "```" in q or "```" in a or "as an ai" in a.lower():
            continue
        if 10 <= len(q) <= 150 and 14 <= len(a) <= 260:
            out.append({"domain": "alpaca_en", "q": q, "a": a})
        if len(out) >= limit:
            break
    return out


def load_all_slang() -> list[dict]:
    p = DATA / "external" / "kamus_alay.csv"
    if not p.exists():
        return []
    out, seen = [], set()
    with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
        rows = list(csv.DictReader(f))
    rng.shuffle(rows)
    for r in rows:
        sl = clean(r.get("slang", "")).lower()
        fm = clean(r.get("formal", "")).lower()
        if not sl or not fm or sl == fm or sl in seen:
            continue
        if len(sl) <= 18 and len(fm) <= 28 and sl.isalpha() and fm.replace(" ", "").isalpha():
            seen.add(sl)
            out.append({
                "domain": "kamus_alay",
                "q": f"apa arti kata gaul {sl}?",
                "a": f"{sl} adalah bentuk gaul dari kata {fm}.",
            })
    return out


def load_all_facqa() -> list[dict]:
    p = DATA / "external" / "facqa_id.csv"
    if not p.exists():
        return []
    out = []
    with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
        for r in csv.DictReader(f):
            try:
                q = clean(" ".join(ast.literal_eval(r.get("question", "[]"))))
                a = clean(" ".join(ast.literal_eval(r.get("passage", "[]"))))
                q = re.sub(r"\s+([?.!,;:])", r"\1", q)
                a = re.sub(r"\s+([?.!,;:])", r"\1", a)
                if 8 <= len(q) <= 150 and 12 <= len(a) <= 280:
                    out.append({"domain": "facqa_id", "q": q, "a": a})
            except Exception:
                continue
    return out


def gen_compositional_cot(val_qs: set[str], val_lm: set[str]) -> tuple[list[str], int]:
    """
    Generate compositional base-10 column-arithmetic & logical reasoning traces.
    Column arithmetic reduces 8,100+ 2-digit sums/diffs to 200 single-digit carry/borrow primitives
    so the neural model generalizes cleanly OOD to unseen validation equations!
    """
    cot = []
    skipped = 0

    def add(q: str, think: str, ans: str) -> None:
        nonlocal skipped
        if norm(q) in val_qs:
            skipped += 1
            return
        line = f"<mem> </mem> <usr> {q} <bot> <think> {think} </think> {ans}. <eos>"
        if norm(line) in val_lm:
            skipped += 1
            return
        cot.append(line)

    # 1. Exhaustive atomic single-digit sums (0..9 + 0..9) x 14 copies
    for _ in range(14):
        for a in range(10):
            for b in range(10):
                add(f"berapa {a} + {b}?", f"{a}+{b}={a+b}", str(a + b))

    # 2. Column-wise 2-digit addition (10..99 + 10..99)
    # Trace: satuan: a0+b0=s0 (c=carry); puluhan: a1+b1+c=s1; gabung [s1][u0]
    for _ in range(3200):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        a1, a0 = a // 10, a % 10
        b1, b0 = b // 10, b % 10
        s0 = a0 + b0
        u0, c = s0 % 10, s0 // 10
        s1 = a1 + b1 + c
        ans = a + b
        think = f"satuan {a0}+{b0}={s0} -> {u0} c={c}; puluhan {a1}+{b1}+{c}={s1}"
        add(f"berapa {a} + {b}?", think, str(ans))

    # 3. Exhaustive single-digit subtractions & borrow teens (10+a - b for a < b)
    for _ in range(10):
        for a in range(10):
            for b in range(a + 1):
                add(f"berapa {a} - {b}?", f"{a}-{b}={a-b}", str(a - b))
        for a in range(9):
            for b in range(a + 1, 10):
                add(f"berapa 1{a} - {b}?", f"1{a}-{b}={10+a-b}", str(10 + a - b))

    # 4. Column-wise 2-digit subtraction (a >= b)
    for _ in range(2800):
        a = rng.randint(15, 99)
        b = rng.randint(10, a)
        a1, a0 = a // 10, a % 10
        b1, b0 = b // 10, b % 10
        if a0 < b0:
            bor = 1
            r0 = 10 + a0 - b0
            step1 = f"satuan 1{a0}-{b0}={r0} pinjam 1"
        else:
            bor = 0
            r0 = a0 - b0
            step1 = f"satuan {a0}-{b0}={r0} pinjam 0"
        r1 = a1 - b1 - bor
        ans = a - b
        think = f"{step1}; puluhan {a1}-{b1}-{bor}={r1}"
        add(f"berapa {a} - {b}?", think, str(ans))

    # 5. Distributive & memorized multiplication (2..12 x 2..12, strictly non-val pairs)
    for _ in range(2400):
        a = rng.randint(2, 12)
        b = rng.randint(2, 12)
        if b > 5:
            b1 = 5
            b2 = b - 5
            think = f"{a}*5={a*b1}; {a}*{b2}={a*b2}; {a*b1}+{a*b2}={a*b}"
        else:
            think = f"{a}*{b}={a*b}"
        add(f"berapa {a} x {b}?", think, str(a * b))

    # 6. Digit-length & tens/ones number comparison across diverse phrasings
    for _ in range(2000):
        if rng.random() < 0.38:
            # Explicitly oversample 1-digit vs 2-digit traps!
            x = rng.randint(10, 99)
            y = rng.randint(1, 9)
            a, b = (x, y) if rng.random() < 0.5 else (y, x)
        else:
            a = rng.randint(1, 99)
            b = rng.randint(1, 99)
            while a == b:
                b = rng.randint(1, 99)
        ap, bp = f"{a:02d}", f"{b:02d}"
        style = rng.random()
        if style < 0.38:
            ans = max(a, b)
            add(f"mana lebih besar antara {a} dan {b}?", f"pad {ap} vs {bp} -> besar {ans}", str(ans))
        elif style < 0.68:
            ans = min(a, b)
            add(f"mana lebih kecil antara {a} dan {b}?", f"pad {ap} vs {bp} -> kecil {ans}", str(ans))
        elif style < 0.86:
            ans = max(a, b)
            add(f"bandingkan {a} vs {b}", f"pad {ap} vs {bp} -> besar {ans}", str(ans))
        else:
            ans = max(a, b)
            add(f"mana lebih besar {a} atau {b}?", f"pad {ap} vs {bp} -> besar {ans}", str(ans))

    # 7. Transitive 3-entity ordering chains (richer Indonesian names & relations)
    names = [
        "Andi", "Budi", "Cici", "Dina", "Eka", "Fajar", "Gita", "Hadi",
        "Indra", "Joko", "Kira", "Lina", "Mira", "Nino", "Oki", "Putri",
        "Rani", "Sari", "Tono", "Wati", "Yogi", "Zara", "Bima", "Tari",
    ]
    rels = [
        ("lebih tinggi", "paling tinggi", "paling pendek"),
        ("lebih berat", "paling berat", "paling ringan"),
        ("lebih cepat", "paling cepat", "paling lambat"),
        ("lebih tua", "paling tua", "paling muda"),
    ]
    for _ in range(2000):
        a, b, c = rng.sample(names, 3)
        rel, hi_q, lo_q = rng.choice(rels)
        if rng.random() < 0.5:
            q = f"jika {a} {rel} dari {b} dan {b} {rel} dari {c}, siapa yang {hi_q}?"
            add(q, f"rantai: {a} > {b} > {c}; paling depan {a}", a)
        else:
            q = f"jika {a} {rel} dari {b} dan {b} {rel} dari {c}, siapa yang {lo_q}?"
            add(q, f"rantai: {a} > {b} > {c}; paling akhir {c}", c)

    return cot, skipped


def main() -> None:
    val_items = [json.loads(l) for l in (DATA / "rq_val_grounded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_qs = {norm(it["q"]) for it in val_items}
    val_ans_qs = {norm(it["q"]) for it in val_items if it["kind"] in ("answerable", "trap_wrong_mem", "trap_empty_mem")}
    val_lm = {norm(l) for l in (DATA / "rq_val_lm.txt").read_text(encoding="utf-8").splitlines() if l.strip()}

    # Expand MKB Knowledge Bank while keeping all existing 4,632 facts + adding fresh real external facts
    base_mkb = load_existing_mkb()
    extra_pool = load_oasst(4500, 2500) + load_alpaca_id(6500) + load_alpaca_en(2500) + load_all_slang() + load_all_facqa()
    seen_q = {norm(f["q"]) for f in base_mkb}
    mkb_all = list(base_mkb)
    for f in extra_pool:
        k = norm(f["q"])
        if k in seen_q:
            continue
        seen_q.add(k)
        mkb_all.append({"domain": f["domain"], "q": f["q"], "a": f["a"], "id": len(mkb_all)})

    mkb_out = DATA / "rq_mkb_facts_v2.jsonl"
    with open(mkb_out, "w", encoding="utf-8") as fp:
        for f in mkb_all:
            fp.write(json.dumps(f, ensure_ascii=False) + "\n")

    # Build grounded QA training set STRICTLY excluding val_qs!
    tr_facts = [f for f in mkb_all if norm(f["q"]) not in val_qs and norm(f["q"]) not in val_ans_qs]
    train_ans = []
    for f in tr_facts:
        q, a = f["q"], f["a"]
        train_ans.append(f"<mem> {a} </mem> <usr> {q} <bot> {a} <eos>")
        # Add shorter distractor + evidence variants within 280 chars so the copy pointer learns to ignore distractors!
        if len(a) <= 180 and rng.random() < 0.25:
            d = rng.choice(tr_facts)
            if d["id"] != f["id"] and len(d["a"]) <= 95:
                train_ans.append(f"<mem> {d['a']} | {a} </mem> <usr> {q} <bot> {a} <eos>")

    # Abstention (empty <mem> or wrong <mem> -> <idk> on FACTUAL trivia so conversational chat stays fluent!)
    factual_idk_pool = [f for f in tr_facts if f["domain"] in ("facqa_id", "kamus_alay", "alpaca_id", "alpaca_en")]
    train_idk = []
    for _ in range(4400):
        f = rng.choice(factual_idk_pool)
        if rng.random() < 0.34:
            train_idk.append(f"<mem> </mem> <usr> {f['q']} <bot> <idk> <eos>")
        else:
            w = rng.choice(factual_idk_pool)
            if w["id"] != f["id"]:
                train_idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")

    # Keep non-val conversational prose & multi-turn dialogue for human-like language fluency
    train_lm = []
    if (DATA / "corpus_train.txt").exists():
        raw_lines = [l.strip() for l in (DATA / "corpus_train.txt").read_text(encoding="utf-8", errors="ignore").splitlines() if 20 <= len(l.strip()) <= 340]
        rng.shuffle(raw_lines)
        for ln in raw_lines[:7500]:
            ln = ln.replace("<eos>", "").strip()
            if norm(ln) in val_lm:
                continue
            if "<usr>" in ln and "<bot>" in ln:
                q_part = norm(ln.split("<usr>", 1)[1].split("<bot>", 1)[0])
                if q_part in val_qs:
                    continue
            train_lm.append(f"{ln} <eos>")

    # Open conversational & multi-turn dialogue with empty <mem> (so non-trivia human chat works cleanly!)
    conv_pool = [
        f for f in tr_facts
        if f["domain"] in ("core_id", "oasst_id", "oasst_en") and len(f["q"]) <= 110 and len(f["a"]) <= 190
    ]
    core_only = [f for f in conv_pool if f["domain"] == "core_id"]
    for _ in range(8):
        for f in core_only:
            train_ans.append(f"<mem> </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    for f in conv_pool:
        if f["domain"] != "core_id":
            train_ans.append(f"<mem> </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    for _ in range(1400):
        if len(conv_pool) < 2:
            break
        t1, t2 = rng.sample(conv_pool, 2)
        line_no_mem = f"<mem> </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <eos>"
        if len(line_no_mem) <= 380:
            train_ans.append(line_no_mem)
        line_mem = f"<mem> {t1['a']} | {t2['a']} </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <eos>"
        if len(line_mem) <= 440:
            train_ans.append(line_mem)

    cot_lines, skipped_cot = gen_compositional_cot(val_qs, val_lm)

    all_train = train_ans + train_idk + cot_lines + train_lm
    rng.shuffle(all_train)
    train_out = DATA / "rq_train_v3.txt"
    train_out.write_text("\n".join(all_train) + "\n", encoding="utf-8")

    # Strict final leak verification
    leaks = 0
    for l in all_train:
        if "<usr>" in l and "<bot>" in l:
            q = norm(l.split("<usr>", 1)[1].split("<bot>", 1)[0])
            if q in val_qs:
                leaks += 1
        if norm(l) in val_lm:
            leaks += 1
    assert leaks == 0, f"Leak detected: {leaks}"

    by_dom = {}
    for f in mkb_all:
        by_dom[f["domain"]] = by_dom.get(f["domain"], 0) + 1
    summary = {
        "mkb_v2_facts": len(mkb_all),
        "mkb_v2_index_bytes": len(mkb_all) * 128,
        "mkb_by_domain": by_dom,
        "train_v3_lines": len(all_train),
        "train_v3_ans": len(train_ans),
        "train_v3_idk": len(train_idk),
        "train_v3_cot": len(cot_lines),
        "train_v3_lm": len(train_lm),
        "skipped_cot_val": skipped_cot,
        "verified_leaks": leaks,
    }
    (DATA / "rq_manifest_v2.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
