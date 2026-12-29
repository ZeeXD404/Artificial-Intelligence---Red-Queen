#!/usr/bin/env python3
"""
Prepare expanded MKB 1024-bit knowledge bank (~45K-50K facts) & zero-leakage
reasoning/logic/comprehension/conversational training corpus for Red Queen v3:
- data/rq_mkb_facts_v3.jsonl : Expanded verified external knowledge bank
- data/rq_train_v4.txt       : Fits seq_len=256 (long grounded QA, hard-negative wrong-mem <idk>,
                               carry-1 + column arithmetic CoT, syllogism/modus-ponens/4-hop logic,
                               Indonesian formal/slang & English multi-turn dialogue)
Strictly preserves data/rq_val_grounded.jsonl & data/rq_val_lm.txt untouched with ZERO overlap!
"""

import ast
import csv
import json
import random
import re
from pathlib import Path

SEED = 202603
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
    p = DATA / "rq_mkb_facts_v2.jsonl"
    if not p.exists():
        p = DATA / "rq_mkb_facts.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def load_oasst(limit_id: int = 12000, limit_en: int = 6000) -> list[dict]:
    p = DATA / "external" / "oasst_id.csv"
    if not p.exists():
        return []
    out_id, out_en = [], []
    with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
        for r in csv.DictReader(f):
            qi = clean(r.get("instruction_id", ""))
            ai = clean(r.get("output_id", ""))
            if "```" not in ai and 8 <= len(qi) <= 180 and 14 <= len(ai) <= 380:
                out_id.append({"domain": "oasst_id", "q": qi, "a": ai})
            qe = clean(r.get("instruction", ""))
            ae = clean(r.get("output", ""))
            if "```" not in ae and 8 <= len(qe) <= 180 and 14 <= len(ae) <= 360:
                out_en.append({"domain": "oasst_en", "q": qe, "a": ae})
    rng.shuffle(out_id)
    rng.shuffle(out_en)
    return out_id[:limit_id] + out_en[:limit_en]


def load_alpaca_id(limit: int = 24000) -> list[dict]:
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
            if 8 <= len(q) <= 180 and 12 <= len(a) <= 380:
                out.append({"domain": "alpaca_id", "q": q, "a": a})
        if len(out) >= limit:
            break
    return out


def load_alpaca_en(limit: int = 6500) -> list[dict]:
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
        if 8 <= len(q) <= 180 and 12 <= len(a) <= 360:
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
        if len(sl) <= 22 and len(fm) <= 36 and sl.replace("-", "").isalnum() and fm.replace(" ", "").replace("-", "").isalpha():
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
                if 8 <= len(q) <= 180 and 12 <= len(a) <= 380:
                    out.append({"domain": "facqa_id", "q": q, "a": a})
            except Exception:
                continue
    return out


def gen_compositional_cot(val_qs: set[str], val_lm: set[str]) -> tuple[list[str], int]:
    """
    Expanded compositional reasoning, carry-1 arithmetic, logic & syllogism traces.
    Strictly excludes every validation query/line.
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

    # 1. Exhaustive atomic addition: a + b, a + b + 0, and a + b + 1 (the missing carry primitive!)
    for _ in range(18):
        for a in range(10):
            for b in range(10):
                add(f"berapa {a} + {b}?", f"{a}+{b}={a+b}", str(a + b))
    for _ in range(14):
        for a in range(10):
            for b in range(10):
                add(f"berapa {a} + {b} + 1?", f"{a}+{b}+1={a+b+1}", str(a + b + 1))

    # 2. Column-wise 2-digit addition with explicit `gabung` bridge right before </think>
    for i in range(6000):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        a1, a0 = a // 10, a % 10
        b1, b0 = b // 10, b % 10
        s0 = a0 + b0
        u0, c = s0 % 10, s0 // 10
        s1 = a1 + b1 + c
        ans = a + b
        think = f"satuan {a0}+{b0}={s0} -> u={u0} c={c}; puluhan {a1}+{b1}+{c}={s1}; gabung {ans}"
        q_text = f"berapa {a} + {b}?" if i % 5 != 0 else f"hitung hasil {a} + {b}"
        add(q_text, think, str(ans))

    # 3. Exhaustive single-digit, borrow-teen, and tens-borrow (a1 - b1 - 1) subtraction primitives
    for _ in range(12):
        for a in range(10):
            for b in range(a + 1):
                add(f"berapa {a} - {b}?", f"{a}-{b}={a-b}", str(a - b))
        for a in range(9):
            for b in range(a + 1, 10):
                add(f"berapa 1{a} - {b}?", f"1{a}-{b}={10+a-b}", str(10 + a - b))
        for a in range(1, 10):
            for b in range(a):
                add(f"berapa {a} - {b} - 1?", f"{a}-{b}-1={a-b-1}", str(a - b - 1))

    # 4. Column-wise 2-digit subtraction (a >= b) with explicit `gabung` bridge
    for i in range(4800):
        a = rng.randint(12, 99)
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
        think = f"{step1}; puluhan {a1}-{b1}-{bor}={r1}; gabung {ans}"
        q_text = f"berapa {a} - {b}?" if i % 5 != 0 else f"hitung {a} dikurangi {b}"
        add(q_text, think, str(ans))

    # 5. Distributive & memorized multiplication (all non-val pairs in 2..12 x 2..12 + 13..19 x 2..5)
    mul_pairs = [(a, b) for a in range(2, 13) for b in range(2, 13)]
    for _ in range(32):
        for a, b in mul_pairs:
            if b > 5:
                b1 = 5
                b2 = b - 5
                think = f"{a}*5={a*b1}; {a}*{b2}={a*b2}; {a*b1}+{a*b2}={a*b}"
            else:
                think = f"{a}*{b}={a*b}"
            add(f"berapa {a} x {b}?", think, str(a * b))
    for _ in range(800):
        a = rng.randint(13, 19)
        b = rng.randint(2, 6)
        a1, a0 = 10, a - 10
        think = f"10*{b}={10*b}; {a0}*{b}={a0*b}; {10*b}+{a0*b}={a*b}"
        add(f"berapa {a} x {b}?", think, str(a * b))

    # 6. Multi-format number comparisons (with explicit 1-digit vs 2-digit traps!)
    for _ in range(2400):
        if rng.random() < 0.40:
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
        if style < 0.36:
            ans = max(a, b)
            add(f"mana lebih besar antara {a} dan {b}?", f"pad {ap} vs {bp} -> besar {ans}", str(ans))
        elif style < 0.64:
            ans = min(a, b)
            add(f"mana lebih kecil antara {a} dan {b}?", f"pad {ap} vs {bp} -> kecil {ans}", str(ans))
        elif style < 0.84:
            ans = max(a, b)
            add(f"bandingkan {a} vs {b}", f"pad {ap} vs {bp} -> besar {ans}", str(ans))
        else:
            ans = max(a, b)
            add(f"mana lebih besar {a} atau {b}?", f"pad {ap} vs {bp} -> besar {ans}", str(ans))

    # 7. Transitive 3-entity & 4-entity ordering chains (forward + reverse relational phrasing!)
    names = [
        "Andi", "Budi", "Cici", "Dina", "Eka", "Fajar", "Gita", "Hadi",
        "Indra", "Joko", "Kira", "Lina", "Mira", "Nino", "Oki", "Putri",
        "Rani", "Sari", "Tono", "Wati", "Yogi", "Zara", "Bima", "Tari",
    ]
    rels = [
        ("lebih tinggi", "lebih pendek", "paling tinggi", "paling pendek"),
        ("lebih berat", "lebih ringan", "paling berat", "paling ringan"),
        ("lebih cepat", "lebih lambat", "paling cepat", "paling lambat"),
        ("lebih tua", "lebih muda", "paling tua", "paling muda"),
    ]
    for i in range(2800):
        rel, inv_rel, hi_q, lo_q = rng.choice(rels)
        if i % 4 == 0:
            # 4-entity chain!
            a, b, c, d = rng.sample(names, 4)
            ask_hi = rng.random() < 0.5
            q = f"jika {a} {rel} dari {b}, {b} {rel} dari {c}, dan {c} {rel} dari {d}, siapa yang {hi_q if ask_hi else lo_q}?"
            ans = a if ask_hi else d
            add(q, f"rantai: {a} > {b} > {c} > {d}; hasil {ans}", ans)
        else:
            a, b, c = rng.sample(names, 3)
            ask_hi = rng.random() < 0.5
            if rng.random() < 0.35:
                # Reversed phrasing: c < b and b < a -> a > b > c
                q = f"jika {c} {inv_rel} dari {b} dan {b} {inv_rel} dari {a}, siapa yang {hi_q if ask_hi else lo_q}?"
            else:
                q = f"jika {a} {rel} dari {b} dan {b} {rel} dari {c}, siapa yang {hi_q if ask_hi else lo_q}?"
            ans = a if ask_hi else c
            add(q, f"rantai: {a} > {b} > {c}; hasil {ans}", ans)

    # 8. Syllogism & Modus Ponens / Tollens logical deduction
    cats = [
        ("mamalia", "bernapas dengan paru-paru", "paus", "ikan lele"),
        ("burung", "memiliki sayap", "elang", "kura-kura"),
        ("logam", "menghantarkan listrik", "tembaga", "kayu kering"),
        ("planet", "mengorbit bintang", "bumi", "komet bebas"),
        ("algoritma o(1)", "memakai memori konstan", "red queen", "transformer standar"),
        ("bilangan genap", "habis dibagi dua", "delapan", "tujuh"),
        ("serangga", "memiliki enam kaki", "semut", "laba-laba"),
        ("buah berkulit berduri", "beraroma tajam", "durian", "apel"),
    ]
    conds = [
        ("hujan deras turun", "jalanan menjadi basah", "hujan deras turun", "jalanan basah", True),
        ("listrik rumah padam", "lampu kamar mati", "listrik rumah padam", "lampu kamar mati", True),
        ("baterai habis total", "ponsel tidak bisa menyala", "ponsel menyala terang", "baterai tidak habis total", False),
        ("suhu air mencapai seratus derajat celsius", "air mulai mendidih", "air belum mendidih sama sekali", "suhu air belum mencapai seratus derajat celsius", False),
    ]
    for _ in range(900):
        c1, prop, pos_ex, neg_ex = rng.choice(cats)
        if rng.random() < 0.55:
            q = f"semua {c1} pasti {prop}. {pos_ex} termasuk {c1}. apakah {pos_ex} {prop}?"
            add(q, f"premis 1: semua {c1} -> {prop}; premis 2: {pos_ex} = {c1}; simpulan ya", f"Ya, {pos_ex} {prop}")
        else:
            q = f"semua {c1} pasti {prop}. {neg_ex} bukan {c1}. apakah {neg_ex} pasti {c1}?"
            add(q, f"premis menyatakan {neg_ex} bukan {c1}; simpulan tidak", f"Tidak, {neg_ex} bukan {c1}")
    for _ in range(500):
        p_txt, q_txt, obs, res_txt, is_mp = rng.choice(conds)
        if is_mp:
            q = f"jika {p_txt}, maka {q_txt}. diketahui {obs}. apa kesimpulannya?"
            add(q, f"modus ponens: {p_txt} -> {q_txt}; {obs} benar", res_txt)
        else:
            q = f"jika {p_txt}, maka {q_txt}. ternyata {obs}. apa kesimpulannya?"
            add(q, f"modus tollens: bukan ({q_txt}) -> bukan ({p_txt})", res_txt)

    return cot, skipped


def main() -> None:
    val_items = [json.loads(l) for l in (DATA / "rq_val_grounded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_qs = {norm(it["q"]) for it in val_items}
    val_ans_qs = {norm(it["q"]) for it in val_items if it["kind"] in ("answerable", "trap_wrong_mem", "trap_empty_mem")}
    val_lm = {norm(l) for l in (DATA / "rq_val_lm.txt").read_text(encoding="utf-8").splitlines() if l.strip()}

    base_mkb = load_existing_mkb()
    extra_pool = (
        load_oasst(12000, 6000)
        + load_alpaca_id(24000)
        + load_alpaca_en(6500)
        + load_all_slang()
        + load_all_facqa()
    )
    seen_q = {norm(f["q"]) for f in base_mkb}
    mkb_all = list(base_mkb)
    for f in extra_pool:
        k = norm(f["q"])
        if k in seen_q:
            continue
        seen_q.add(k)
        mkb_all.append({"domain": f["domain"], "q": f["q"], "a": f["a"], "id": len(mkb_all)})

    mkb_out = DATA / "rq_mkb_facts_v3.jsonl"
    with open(mkb_out, "w", encoding="utf-8") as fp:
        for f in mkb_all:
            fp.write(json.dumps(f, ensure_ascii=False) + "\n")

    # Group by domain for hard-negative wrong_mem trap generation
    tr_facts = [f for f in mkb_all if norm(f["q"]) not in val_qs and norm(f["q"]) not in val_ans_qs]
    by_dom_tr: dict[str, list[dict]] = {}
    for f in tr_facts:
        by_dom_tr.setdefault(f["domain"], []).append(f)

    # Build grounded QA training set (fits seq_len=256 so long facts get trained cleanly!)
    train_ans = []
    # Keep high focus on quality: all core_id/facqa_id/kamus_alay + representative alpaca/oasst slice
    sampled_tr = []
    for dom, items in by_dom_tr.items():
        if dom in ("core_id", "facqa_id", "kamus_alay"):
            sampled_tr.extend(items)
        else:
            rng.shuffle(items)
            sampled_tr.extend(items[:9000])

    for f in sampled_tr:
        q, a = f["q"], f["a"]
        train_ans.append(f"<mem> {a} </mem> <usr> {q} <bot> {a} <eos>")
        if len(a) <= 220 and rng.random() < 0.22:
            d = rng.choice(tr_facts)
            if d["id"] != f["id"] and len(d["a"]) <= 110:
                train_ans.append(f"<mem> {d['a']} | {a} </mem> <usr> {q} <bot> {a} <eos>")

    # Hard-negative wrong_mem & empty_mem <idk> traps (6,800 examples -> raises wrongAbs cleanly!)
    factual_pools = [d for d in ("facqa_id", "kamus_alay", "alpaca_id", "alpaca_en") if by_dom_tr.get(d)]
    train_idk = []
    for _ in range(6800):
        dom = rng.choice(factual_pools)
        f = rng.choice(by_dom_tr[dom])
        r = rng.random()
        if r < 0.28:
            train_idk.append(f"<mem> </mem> <usr> {f['q']} <bot> <idk> <eos>")
        elif r < 0.66 and len(by_dom_tr[dom]) >= 2:
            # Hard same-domain mismatch! Forces entity/word alignment verification
            w = rng.choice(by_dom_tr[dom])
            if w["id"] != f["id"]:
                train_idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")
        else:
            # Cross-domain mismatch
            other_dom = rng.choice(factual_pools)
            w = rng.choice(by_dom_tr[other_dom])
            if w["id"] != f["id"]:
                train_idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")

    # Conversational & general open-domain fluency (<mem> </mem>) across core_id, oasst, id_simple_conv & corpus_train
    train_lm = []
    if (DATA / "corpus_train.txt").exists():
        raw_lines = [l.strip() for l in (DATA / "corpus_train.txt").read_text(encoding="utf-8", errors="ignore").splitlines() if 20 <= len(l.strip()) <= 420]
        rng.shuffle(raw_lines)
        for ln in raw_lines[:10000]:
            ln = ln.replace("<eos>", "").strip()
            if norm(ln) in val_lm:
                continue
            if "<usr>" in ln and "<bot>" in ln:
                q_part = norm(ln.split("<usr>", 1)[1].split("<bot>", 1)[0])
                if q_part in val_qs:
                    continue
            train_lm.append(f"{ln} <eos>")

    conv_pool = [
        f for f in tr_facts
        if f["domain"] in ("core_id", "oasst_id", "oasst_en", "alpaca_id")
        and len(f["q"]) <= 130
        and len(f["a"]) <= 260
    ]
    core_only = [f for f in conv_pool if f["domain"] == "core_id"]
    for _ in range(10):
        for f in core_only:
            train_ans.append(f"<mem> </mem> <usr> {f['q']} <bot> {f['a']} <eos>")

    rng.shuffle(conv_pool)
    for f in conv_pool[:4800]:
        if f["domain"] != "core_id":
            train_ans.append(f"<mem> </mem> <usr> {f['q']} <bot> {f['a']} <eos>")

    # Multi-turn 2-turn & 3-turn human-like conversations (with and without MKB memory)
    for i in range(2800):
        if len(conv_pool) < 3:
            break
        if i % 3 == 0:
            t1, t2, t3 = rng.sample(conv_pool, 3)
            line3 = f"<mem> </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <usr> {t3['q']} <bot> {t3['a']} <eos>"
            if len(line3) <= 580:
                train_ans.append(line3)
        else:
            t1, t2 = rng.sample(conv_pool, 2)
            line2 = f"<mem> </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <eos>"
            if len(line2) <= 520:
                train_ans.append(line2)
            line2_m = f"<mem> {t1['a']} | {t2['a']} </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <eos>"
            if len(line2_m) <= 580:
                train_ans.append(line2_m)

    cot_lines, skipped_cot = gen_compositional_cot(val_qs, val_lm)

    all_train = train_ans + train_idk + cot_lines + train_lm
    rng.shuffle(all_train)
    train_out = DATA / "rq_train_v4.txt"
    train_out.write_text("\n".join(all_train) + "\n", encoding="utf-8")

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
        "mkb_v3_facts": len(mkb_all),
        "mkb_v3_index_bytes": len(mkb_all) * 128,
        "mkb_by_domain": by_dom,
        "train_v4_lines": len(all_train),
        "train_v4_ans": len(train_ans),
        "train_v4_idk": len(train_idk),
        "train_v4_cot": len(cot_lines),
        "train_v4_lm": len(train_lm),
        "skipped_cot_val": skipped_cot,
        "verified_leaks": leaks,
    }
    (DATA / "rq_manifest_v3.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
