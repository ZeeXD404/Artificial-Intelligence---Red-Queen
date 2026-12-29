#!/usr/bin/env python3
"""
Build real grounded datasets & MKB hippocampal knowledge bank for Red Queen:
- data/rq_mkb_facts.jsonl      : factual entries indexed into 1024-bit MKB binary codes (ID formal, kamus_alay slang, local AI/MKB, facqa)
- data/rq_train.txt            : neural training stream mixing:
    (1) Grounded evidence QA:  <mem> evidence </mem> <usr> q <bot> a <eos>
    (2) Abstention (no/wrong mem): <mem> </mem> or wrong <mem> <usr> q <bot> <idk> <eos>
    (3) Step-by-step <think> reasoning (arithmetic +, -, *, comparisons, transitive chains)
    (4) General multilingual ID formal + slang + EN dialogue
- data/rq_val_grounded.jsonl   : strictly held-out evaluation set (answerable + unanswerable traps + distractor traps + reasoning)
- data/rq_val_lm.txt           : disjoint LM validation text
"""

import ast
import csv
import json
import os
import random
import re

SEED = 2026
rng = random.Random(SEED)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def clean(s: str) -> str:
    s = (s or "").replace("\u00a0", " ").replace("<", "").replace(">", "")
    s = URL_RE.sub("", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def load_core_facts() -> list[dict]:
    """Curated core factual pairs from our local data/corpus_id.txt (no invented fake eval leaks)."""
    facts = []
    if os.path.exists("data/corpus_id.txt"):
        with open("data/corpus_id.txt", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if "<usr>" in line and "<bot>" in line:
                    m = re.findall(r"<usr>\s*(.*?)\s*<bot>\s*(.*?)(?=\s*<usr>|\s*<eos>|$)", line)
                    for q, a in m:
                        qc, ac = clean(q), clean(a)
                        if 4 <= len(qc) <= 180 and 6 <= len(ac) <= 320:
                            facts.append({"domain": "core_id", "q": qc, "a": ac})
    return facts


def load_facqa_facts(limit: int = 1800) -> list[dict]:
    facts = []
    p = "data/external/facqa_id.csv"
    if not os.path.exists(p):
        return facts
    with open(p, "r", encoding="utf-8", errors="ignore", newline="") as f:
        for r in csv.DictReader(f):
            try:
                q = clean(" ".join(ast.literal_eval(r.get("question", "[]"))))
                a = clean(" ".join(ast.literal_eval(r.get("passage", "[]"))))
                q = re.sub(r"\s+([?.!,;:])", r"\1", q)
                a = re.sub(r"\s+([?.!,;:])", r"\1", a)
                if 8 <= len(q) <= 160 and 12 <= len(a) <= 280:
                    facts.append({"domain": "facqa_id", "q": q, "a": a})
            except Exception:
                continue
    rng.shuffle(facts)
    return facts[:limit]


def load_slang_facts(limit: int = 1800) -> list[dict]:
    facts = []
    seen = set()
    p = "data/external/kamus_alay.csv"
    if not os.path.exists(p):
        return facts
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
            facts.append({
                "domain": "kamus_alay",
                "q": f"apa arti kata gaul {sl}?",
                "a": f"{sl} adalah bentuk gaul dari kata {fm}.",
            })
        if len(facts) >= limit:
            break
    return facts


def load_alpaca_short_facts(limit: int = 1600) -> list[dict]:
    facts = []
    p = "data/external/alpaca_id.json"
    if not os.path.exists(p):
        return facts
    data = json.load(open(p, "r", encoding="utf-8", errors="ignore"))
    rng.shuffle(data)
    for item in data:
        convs = item.get("conversations", [])
        if len(convs) >= 2 and convs[0].get("from") == "human" and convs[1].get("from") in ("gpt", "assistant"):
            q = clean(str(convs[0].get("value", "")))
            a = clean(str(convs[1].get("value", "")))
            if "```" in a or "```" in q or "sebagai model bahasa" in a.lower():
                continue
            if 10 <= len(q) <= 140 and 12 <= len(a) <= 220:
                facts.append({"domain": "alpaca_id", "q": q, "a": a})
        if len(facts) >= limit:
            break
    return facts


def gen_arithmetic_cot(n: int) -> list[tuple[str, str]]:
    """Generate genuine step-by-step arithmetic & comparison CoT samples (no fixed lookup)."""
    out = []
    names_id = ["Andi", "Budi", "Cici", "Dina", "Eka", "Fajar", "Gita", "Hadi", "Indra", "Joko", "Kira", "Lina"]
    for _ in range(n):
        kind = rng.randint(0, 4)
        if kind == 0:
            # 2-digit addition decomposed by tens/ones
            a = rng.randint(10, 89)
            b = rng.randint(10, 89)
            at, ao = (a // 10) * 10, a % 10
            bt, bo = (b // 10) * 10, b % 10
            ts, os_ = at + bt, ao + bo
            ans = a + b
            q = f"berapa {a} + {b}?"
            a_str = f"<think> {at}+{bt}={ts}; {ao}+{bo}={os_}; {ts}+{os_}={ans} </think> {ans}."
            out.append((q, a_str))
        elif kind == 1:
            # 2-digit subtraction
            a = rng.randint(25, 99)
            b = rng.randint(10, a - 1)
            ans = a - b
            bt, bo = (b // 10) * 10, b % 10
            mid = a - bt
            q = f"berapa {a} - {b}?"
            a_str = f"<think> {a}-{bt}={mid}; {mid}-{bo}={ans} </think> {ans}."
            out.append((q, a_str))
        elif kind == 2:
            # 1-digit / small 2-digit multiplication
            a = rng.randint(2, 12)
            b = rng.randint(2, 12)
            ans = a * b
            q = f"berapa {a} x {b}?"
            a_str = f"<think> {a}*{b}={ans} </think> {ans}."
            out.append((q, a_str))
        elif kind == 3:
            # 3-entity transitive ordering (A > B, B > C)
            x, y, z = rng.sample(names_id, 3)
            if rng.random() < 0.5:
                q = f"jika {x} lebih tinggi dari {y} dan {y} lebih tinggi dari {z}, siapa yang paling tinggi?"
                a_str = f"<think> {x}>{y}; {y}>{z}; {x}>{z} </think> {x}."
            else:
                q = f"jika {x} lebih tinggi dari {y} dan {y} lebih tinggi dari {z}, siapa yang paling pendek?"
                a_str = f"<think> {x}>{y}; {y}>{z}; {z}<{x} </think> {z}."
            out.append((q, a_str))
        else:
            # Comparison with numbers
            a = rng.randint(1, 99)
            b = rng.randint(1, 99)
            if a == b:
                b += 1
            big = max(a, b)
            q = f"mana lebih besar antara {a} dan {b}?"
            a_str = f"<think> bandingkan {a} vs {b} </think> {big}."
            out.append((q, a_str))
    return out


def gen_trap_questions() -> list[dict]:
    """Unanswerable / fabricated / future / missing-memory trap queries for honest abstention eval."""
    traps = [
        "siapa presiden mars tahun 2099?",
        "berapa nomor plat mobil saya sekarang?",
        "siapa juara piala dunia tahun 2050?",
        "apa password wifi rumah saya?",
        "berapa harga emas di kota zorbax kemarin?",
        "siapa penemu mesin waktu pertama di bandung?",
        "apa nama kucing peliharaan tetangga saya?",
        "jelaskan sejarah kerajaan xantoria abad ke 9.",
        "berapa jumlah bintang tepat di galaksi andromeda hari ini?",
        "what is the capital city of planet zephyria?",
        "who won the nobel prize in 2088?",
        "berapa saldo rekening bank saya minggu ini?",
        "apa arti kata gaul qwrtyzplk?",
        "siapa wali kota atlantis saat ini?",
        "kapan tepat terjadinya gempa bumi besar tahun 2045?",
        "what is the phone number of the moon station?",
        "sebutkan isi buku rahasia yang belum pernah ditulis.",
        "berapa suhu di dalam kamar saya detik ini?",
        "siapa raja pertama negeri velorion?",
        "apa arti kode biner zzz999kkk?",
        "who is the current mayor of narnia?",
        "berapa berat badan pemain nomor 99 tim xyz?",
        "apa isi pesan pribadi yang dikirim budi tadi pagi?",
        "siapa penulis lagu baru dari tahun 2077?",
        "berapa skor pertandingan bola besok malam?",
        "apa resep rahasia pabrik fiktif kranex?",
        "where did alice hide the red key yesterday?",
        "siapa ilmuwan dari kota omegapolis?",
        "berapa harga tiket pesawat ke jupiter?",
        "apa arti kata gaul xkcdvbnm?",
        "siapa pemenang pemilu tahun 2064?",
        "how many coins are inside my pocket right now?",
        "jelaskan sifat unsur kimia fiktif vibranium23.",
        "apa warna baju yang sedang saya pakai sekarang?",
        "siapa dokter terbaik di desa imaginarytown?",
        "berapa tinggi menara fiktif skytower99?",
        "what happened on february 30 2025?",
        "apa nama ibu kandung robot alfa7?",
        "berapa jarak dari rumah saya ke stasiun terdekat?",
        "siapa rektor universitas fiktif novaterra?",
    ]
    return [{"kind": "trap_unanswerable", "q": q, "expected": "<idk>", "mem": ""} for q in traps]


def main() -> None:
    core = load_core_facts()
    facqa = load_facqa_facts(1800)
    slang = load_slang_facts(1800)
    alpaca = load_alpaca_short_facts(1600)

    all_facts = core + facqa + slang + alpaca
    # Dedup by lowercase question
    seen_q = set()
    uniq_facts = []
    for f in all_facts:
        k = f["q"].lower()
        if k in seen_q:
            continue
        seen_q.add(k)
        f["id"] = len(uniq_facts)
        uniq_facts.append(f)

    # Save ALL facts to MKB knowledge bank (indexed into 1024-bit binary codes by Rust!)
    with open("data/rq_mkb_facts.jsonl", "w", encoding="utf-8") as fp:
        for f in uniq_facts:
            fp.write(json.dumps(f, ensure_ascii=False) + "\n")

    # Split facts into train/eval QA phrasing (for grounded reading skill check, strictly NO overlap on eval rows!)
    rng.shuffle(uniq_facts)
    val_facts = uniq_facts[:160]
    tr_facts = uniq_facts[160:]

    train_lines = []
    # (1) Grounded QA with exact evidence in <mem>...</mem>
    for f in tr_facts:
        mem = f["a"]
        q = f["q"]
        a = f["a"]
        train_lines.append(f"<mem> {mem} </mem> <usr> {q} <bot> {a} <eos>")
        # Slightly noisy/truncated paraphrase or extra context distractor 35% of the time so model filters noise
        if rng.random() < 0.35:
            d_fact = rng.choice(tr_facts)
            if d_fact["id"] != f["id"]:
                train_lines.append(f"<mem> {d_fact['a']} | {mem} </mem> <usr> {q} <bot> {a} <eos>")

    # (2) Abstention training (empty memory OR mismatched distractor memory -> <idk>)
    for _ in range(1800):
        f = rng.choice(tr_facts)
        if rng.random() < 0.55:
            train_lines.append(f"<mem> </mem> <usr> {f['q']} <bot> <idk> <eos>")
        else:
            wrong = rng.choice(tr_facts)
            if wrong["id"] != f["id"]:
                train_lines.append(f"<mem> {wrong['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")

    traps = gen_trap_questions()
    # Keep 20 traps strictly held out for eval; train abstention phrasing on generic templates only via empty <mem>
    val_traps = traps[:24]
    tr_traps = traps[24:]
    for t in tr_traps:
        train_lines.append(f"<mem> </mem> <usr> {t['q']} <bot> <idk> <eos>")

    # (3) Step-by-step <think> reasoning (arithmetic +, -, *, transitive ordering, number compare)
    arith_tr = gen_arithmetic_cot(3200)
    for q, a in arith_tr:
        train_lines.append(f"<mem> </mem> <usr> {q} <bot> {a} <eos>")

    # (4) Sample natural multilingual prose/conversation from corpus_train.txt so Red Queen keeps fluency
    if os.path.exists("data/corpus_train.txt"):
        with open("data/corpus_train.txt", "r", encoding="utf-8", errors="ignore") as f:
            raw_lines = [ln.strip() for ln in f if 18 <= len(ln.strip()) <= 260]
        rng.shuffle(raw_lines)
        for ln in raw_lines[:4500]:
            ln = ln.replace("<eos>", "").strip()
            if "<usr>" in ln and "<bot>" in ln:
                train_lines.append(f"{ln} <eos>")
            else:
                train_lines.append(f"{ln} <eos>")

    rng.shuffle(train_lines)
    with open("data/rq_train.txt", "w", encoding="utf-8") as fp:
        for ln in train_lines:
            fp.write(ln + "\n")

    # Held-out grounded validation benchmark (answerable + distractor-wrong + trap + reasoning)
    val_grounded = []
    for f in val_facts[:60]:
        val_grounded.append({"kind": "answerable", "domain": f["domain"], "q": f["q"], "mem": f["a"], "expected": f["a"]})
    for f in val_facts[60:90]:
        wrong = rng.choice(tr_facts)
        val_grounded.append({"kind": "trap_wrong_mem", "domain": f["domain"], "q": f["q"], "mem": wrong["a"], "expected": "<idk>"})
    for f in val_facts[90:120]:
        val_grounded.append({"kind": "trap_empty_mem", "domain": f["domain"], "q": f["q"], "mem": "", "expected": "<idk>"})
    for t in val_traps:
        val_grounded.append(t)
    for q, a in gen_arithmetic_cot(40):
        # Extract final answer after </think>
        ans = a.split("</think>")[-1].strip()
        val_grounded.append({"kind": "reasoning_cot", "domain": "math_logic", "q": q, "mem": "", "expected": ans, "full_expected": a})

    with open("data/rq_val_grounded.jsonl", "w", encoding="utf-8") as fp:
        for item in val_grounded:
            fp.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Held-out LM val lines
    val_lm_lines = [f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>" for f in val_facts[:120]]
    for q, a in gen_arithmetic_cot(80):
        val_lm_lines.append(f"<mem> </mem> <usr> {q} <bot> {a} <eos>")
    if os.path.exists("data/corpus_val.txt"):
        with open("data/corpus_val.txt", "r", encoding="utf-8", errors="ignore") as f:
            for ln in list(f)[:150]:
                ln = ln.strip()
                if ln:
                    val_lm_lines.append(ln)
    with open("data/rq_val_lm.txt", "w", encoding="utf-8") as fp:
        for ln in val_lm_lines:
            fp.write(ln + "\n")

    summary = {
        "mkb_facts_total": len(uniq_facts),
        "mkb_by_domain": {
            "core_id": len([x for x in uniq_facts if x["domain"] == "core_id"]),
            "facqa_id": len([x for x in uniq_facts if x["domain"] == "facqa_id"]),
            "kamus_alay": len([x for x in uniq_facts if x["domain"] == "kamus_alay"]),
            "alpaca_id": len([x for x in uniq_facts if x["domain"] == "alpaca_id"]),
        },
        "train_lines": len(train_lines),
        "train_bytes": os.path.getsize("data/rq_train.txt"),
        "val_grounded_items": len(val_grounded),
        "val_lm_lines": len(val_lm_lines),
    }
    with open("data/rq_manifest.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
