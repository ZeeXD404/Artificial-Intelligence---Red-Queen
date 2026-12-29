#!/usr/bin/env python3
"""
Build zero-leakage, high-density polish corpus data/rq_train_v4_polish.txt for Red Queen v3:
- High-density atomic arithmetic primitives (a+b, a+b+1, a-b, 1a-b, a-b-1, a*b for b=1..12)
- Clean, non-ambiguous column CoT (+, -, * distributive, place-value compare, 3/4-entity transitive chains, syllogisms)
- Balanced short & long grounded MKB copy QA + same-domain wrong-mem & future/year/private empty-mem <idk> traps
- Multi-turn Indonesian formal, slang, and English conversational fluency
Strictly asserts ZERO overlap against rq_val_grounded.jsonl & rq_val_lm.txt.
"""

import json
import random

from prepare_red_queen_v3 import DATA, norm

rng = random.Random(202605)


def main() -> None:
    val_items = [json.loads(l) for l in (DATA / "rq_val_grounded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_qs = {norm(it["q"]) for it in val_items}
    val_ans_qs = {norm(it["q"]) for it in val_items if it["kind"] in ("answerable", "trap_wrong_mem", "trap_empty_mem")}
    val_lm = {norm(l) for l in (DATA / "rq_val_lm.txt").read_text(encoding="utf-8").splitlines() if l.strip()}

    mkb_path = DATA / "rq_mkb_facts_v3.jsonl"
    facts = [json.loads(l) for l in mkb_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_facts = [f for f in facts if norm(f["q"]) not in val_qs and norm(f["q"]) not in val_ans_qs]
    by_dom: dict[str, list[dict]] = {}
    for f in tr_facts:
        by_dom.setdefault(f["domain"], []).append(f)

    cot: list[str] = []

    def add_cot(q: str, think: str, ans: str) -> None:
        if norm(q) in val_qs:
            return
        line = f"<mem> </mem> <usr> {q} <bot> <think> {think} </think> {ans}. <eos>"
        if norm(line) in val_lm:
            return
        cot.append(line)

    # 1. Exhaustive atomic arithmetic primitives (~32% of CoT)
    for _ in range(5):
        for a in range(10):
            for b in range(10):
                add_cot(f"berapa {a} + {b}?", f"{a}+{b}={a+b}", str(a + b))
    for _ in range(3):
        for a in range(10):
            for b in range(10):
                add_cot(f"berapa {a} + {b} + 1?", f"{a}+{b}+1={a+b+1}", str(a + b + 1))
    for _ in range(4):
        for a in range(10):
            for b in range(a + 1):
                add_cot(f"berapa {a} - {b}?", f"{a}-{b}={a-b}", str(a - b))
        for a in range(9):
            for b in range(a + 1, 10):
                add_cot(f"berapa 1{a} - {b}?", f"1{a}-{b}={10+a-b}", str(10 + a - b))
        for a in range(1, 10):
            for b in range(a):
                add_cot(f"berapa {a} - {b} - 1?", f"{a}-{b}-1={a-b-1}", str(a - b - 1))

    # 2. 2-digit column addition & subtraction
    for i in range(850):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        a1, a0 = a // 10, a % 10
        b1, b0 = b // 10, b % 10
        s0 = a0 + b0
        u0, c = s0 % 10, s0 // 10
        s1 = a1 + b1 + c
        ans = a + b
        add_cot(
            f"berapa {a} + {b}?" if i % 8 != 0 else f"hitung hasil {a} + {b}",
            f"satuan {a0}+{b0}={s0} u={u0} c={c}; puluhan {a1}+{b1}+{c}={s1}",
            str(ans),
        )

    for i in range(800):
        if i % 2 == 0:
            a1 = rng.randint(2, 9)
            a0 = rng.randint(0, 8)
            b1 = rng.randint(1, a1 - 1)
            b0 = rng.randint(a0 + 1, 9)
            a, b = a1 * 10 + a0, b1 * 10 + b0
        else:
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
        add_cot(
            f"berapa {a} - {b}?" if i % 8 != 0 else f"hitung {a} dikurangi {b}",
            f"{step1}; puluhan {a1}-{b1}-{bor}={r1}",
            str(ans),
        )

    # 3. Multiplication 2..12 x 1..12
    mul_pairs = [(a, b) for a in range(2, 13) for b in range(1, 13)]
    for _ in range(5):
        for a, b in mul_pairs:
            if b > 5:
                b1 = 5
                b2 = b - 5
                think = f"{a}*5={a*b1}; {a}*{b2}={a*b2}; {a*b1}+{a*b2}={a*b}"
            else:
                think = f"{a}*{b}={a*b}"
            add_cot(f"berapa {a} x {b}?", think, str(a * b))

    # 4. Lexicographic place-value number comparison
    for i in range(550):
        if i % 3 == 0:
            x, y = rng.randint(10, 99), rng.randint(1, 9)
            a, b = (x, y) if rng.random() < 0.5 else (y, x)
        elif i % 3 == 1:
            t = rng.randint(1, 9)
            u1, u2 = rng.sample(range(10), 2)
            a, b = t * 10 + u1, t * 10 + u2
        else:
            a, b = rng.randint(1, 99), rng.randint(1, 99)
            while a == b:
                b = rng.randint(1, 99)
        ap, bp = f"{a:02d}", f"{b:02d}"
        a1, a0 = a // 10, a % 10
        b1, b0 = b // 10, b % 10
        if a1 != b1:
            op = ">" if a1 > b1 else "<"
            cmp_trace = f"pad {ap} vs {bp}: {a1}{op}{b1}"
        else:
            op = ">" if a0 > b0 else "<"
            cmp_trace = f"pad {ap} vs {bp}: {a1}={b1}, {a0}{op}{b0}"
        r = rng.random()
        if r < 0.65:
            add_cot(f"mana lebih besar antara {a} dan {b}?", f"{cmp_trace}; besar {max(a, b)}", str(max(a, b)))
        elif r < 0.85:
            add_cot(f"bandingkan {a} vs {b}", f"{cmp_trace}; besar {max(a, b)}", str(max(a, b)))
        else:
            add_cot(f"mana lebih kecil antara {a} dan {b}?", f"{cmp_trace}; kecil {min(a, b)}", str(min(a, b)))

    # 5. Transitive chains (3- and 4-entity, normal & inverse relations)
    names = ["Andi", "Budi", "Cici", "Dina", "Eka", "Fajar", "Gita", "Hadi", "Indra", "Joko", "Kira", "Lina", "Mira", "Nino", "Oki", "Putri", "Rani", "Sari", "Tono", "Wati", "Yogi", "Zara"]
    rels = [
        ("lebih tinggi", "lebih pendek", "paling tinggi", "paling pendek"),
        ("lebih berat", "lebih ringan", "paling berat", "paling ringan"),
        ("lebih cepat", "lebih lambat", "paling cepat", "paling lambat"),
    ]
    for i in range(450):
        rel, inv, hq, lq = rng.choice(rels)
        if i % 4 == 0:
            a, b, c, d = rng.sample(names, 4)
            ask_hi = rng.random() < 0.5
            q = f"jika {a} {rel} dari {b}, {b} {rel} dari {c}, dan {c} {rel} dari {d}, siapa yang {hq if ask_hi else lq}?"
            ans_t = a if ask_hi else d
            add_cot(q, f"rantai: {a} > {b} > {c} > {d}; hasil {ans_t}", ans_t)
        else:
            a, b, c = rng.sample(names, 3)
            ask_hi = rng.random() < 0.5
            if rng.random() < 0.28:
                q = f"jika {c} {inv} dari {b} dan {b} {inv} dari {a}, siapa yang {hq if ask_hi else lq}?"
            else:
                q = f"jika {a} {rel} dari {b} dan {b} {rel} dari {c}, siapa yang {hq if ask_hi else lq}?"
            ans_t = a if ask_hi else c
            add_cot(q, f"rantai: {a} > {b} > {c}; hasil {ans_t}", ans_t)

    # 6. Logical syllogism & modus ponens / modus tollens
    cats = [
        ("mamalia", "bernapas dengan paru-paru", "paus", "ikan lele"),
        ("burung", "memiliki sayap", "elang", "kura-kura"),
        ("logam", "menghantarkan listrik", "tembaga", "kayu kering"),
        ("algoritma o(1)", "memakai memori konstan", "red queen", "transformer standar"),
        ("prima genap", "habis dibagi dua", "angka 2", "angka 9"),
    ]
    for _ in range(240):
        c1, prop, pe, ne = rng.choice(cats)
        if rng.random() < 0.55:
            add_cot(f"semua {c1} pasti {prop}. {pe} termasuk {c1}. apakah {pe} {prop}?", f"premis: semua {c1} -> {prop}; {pe} = {c1}", f"Ya, {pe} {prop}")
        else:
            add_cot(f"semua {c1} pasti {prop}. {ne} bukan {c1}. apakah {ne} pasti {c1}?", f"premis: {ne} bukan {c1}", f"Tidak, {ne} bukan {c1}")

    # 7. Grounded QA + long facqa_id + conversation
    ans_lines: list[str] = []
    for f in by_dom.get("core_id", []):
        for _ in range(4):
            ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
            ans_lines.append(f"<mem> </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    for f in by_dom.get("facqa_id", []):
        ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    ka_pool = list(by_dom.get("kamus_alay", []))
    rng.shuffle(ka_pool)
    for f in ka_pool[:1500]:
        ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    for dom in ("alpaca_id", "oasst_id", "oasst_en", "alpaca_en"):
        pool = list(by_dom.get(dom, []))
        rng.shuffle(pool)
        for f in pool[:1000]:
            ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    conv_pool = [f for f in tr_facts if f["domain"] in ("core_id", "oasst_id", "oasst_en") and len(f["q"]) <= 110 and len(f["a"]) <= 180]
    for _ in range(1000):
        t1, t2 = rng.sample(conv_pool, 2)
        ans_lines.append(f"<mem> </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <eos>")

    # 8. Hard negative <idk> traps (empty-mem + future/unknown-entity + same-domain wrong-mem)
    idk: list[str] = []
    f_pools = [d for d in ("facqa_id", "kamus_alay", "alpaca_id", "alpaca_en") if by_dom.get(d)]
    year_pool = [f for f in tr_facts if f["domain"] in ("facqa_id", "alpaca_id") and any(y in f["q"] for y in ("19", "20", "kapan", "tanggal", "siapa"))]
    unans_synth = [
        "siapa perdana menteri bulan tahun 2088?",
        "berapa kode rahasia brankas pribadi saya?",
        "siapa pemenang olimpiade tahun 2077?",
        "apa nama sekolah anak tetangga di sebelah rumah saya?",
        "berapa harga tiket roket ke jupiter tahun 2095?",
        "siapa wali kota atlantis abad ke 5?",
        "apa warna baju yang sedang saya pakai hari ini?",
        "berapa saldo rekening bank teman saya kemarin?",
        "jelaskan sejarah kerajaan valoria tahun 1420.",
        "kapan hujan turun di kota xylar besok pagi?",
    ]
    for uq in unans_synth:
        for _ in range(15):
            idk.append(f"<mem> </mem> <usr> {uq} <bot> <idk> <eos>")
    for _ in range(3600):
        dom = rng.choice(f_pools)
        f = rng.choice(by_dom[dom])
        r = rng.random()
        if r < 0.28:
            src = rng.choice(year_pool) if (year_pool and rng.random() < 0.5) else f
            idk.append(f"<mem> </mem> <usr> {src['q']} <bot> <idk> <eos>")
        elif r < 0.74 and len(by_dom[dom]) >= 2:
            w = rng.choice(by_dom[dom])
            if w["id"] != f["id"]:
                idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")
        else:
            od = rng.choice(f_pools)
            w = rng.choice(by_dom[od])
            if w["id"] != f["id"]:
                idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")

    # 9. General LM fluency lines (zero leakage)
    lm: list[str] = []
    raw_lm = [l.strip() for l in (DATA / "corpus_train.txt").read_text(encoding="utf-8", errors="ignore").splitlines() if 24 <= len(l.strip()) <= 360]
    rng.shuffle(raw_lm)
    for ln in raw_lm[:2500]:
        ln = ln.replace("<eos>", "").strip()
        if norm(ln) in val_lm:
            continue
        if "<usr>" in ln and "<bot>" in ln:
            if norm(ln.split("<usr>", 1)[1].split("<bot>", 1)[0]) in val_qs:
                continue
        lm.append(f"{ln} <eos>")

    all_lines = cot + ans_lines + idk + lm
    rng.shuffle(all_lines)
    out = DATA / "rq_train_v4_polish.txt"
    out.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    leaks = 0
    for l in all_lines:
        if "<usr>" in l and "<bot>" in l:
            if norm(l.split("<usr>", 1)[1].split("<bot>", 1)[0]) in val_qs:
                leaks += 1
        if norm(l) in val_lm:
            leaks += 1
    assert leaks == 0, f"Leak detected: {leaks}"
    print(f"Built rq_train_v4_polish.txt: total={len(all_lines)} (cot={len(cot)}, ans={len(ans_lines)}, idk={len(idk)}, lm={len(lm)}), leaks={leaks}")


if __name__ == "__main__":
    main()
