#!/usr/bin/env python3
"""
Build zero-leakage, balanced v5 reasoning & conversational polish corpus (data/rq_train_v5.txt)
and enrich core bilingual conversational/technical entries in rq_mkb_facts_v3.jsonl -> rq_mkb_v3.bin.
Strictly asserts ZERO overlap against data/rq_val_grounded.jsonl & data/rq_val_lm.txt.
"""

import json
import random
from pathlib import Path

from prepare_red_queen_v3 import DATA, norm

rng = random.Random(20261230)

EXTRA_CORE_FACTS = [
    ("core_id", "apa bedanya delta net dan transformer?", "transformer memakai attention penuh dan kv cache o(t) yang membesar seiring panjang konteks, sedangkan gated deltanet memakai state matriks tetap o(1) yang diperbarui berurutan lewat aturan delta dan refleksi householder."),
    ("core_id", "apa itu red queen?", "red queen adalah prototipe arsitektur hybrid 3:1 householder gated deltanet dengan sliding-window attention terbatas, neural copy-pointer, dan memori kode biner mkb 1024-bit yang hemat memori di cpu."),
    ("core_en", "explain briefly in english what binary code memory is", "binary code memory (mkb) encodes concepts into structured 1024-bit binary vectors so similarity search and symbolic binding run ultra-fast using xor and hardware popcount."),
    ("core_en", "what is red queen architecture?", "red queen combines 3:1 o(1)-state householder gated deltanet layers with a bounded rope window, a learned induction copy-pointer, and a 1024-bit binary code memory bank."),
    ("core_id", "bro gw bingung banget belajar ai dari nol, mulai dari mana ya?", "mulai pelan-pelan saja: kuasai dasar vektor dan matriks, pahami turunan serta gradien (backpropagation), lalu bangun model neural kecil di python atau rust sebelum masuk ke arsitektur besar."),
    ("core_id", "bagaimana cara belajar ai dari nol?", "pelajari aljabar linear dasar, probabilitas, fungsi aktivasi, dan algoritma adamw/backprop dengan uji gradien numerik agar setiap lapisan neural benar-benar terbukti belajar."),
    ("core_id", "apa itu modus tollens dan silogisme?", "silogisme menarik kesimpulan dari premis umum ke anggota himpunan, sedangkan modus tollens menyimpulkan penyangkalan premis awal ketika akibatnya terbukti tidak terjadi."),
]


def main() -> None:
    import re
    val_items = [json.loads(l) for l in (DATA / "rq_val_grounded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_qs = {norm(it["q"]) for it in val_items}
    val_ans_qs = {norm(it["q"]) for it in val_items if it["kind"] in ("answerable", "trap_wrong_mem", "trap_empty_mem")}
    val_lm = {norm(l) for l in (DATA / "rq_val_lm.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
    val_num_pairs = {
        tuple(int(x) for x in re.findall(r"\d+", it["q"]))
        for it in val_items if it["kind"] == "reasoning_cot"
    }

    mkb_path = DATA / "rq_mkb_facts_v3.jsonl"
    facts = [json.loads(l) for l in mkb_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_qs = {norm(f["q"]) for f in facts}
    next_id = max((int(f.get("id", 0)) for f in facts), default=0) + 1
    added = 0
    for dom, q, a in EXTRA_CORE_FACTS:
        if norm(q) not in existing_qs and norm(q) not in val_qs:
            facts.append({"id": next_id, "domain": dom, "q": q, "a": a})
            existing_qs.add(norm(q))
            next_id += 1
            added += 1
    if added > 0:
        with open(mkb_path, "w", encoding="utf-8") as f:
            for item in facts:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Added {added} clean bilingual/technical core facts -> rq_mkb_facts_v3.jsonl ({len(facts)} total)")

    tr_facts = [f for f in facts if norm(f["q"]) not in val_qs and norm(f["q"]) not in val_ans_qs]
    by_dom: dict[str, list[dict]] = {}
    for f in tr_facts:
        by_dom.setdefault(f["domain"], []).append(f)

    cot: list[str] = []

    def add_cot(q: str, think: str, ans: str, nums: tuple[int, ...] | None = None) -> None:
        if norm(q) in val_qs:
            return
        if nums is not None and nums in val_num_pairs:
            return
        line = f"<mem> </mem> <usr> {q} <bot> <think> {think} </think> {ans}. <eos>"
        if norm(line) in val_lm:
            return
        cot.append(line)

    # 1. Atomic addition & subtraction primitives (critical fix: explicit a-b-0 AND a-b-1 AND 1a-b)
    for _ in range(6):
        for a in range(10):
            for b in range(10):
                add_cot(f"berapa {a} + {b}?", f"{a}+{b}={a+b}", str(a + b), (a, b))
                add_cot(f"berapa {a} + {b} + 1?", f"{a}+{b}+1={a+b+1}", str(a + b + 1))

    for _ in range(12):
        for a in range(10):
            for b in range(a + 1):
                add_cot(f"berapa {a} - {b}?", f"{a}-{b}={a-b}", str(a - b), (a, b))
                add_cot(f"berapa {a} - {b} - 0?", f"{a}-{b}-0={a-b}", str(a - b))
        for a in range(9):
            for b in range(a + 1, 10):
                add_cot(f"berapa 1{a} - {b}?", f"1{a}-{b}={10+a-b}", str(10 + a - b), (10 + a, b))
        for a in range(1, 10):
            for b in range(a):
                add_cot(f"berapa {a} - {b} - 1?", f"{a}-{b}-1={a-b-1}", str(a - b - 1))

    # 2. 2-digit column addition
    for i in range(2000):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        a1, a0 = a // 10, a % 10
        b1, b0 = b // 10, b % 10
        s0 = a0 + b0
        u0, c = s0 % 10, s0 // 10
        s1 = a1 + b1 + c
        ans = a + b
        add_cot(
            f"berapa {a} + {b}?" if i % 6 != 0 else f"hitung hasil {a} + {b}",
            f"satuan {a0}+{b0}={s0} u={u0} c={c}; puluhan {a1}+{b1}+{c}={s1}",
            str(ans),
            (a, b),
        )

    # 3. 2-digit column subtraction (balanced 50% borrow / 50% non-borrow coverage)
    for i in range(2200):
        if i % 2 == 0:
            a1 = rng.randint(2, 9)
            a0 = rng.randint(0, 8)
            b1 = rng.randint(1, a1 - 1)
            b0 = rng.randint(a0 + 1, 9)
            a, b = a1 * 10 + a0, b1 * 10 + b0
        else:
            a1 = rng.randint(1, 9)
            a0 = rng.randint(0, 9)
            b1 = rng.randint(1, a1)
            b0 = rng.randint(0, a0)
            a, b = a1 * 10 + a0, b1 * 10 + b0
            if a == b:
                continue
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
        q = f"berapa {a} - {b}?" if i % 6 != 0 else f"hitung {a} dikurangi {b}"
        add_cot(q, f"{step1}; puluhan {a1}-{b1}-{bor}={r1}", str(ans), (a, b))

    # 4. Distributive multiplication sharing column-addition circuit weights with add
    mul_pairs = [(a, b) for a in range(2, 13) for b in range(1, 13)]
    for _ in range(22):
        for a, b in mul_pairs:
            p = a * b
            if b <= 5 or b == 10 or a == 10:
                think = f"{a}*{b}={p}"
            else:
                b1 = 10 if b > 10 else 5
                b2 = b - b1
                p1, p2 = a * b1, a * b2
                u1, u2 = p1 % 10, p2 % 10
                su = u1 + u2
                uc = su // 10
                t1, t2 = p1 // 10, p2 // 10
                st = t1 + t2 + uc
                think = f"{a}*{b1}={p1}; {a}*{b2}={p2}; satuan {u1}+{u2}={su} u={su%10} c={uc}; puluhan {t1}+{t2}+{uc}={st}"
            add_cot(f"berapa {a} x {b}?", think, str(p), (a, b))
            if rng.random() < 0.20:
                add_cot(f"hitung {a} dikali {b}", think, str(p), (a, b))

    # 5. Concise positional pad comparison ending directly on =res (no kiri=/kanan= operand echo)
    for i in range(2400):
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
            cmp_op = ">" if a1 > b1 else "<"
            cmp_trace = f"pad {ap} vs {bp}: {a1}{cmp_op}{b1}"
            a_gt_b = a1 > b1
        else:
            cmp_op = ">" if a0 > b0 else "<"
            cmp_trace = f"pad {ap} vs {bp}: {a1}={b1}, {a0}{cmp_op}{b0}"
            a_gt_b = a0 > b0
        r = rng.random()
        if r < 0.80:
            side = "kiri" if a_gt_b else "kanan"
            res = a if a_gt_b else b
            q = f"mana lebih besar antara {a} dan {b}?" if r < 0.62 else f"bandingkan {a} vs {b}"
            add_cot(q, f"{cmp_trace}; {side}={res}", str(res), (a, b))
        else:
            side = "kanan" if a_gt_b else "kiri"
            res = b if a_gt_b else a
            add_cot(f"mana lebih kecil antara {a} dan {b}?", f"{cmp_trace}; {side}={res}", str(res), (a, b))

    # 6. Sequential-clause transitive chains (avoids middle-entity self-copy & balances extreme inversion)
    names = ["Andi", "Budi", "Cici", "Dina", "Eka", "Fajar", "Gita", "Hadi", "Indra", "Joko", "Kira", "Lina", "Mira", "Nino", "Oki", "Putri", "Rani", "Sari", "Tono", "Wati", "Yogi", "Zara"]
    rels = [
        ("lebih tinggi", "lebih pendek", "paling tinggi", "paling pendek"),
        ("lebih berat", "lebih ringan", "paling berat", "paling ringan"),
        ("lebih cepat", "lebih lambat", "paling cepat", "paling lambat"),
        ("lebih besar", "lebih kecil", "paling besar", "paling kecil"),
        ("lebih tua", "lebih muda", "paling tua", "paling muda"),
    ]
    for i in range(2800):
        rel, inv, hq, lq = rng.choice(rels)
        ask_hi = (i % 5 in (0, 2))  # 40% high extreme, 60% low extreme to overcome prompt relation bias
        qword = hq if ask_hi else lq
        ujung = "kiri" if ask_hi else "kanan"
        if i % 4 == 0:
            a, b, c, d = rng.sample(names, 4)
            ans_t = a if ask_hi else d
            q = f"jika {a} {rel} dari {b}, {b} {rel} dari {c}, dan {c} {rel} dari {d}, siapa yang {qword}?"
            add_cot(q, f"tanya={qword} -> ujung {ujung}; pas1={a}>{b}; pas2={b}>{c}; pas3={c}>{d}; ujung={ans_t}", ans_t)
        else:
            a, b, c = rng.sample(names, 3)
            ans_t = a if ask_hi else c
            if i % 5 == 0:
                q = f"jika {c} {inv} dari {b} dan {b} {inv} dari {a}, siapa yang {qword}?"
            else:
                q = f"jika {a} {rel} dari {b} dan {b} {rel} dari {c}, siapa yang {qword}?"
            add_cot(q, f"tanya={qword} -> ujung {ujung}; pas1={a}>{b}; pas2={b}>{c}; ujung={ans_t}", ans_t)

    # 7. Deep Logical Deduction: Syllogism, Modus Ponens/Tollens, Disjunctive & Multi-step Math
    cats = [
        ("mamalia", "bernapas dengan paru-paru", "paus", "ikan lele"),
        ("burung", "memiliki sayap", "elang", "kura-kura"),
        ("logam", "menghantarkan listrik", "tembaga", "kayu kering"),
        ("logam", "menghantarkan panas", "aluminium", "plastik"),
        ("ikan", "bernapas dengan insang", "salmon", "kucing"),
        ("serangga", "memiliki enam kaki", "semut", "laba-laba"),
        ("planet", "mengorbit bintang", "bumi", "komet"),
        ("algoritma o(1)", "memakai memori konstan", "red queen", "transformer standar"),
        ("prima genap", "habis dibagi dua", "angka 2", "angka 9"),
        ("segitiga", "memiliki tiga sisi", "segitiga siku-siku", "persegi"),
        ("kendaraan listrik", "tidak memakai bensin", "mobil listrik", "sepeda motor bensin"),
        ("tumbuhan hijau", "melakukan fotosintesis", "pohon mangga", "jamur"),
    ]
    for _ in range(320):
        c1, prop, pe, ne = rng.choice(cats)
        kind = rng.random()
        if kind < 0.36:
            link = rng.choice(["termasuk", "adalah", "merupakan"])
            verb = rng.choice(["pasti ", ""])
            add_cot(
                f"semua {c1} {verb}{prop}. {pe} {link} {c1}. apakah {pe} {prop}?",
                f"premis: semua {c1} -> {prop}; {pe} adalah {c1}",
                f"Ya, {pe} {prop}",
            )
        elif kind < 0.66:
            add_cot(
                f"semua {c1} {prop}. {ne} bukan {c1}. apakah {ne} pasti {c1}?",
                f"premis: {ne} bukan {c1}; syarat tidak terpenuhi",
                f"Tidak, {ne} bukan {c1}",
            )
        elif kind < 0.84:
            add_cot(
                f"jika suatu benda {c1} maka pasti {prop}. diketahui {pe} adalah {c1}. apa kesimpulannya?",
                f"modus ponens: {pe} = {c1} -> {prop}",
                f"{pe} pasti {prop}",
            )
        else:
            add_cot(
                f"jika sesuatu {c1} maka {prop}. {ne} tidak {prop}. apakah {ne} termasuk {c1}?",
                f"modus tollens: tidak {prop} -> bukan {c1}",
                f"Tidak, {ne} bukan {c1}",
            )

    causal_rules = [
        ("hujan", "jalan basah", "sedang hujan", "jalan tidak basah"),
        ("lampu mati", "ruangan gelap", "lampu mati", "ruangan terang"),
        ("baterai habis", "ponsel mati", "baterai habis", "ponsel menyala"),
        ("suhu di bawah nol", "air membeku", "suhu di bawah nol", "air tetap cair"),
        ("kode bebas bug sintaks", "program terkompilasi", "kode bebas bug sintaks", "program gagal kompilasi"),
    ]
    for _ in range(320):
        p, q_cond, p_true, not_q = rng.choice(causal_rules)
        if rng.random() < 0.5:
            add_cot(
                f"jika {p} maka {q_cond}. sekarang {p_true}. apa yang terjadi?",
                f"modus ponens: {p} -> {q_cond}",
                f"Maka {q_cond}",
            )
        else:
            add_cot(
                f"jika {p} maka {q_cond}. {not_q}. apakah sedang {p}?",
                f"modus tollens: {not_q} -> tidak {p}",
                f"Tidak, tidak {p}",
            )

    # Multi-step 2-operation reasoning
    for i in range(700):
        a = rng.randint(5, 30)
        b = rng.randint(3, 25)
        c = rng.randint(2, a + b - 1)
        s = a + b
        ans = s - c
        add_cot(
            f"hitung ({a} + {b}) lalu kurangi {c}",
            f"tahap 1: {a}+{b}={s}; tahap 2: {s}-{c}={ans}",
            str(ans),
        )

    # 8. Grounded QA (<mem> ONLY non-empty for factual QA -> restores emptyMemAbstain ~100% & lifts facqa_id!)
    ans_lines: list[str] = []
    for f in by_dom.get("core_id", []) + by_dom.get("core_en", []):
        for _ in range(10):
            ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    for f in by_dom.get("facqa_id", []):
        for _ in range(2):
            ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    ka_pool = list(by_dom.get("kamus_alay", []))
    rng.shuffle(ka_pool)
    for f in ka_pool[:1800]:
        ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")
    for dom, lim in (("alpaca_id", 1800), ("oasst_id", 1500), ("oasst_en", 1000), ("alpaca_en", 1000)):
        pool = list(by_dom.get(dom, []))
        rng.shuffle(pool)
        for f in pool[:lim]:
            ans_lines.append(f"<mem> {f['a']} </mem> <usr> {f['q']} <bot> {f['a']} <eos>")

    # Multi-turn conversational pairs grounded in oasst_id / oasst_en / core_id (open chat & follow-ups)
    conv_pool = [f for f in tr_facts if f["domain"] in ("core_id", "core_en", "oasst_id", "oasst_en") and len(f["q"]) <= 110 and len(f["a"]) <= 180]
    for _ in range(1100):
        t1, t2 = rng.sample(conv_pool, 2)
        ans_lines.append(f"<mem> {t2['a']} </mem> <usr> {t1['q']} <bot> {t1['a']} <usr> {t2['q']} <bot> {t2['a']} <eos>")

    # 9. Hard negative <idk> traps (balanced wrong-mem per domain + empty-mem factual traps)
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
        "siapa gubernur koloni pluto tahun 2150?",
        "siapa presiden neptunus pada abad ke 22?",
        "siapa rektor universitas saturnus tahun 2091?",
        "siapa nama kucing peliharaan tetangga baru saya?",
        "berapa tinggi menara krystal di planet zeron?",
        "siapa menteri keuangan benua mu tahun 1901?",
    ]
    for uq in unans_synth:
        for _ in range(30):
            idk.append(f"<mem> </mem> <usr> {uq} <bot> <idk> <eos>")
    for _ in range(4400):
        dom = rng.choice(f_pools)
        f = rng.choice(by_dom[dom])
        r = rng.random()
        if r < 0.30:
            src = rng.choice(year_pool) if (year_pool and rng.random() < 0.5) else f
            idk.append(f"<mem> </mem> <usr> {src['q']} <bot> <idk> <eos>")
        elif r < 0.80 and len(by_dom[dom]) >= 2:
            w = rng.choice(by_dom[dom])
            if w["id"] != f["id"]:
                idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")
        else:
            od = rng.choice(f_pools)
            w = rng.choice(by_dom[od])
            if w["id"] != f["id"]:
                idk.append(f"<mem> {w['a']} </mem> <usr> {f['q']} <bot> <idk> <eos>")

    # 10. General bilingual LM fluency (ID formal, ID slang, EN, zero leakage)
    lm: list[str] = []
    raw_lm = [l.strip() for l in (DATA / "corpus_train.txt").read_text(encoding="utf-8", errors="ignore").splitlines() if 24 <= len(l.strip()) <= 360]
    rng.shuffle(raw_lm)
    for ln in raw_lm[:3200]:
        ln = ln.replace("<eos>", "").strip()
        if norm(ln) in val_lm:
            continue
        if "<usr>" in ln and "<bot>" in ln:
            if norm(ln.split("<usr>", 1)[1].split("<bot>", 1)[0]) in val_qs:
                continue
        lm.append(f"{ln} <eos>")

    all_lines = cot + ans_lines + idk + lm
    rng.shuffle(all_lines)
    out = DATA / "rq_train_v5.txt"
    out.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    leaks = 0
    for l in all_lines:
        if "<usr>" in l and "<bot>" in l:
            if norm(l.split("<usr>", 1)[1].split("<bot>", 1)[0]) in val_qs:
                leaks += 1
        if norm(l) in val_lm:
            leaks += 1
    assert leaks == 0, f"Leak detected: {leaks}"
    print(f"Built rq_train_v5.txt: total={len(all_lines)} (cot={len(cot)}, ans={len(ans_lines)}, idk={len(idk)}, lm={len(lm)}), leaks={leaks}")


if __name__ == "__main__":
    main()
