#!/usr/bin/env python3
"""
Build clean, zero-leakage, zero-translationese Indonesian Conversational + Slang + KBBI
+ Thinking Mode (<think>...</think>) corpus and train 4,096-token Indonesian Byte-BPE.

Audited fixes over v1 corpus:
  1. Drops Synthetic-Persona-Chat translationese ("Aku suka...", "[user 1's name]") that caused mode collapse.
  2. Fixes `;` delimiter for kata_baku_tidak_baku.csv (recovers 1,450+ baku/tidak-baku pairs).
  3. Strips all HTML tags/entities from kbbi.csv (no <b>/<sup>/&lt; noise).
  4. Integrates tegar1kemang/indonesian-chat, LorthGyu/indonesian-slang-lexicon (520 slang entries),
     LorthGyu/indonesian-instructions, kamus_alay.csv (4,330+ slang words + social sentences),
     facqa_id.csv (reading comprehension <mem> grounding), and clean ShareGPT/Alpaca ID.
  5. Teaches genuine diverse Thinking Mode (<think>...</think>) across:
       - Reading comprehension (<mem> -> extract & verify -> answer)
       - Indonesian word problems, logic syllogisms, comparisons & multi-step arithmetic
       - Slang & language analysis
       - Honest epistemic check leading to <idk> when ungrounded facts are asked without <mem>
"""
import csv
import glob
import hashlib
import html
import json
import os
import random
import re
from collections import Counter

SEED = 20260502
random.seed(SEED)

OUT_DIR = "data/rq_v05"
os.makedirs(OUT_DIR, exist_ok=True)

SPECIALS = ["<eos>", "<usr>", "<bot>", "<mem>", "</mem>", "<idk>", "<think>", "</think>"]


def norm_ws(s: str) -> str:
    s = (s or "").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", s).strip()


def strip_html(s: str) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return norm_ws(s)


def has_toxic_or_junk(s: str) -> bool:
    if not s or len(s) < 3:
        return True
    if "```" in s or "http://" in s or "https://" in s or "www." in s:
        return True
    if re.search(r"(.)\1{5,}", s):
        return True
    low = s.lower()
    bad = [
        "cebong", "kampret", "kadrun", "bangsat", "anjing", "kontol", "memek",
        "ngentot", "goblok", "tolol", "sampah masyarakat", "musnahkan",
        "sebagai ai", "sebagai model bahasa", "openai", "chatgpt", "as an ai",
        "[user 1", "[user 2", "selamat datang! saya senang", "saya senang bisa membantu",
    ]
    return any(b in low for b in bad)


def fmt_turn(usr: str, bot: str, mem: str = "") -> str:
    u = norm_ws(usr)
    b = norm_ws(bot)
    m = norm_ws(mem)
    mem_part = f"<mem> {m} </mem>" if m else "<mem> </mem>"
    return f"{mem_part} <usr> {u} <bot> {b} <eos>"


def load_conv_jsonl(path: str, dedup_convs: bool = True):
    turns = []
    if not os.path.exists(path):
        return turns
    seen_conv = set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            conv = obj.get("conversations", [])
            if dedup_convs:
                sig = tuple((c.get("role"), norm_ws(c.get("content", ""))) for c in conv)
                if sig in seen_conv:
                    continue
                seen_conv.add(sig)
            hist = []
            for i in range(0, len(conv) - 1, 2):
                m_u, m_b = conv[i], conv[i + 1]
                if m_u.get("role") != "user" or m_b.get("role") != "assistant":
                    continue
                u = norm_ws(m_u.get("content", ""))
                b = norm_ws(m_b.get("content", ""))
                if not u or not b or len(u) > 240 or len(b) > 420:
                    continue
                if has_toxic_or_junk(u) or has_toxic_or_junk(b):
                    continue
                mem = " | ".join(hist[-2:]) if hist else ""
                turns.append(fmt_turn(u, b, mem[:180]))
                hist.append(f"U: {u[:85]}")
                hist.append(f"B: {b[:95]}")
    return turns


MODERN_SLANG_KEYS = {
    "santuy", "gabut", "mager", "baper", "gercep", "sat-set", "gaskeun", "kepo",
    "cuan", "healing", "ghosting", "red flag", "overthinking", "receh", "mantul",
    "bokek", "sabi", "kuy", "fomo", "no debat", "bucin", "halu", "julid", "mabar",
    "ambyar", "woles", "pansos", "cringe", "gamon", "spill",
}


def load_lorth_slang(path: str, with_think: bool = True):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sl = norm_ws(obj.get("slang", ""))
            mn = norm_ws(obj.get("meaning", ""))
            ex = norm_ws(obj.get("example", ""))
            if not sl or not mn or len(sl) > 28 or len(mn) < 10:
                continue
            if sl.lower() in MODERN_SLANG_KEYS:
                continue
            if mn.lower().startswith("menggantikan kata:") or "variasi ejaan" in mn.lower():
                continue
            ans = f"{sl} artinya {mn}."
            if with_think:
                rows.append(fmt_turn(
                    f"apa arti kata {sl} dalam bahasa gaul?",
                    f"<think> Arti istilah gaul {sl} dalam percakapan Indonesia adalah {mn[:90]}. </think> {ans}",
                ))
            rows.append(fmt_turn(f"maksudnya {sl} apa sih?", f"Kalau di obrolan santai, {sl} itu artinya {mn}."))
    return rows


def load_lorth_inst(path: str):
    rows = []
    if not os.path.exists(path):
        return rows
    seen = set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            inst = norm_ws(obj.get("instruction", ""))
            inp = norm_ws(obj.get("input", ""))
            out = norm_ws(obj.get("output", ""))
            if not inst or not out or has_toxic_or_junk(inst) or has_toxic_or_junk(out):
                continue
            if len(out) > 540:
                paras = [norm_ws(p) for p in obj.get("output", "").split("\n\n") if norm_ws(p)]
                out = paras[0][:500] if paras else out[:500]
            if len(out) > 540 or len(out) < 12:
                continue
            key = (inst, inp)
            if key in seen:
                continue
            seen.add(key)
            rows.append(fmt_turn(inst, out, inp[:180]))
    return rows


def is_list_or_robotic(u: str, b: str) -> bool:
    if re.search(r"^\s*1\.\s", b) or " 1. " in b[:30] or " 2. " in b:
        return True
    low_u = u.lower()
    low_b = b.lower()
    bad_u = [
        "terjemahkan", "buatlah daftar", "perintah sql", "kode python", "html",
        "javascript", "css", "json", "regex", "array", "tweet", "hashtag",
        "urutkan daftar", "kategorikan", "klasifikasikan", "translate",
        "write a ", "rewrite ", "given the", "sentence", "limerick",
    ]
    if any(k in low_u for k in bad_u):
        return True
    if low_b.startswith("salah satu ") or low_b.startswith("tentu, berikut adalah daftar"):
        return True
    # Filter mostly-English rows
    en_hits = sum(1 for w in [" the ", " and ", " is ", " are ", " with ", " that ", " your "] if w in (" " + low_b + " "))
    if en_hits >= 3:
        return True
    return False


def load_alpaca_and_sharegpt():
    pre_rows = []
    sft_rows = []
    # 1. Alpaca ID
    if os.path.exists("data/external/id_v5/alpaca_id.json"):
        with open("data/external/id_v5/alpaca_id.json", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        random.shuffle(data)
        for item in data:
            conv = item.get("conversations", [])
            if len(conv) < 2:
                continue
            u = norm_ws(conv[0].get("value", ""))
            b = norm_ws(conv[1].get("value", ""))
            if not (8 <= len(u) <= 180 and 12 <= len(b) <= 340):
                continue
            if has_toxic_or_junk(u) or has_toxic_or_junk(b):
                continue
            if is_list_or_robotic(u, b):
                continue
            line = fmt_turn(u, b)
            pre_rows.append(line)
            if len(sft_rows) < 6500:
                sft_rows.append(line)
            if len(pre_rows) >= 14000:
                break

    # 2. ShareGPT ID (only natural conversational turns)
    if os.path.exists("data/external/id_v5/sharegpt_id.json"):
        with open("data/external/id_v5/sharegpt_id.json", encoding="utf-8", errors="ignore") as f:
            sg = json.load(f)
        random.shuffle(sg)
        sg_count = 0
        for conv in sg:
            cs = conv.get("conversations", [])
            hist = []
            for i in range(0, len(cs) - 1, 2):
                u = norm_ws(cs[i].get("value", ""))
                b = norm_ws(cs[i + 1].get("value", ""))
                if not (8 <= len(u) <= 180 and 14 <= len(b) <= 360):
                    continue
                if has_toxic_or_junk(u) or has_toxic_or_junk(b) or is_list_or_robotic(u, b):
                    continue
                mem = " | ".join(hist[-2:]) if hist else ""
                line = fmt_turn(u, b, mem[:180])
                pre_rows.append(line)
                if sg_count < 1600:
                    sft_rows.append(line)
                    sg_count += 1
                hist.append(f"U: {u[:80]}")
                hist.append(f"B: {b[:90]}")
            if sg_count >= 1600:
                break
    return pre_rows, sft_rows


def load_slang_baku_kbbi():
    slang_qa = []
    baku_qa = []
    kbbi_pre = []
    social_chat = []

    # 1. Fixed semicolon-delimited kata_baku_tidak_baku.csv
    baku_path = "data/external/id_v5/kata_baku_tidak_baku.csv"
    if os.path.exists(baku_path):
        with open(baku_path, encoding="utf-8-sig", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("salah;"):
                    continue
                parts = line.split(";")
                if len(parts) < 2:
                    continue
                tdk = norm_ws(parts[0])
                baku = norm_ws(parts[1])
                if baku and tdk and baku.lower() != tdk.lower() and len(tdk) <= 28:
                    baku_qa.append(fmt_turn(
                        f"apa bentuk baku dari kata {tdk}?",
                        f"Bentuk bakunya adalah '{baku}', bukan '{tdk}'.",
                    ))

    # 2. kamus_alay.csv (4,330+ Indonesian slang terms + real colloquial contexts)
    alay_path = "data/external/kamus_alay.csv"
    if os.path.exists(alay_path):
        seen_pairs = set()
        seen_ctx = set()
        with open(alay_path, encoding="utf-8-sig", errors="ignore") as f:
            reader = csv.DictReader(f)
            for r in reader:
                sl = norm_ws(r.get("slang", ""))
                fm = norm_ws(r.get("formal", ""))
                ctx = norm_ws(re.sub(r"@\w+|#\w+", "", r.get("context", "")))
                if sl and fm and sl.lower() != fm.lower() and 2 <= len(sl) <= 20 and len(fm) <= 28:
                    if not re.search(r"[^a-zA-Z0-9\s\-]", sl):
                        key = (sl.lower(), fm.lower())
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            slang_qa.append(fmt_turn(
                                f"arti kata {sl} dalam bahasa gaul apa ya?",
                                f"Kata '{sl}' itu bentuk santai/gaul dari '{fm}'.",
                            ))
                if ctx and 22 <= len(ctx) <= 200 and not has_toxic_or_junk(ctx) and ctx not in seen_ctx:
                    seen_ctx.add(ctx)
                    social_chat.append(ctx + " <eos>")
        random.shuffle(slang_qa)
        random.shuffle(social_chat)

    # 3. Curated modern Indonesian slang (always present, rich varied phrasing)
    modern = [
        ("santuy", "santai, rileks, nggak usah terburu-buru atau panik."),
        ("gabut", "gaji buta atau lagi nggak ada kerjaan dan bosan."),
        ("mager", "malas gerak, lagi nggak pengen ngapa-ngapain."),
        ("baper", "bawa perasaan, gampang tersinggung atau terlalu serius nanggepin sesuatu."),
        ("gercep", "gerak cepat, langsung sigap ngerjain sesuatu."),
        ("sat-set", "kerja atau bergerak cepat, praktis, dan nggak pake lama."),
        ("gaskeun", "ayo lanjutkan, langsung kerjain atau berangkat sekarang."),
        ("kepo", "pengen tahu urusan orang lain atau lagi penasaran banget."),
        ("cuan", "untung atau pemasukan uang dari usaha atau kerjaan."),
        ("healing", "istirahat atau liburan sejenak buat nenangin pikiran biar nggak stres."),
        ("ghosting", "menghilang tiba-tiba tanpa kabar saat lagi chat-an atau dekat."),
        ("red flag", "tanda bahaya atau perilaku yang perlu diwaspadai dalam hubungan atau kerja."),
        ("overthinking", "mikirin sesuatu terlalu jauh dan berulang-ulang sampai bikin cemas."),
        ("receh", "humor atau hal sederhana yang tetap gampang bikin ketawa."),
        ("mantul", "mantap betul, alias keren atau bagus banget."),
        ("bokek", "lagi nggak punya uang atau dompet lagi menipis."),
        ("sabi", "kebalikan dari 'bisa', artinya bisa atau oke banget."),
        ("kuy", "kebalikan dari 'yuk', ajakan santai buat ngelakuin sesuatu bareng."),
        ("fomo", "takut ketinggalan tren atau momen seru yang lagi rame."),
        ("no debat", "udah pasti benar dan nggak perlu diperdebatkan lagi."),
        ("bucin", "budak cinta, terlalu tergila-gila sama pasangan sampai lupa hal lain."),
        ("halu", "berkhayal atau ngarep hal yang nggak realistis."),
        ("julid", "suka nyinyir atau ngomongin kejelekan orang lain."),
        ("mabar", "main bareng, biasanya dipakai pas ajak teman main game."),
        ("ambyar", "hancur berantakan, sering dipakai waktu patah hati atau kecewa berat."),
        ("woles", "santai aja, kebalikan dari selow."),
        ("pansos", "panjat sosial, cari perhatian biar ikut terkenal atau dianggap keren."),
        ("cringe", "terasa canggung atau bikin malu sendiri pas lihat atau dengar sesuatu."),
        ("gamon", "gagal move on, masih kepikiran mantan atau kejadian lama."),
        ("spill", "membocorkan atau menceritakan detail cerita biar orang lain tahu."),
    ]
    modern_qa = []
    for w, m in modern:
        modern_qa.append(fmt_turn(
            f"apa arti kata {w} dalam bahasa gaul?",
            f"<think> Istilah gaul {w} sering dipakai di obrolan anak muda Indonesia dan berarti {m} </think> Kata {w} dalam bahasa gaul artinya {m}",
        ))
        modern_qa.append(fmt_turn(f"{w} itu apa artinya?", f"Di bahasa gaul, kata {w} itu artinya {m}"))
        modern_qa.append(fmt_turn(f"maksudnya {w} apa sih?", f"Dalam obrolan santai, kata {w} berarti {m}"))
        modern_qa.append(fmt_turn(f"spill dong arti kata {w}", f"Kata {w} artinya {m}"))
        modern_qa.append(fmt_turn(f"kalau orang bilang {w} tuh maksudnya gimana?", f"Kalau ada yang bilang {w}, maksudnya itu {m}"))
    slang_qa = modern_qa * 7 + slang_qa[:320]

    # 4. Clean KBBI definitions (strictly stripped HTML!)
    kbbi_path = "data/external/id_v5/kbbi.csv"
    if os.path.exists(kbbi_path):
        with open(kbbi_path, encoding="utf-8-sig", errors="ignore") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        random.shuffle(rows)
        for r in rows[:9000]:
            w = norm_ws(re.sub(r"\d+$", "", r.get("word", ""))).strip("- ")
            arti = strip_html(r.get("arti", ""))
            arti = re.sub(r"^\d+\s*", "", arti)
            if 2 <= len(w) <= 24 and 15 <= len(arti) <= 180 and " " not in w and "http" not in arti:
                kbbi_pre.append(fmt_turn(f"apa arti kata {w} menurut KBBI?", f"Menurut KBBI, {w} berarti {arti}"))

    return slang_qa[:3600], baku_qa, kbbi_pre, social_chat[:4000]


def load_facqa_with_think(path: str):
    """Teaches real <mem> reading comprehension + <think> evidence checking."""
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
            q = norm_ws(" ".join(q_toks))
            p = norm_ws(" ".join(p_toks))
            ans = norm_ws(" ".join(t for t, l in zip(p_toks, labels) if l in ("B", "I")))
            if not q or not p or not ans or len(p) > 300 or len(ans) > 120:
                continue
            rows.append(fmt_turn(
                q,
                f"<think> Cek konteks memori: pertanyaan menanyakan '{q[:55]}'. Informasi yang cocok ditemukan: {ans}. </think> {ans}.",
                p,
            ))
    random.shuffle(rows)
    return rows


def load_wiki_grounding_with_think():
    """Teaches model to answer naturally from Wikipedia <mem> snippets AND abstain cleanly with <idk> when ungrounded."""
    qa_mem = []
    for p in sorted(glob.glob("data/v4_corpus/raw/wiki_id_*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
            title = norm_ws(d.get("title", ""))
            ext = norm_ws((d.get("extract", "") or d.get("text", "")).split("\n")[0])
            if title and 45 <= len(ext) <= 280:
                qa_mem.append(fmt_turn(
                    f"jelaskan singkat tentang {title}",
                    f"<think> Gunakan ringkasan terverifikasi di memori konteks tentang {title}. </think> {ext}",
                    ext,
                ))
        except Exception:
            pass
    if os.path.exists("data/external/id_v5/wiki_id_extra.jsonl"):
        with open("data/external/id_v5/wiki_id_extra.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    title = norm_ws(d.get("title", ""))
                    for para in d.get("extract", "").split("\n"):
                        para = norm_ws(para)
                        if 50 <= len(para) <= 280 and not para.startswith("="):
                            qa_mem.append(fmt_turn(
                                f"apa yang kamu ketahui tentang {title}?",
                                f"<think> Baca fakta dari konteks memori terkait {title}, lalu rangkum jelas. </think> {para}",
                                para,
                            ))
                            break
                except Exception:
                    pass
    return qa_mem


def build_diverse_math_logic_think(n_math=2400, n_logic=1600):
    """Diverse Indonesian Thinking Mode reasoning: place-value decomposition, arithmetic, comparisons, syllogisms."""
    rows = []
    names = ["Andi", "Budi", "Citra", "Dina", "Eko", "Fajar", "Gita", "Hadi", "Indra", "Joko", "Kira", "Lina", "Mira", "Nadia", "Raka", "Sari", "Tono", "Wati"]
    items = [("buku", 15000), ("kopi", 18000), ("pulpen", 5000), ("roti", 12000), ("mie", 14000), ("kaos", 55000)]

    # Systematic 2-digit place-value grounding so tok_emb learns tens & ones for all 10..99 tokens
    for n in range(10, 100):
        pn, un = (n // 10) * 10, n % 10
        rows.append(fmt_turn(
            f"pecah bilangan {n} menjadi puluhan dan satuan",
            f"<think> Bilangan {n} terdiri dari puluhan {pn} dan satuan {un}. </think> {n} = {pn} + {un}.",
        ))

    for _ in range(n_math):
        kind = random.randint(0, 4)
        if kind == 0:
            a, b = random.randint(4, 65), random.randint(4, 65)
            ua, ub = a % 10, b % 10
            pa, pb = (a // 10) * 10, (b // 10) * 10
            u_sum = ua + ub
            p_sum = pa + pb
            ans = a + b
            q = random.choice([f"berapa {a} + {b}?", f"hitung hasil {a} ditambah {b}", f"{a} + {b} sama dengan berapa?"])
            th = f"Hitung {a} + {b}: urai puluhan {pa} + {pb} = {p_sum}, lalu satuan {ua} + {ub} = {u_sum}, total {p_sum} + {u_sum} = {ans}."
            rows.append(fmt_turn(q, f"<think> {th} </think> Hasilnya {ans}."))
        elif kind == 1:
            a = random.randint(20, 99)
            b = random.randint(5, a - 1)
            ans = a - b
            q = random.choice([f"berapa {a} - {b}?", f"hitung {a} dikurangi {b}"])
            th = f"Kurangi bertahap: {a} - {b}. Cek balik: {ans} + {b} = {a}. Valid."
            rows.append(fmt_turn(q, f"<think> {th} </think> Jawabannya {ans}."))
        elif kind == 2:
            a, b = random.randint(2, 15), random.randint(2, 12)
            ans = a * b
            q = random.choice([f"berapa {a} x {b}?", f"hitung {a} dikali {b}"])
            th = f"Perkalian {a} kali {b}: {a} kelompok berisi {b} berjumlah {ans}."
            rows.append(fmt_turn(q, f"<think> {th} </think> {a} x {b} = {ans}."))
        elif kind == 3:
            item, price = random.choice(items)
            qty = random.randint(2, 5)
            total = (price // 1000) * qty
            paid = ((total // 50) + 1) * 50
            change = paid - total
            q = f"Budi beli {qty} {item} masing-masing {price//1000} ribu, bayar pakai uang {paid} ribu. Kembaliannya berapa ribu?"
            th = f"Harga total = {qty} x {price//1000} ribu = {total} ribu. Uang dibayar {paid} ribu, kembalian = {paid} - {total} = {change} ribu."
            rows.append(fmt_turn(q, f"<think> {th} </think> Kembaliannya {change} ribu."))
        else:
            a, b, c = random.randint(10, 45), random.randint(5, 30), random.randint(3, 18)
            s1 = a + b
            ans = s1 - c
            q = f"hitung ({a} + {b}) lalu kurangi {c}"
            th = f"Langkah 1: {a} + {b} = {s1}. Langkah 2: {s1} - {c} = {ans}."
            rows.append(fmt_turn(q, f"<think> {th} </think> Hasil akhirnya {ans}."))

    syllogism_bank = [
        ("mamalia", "bernapas dengan paru-paru", "paus"),
        ("mamalia", "bernapas dengan paru-paru", "kucing"),
        ("mamalia", "menyusui anaknya", "lumba-lumba"),
        ("burung", "memiliki bulu", "merpati"),
        ("burung", "memiliki bulu", "elang"),
        ("burung", "bertelur", "ayam"),
        ("ikan", "hidup di air", "tuna"),
        ("ikan", "bernapas dengan insang", "salmon"),
        ("logam", "menghantarkan panas", "tembaga"),
        ("logam", "menghantarkan panas", "besi"),
        ("logam", "menghantarkan listrik", "aluminium"),
        ("logam", "menghantarkan panas", "emas"),
        ("tumbuhan", "memerlukan cahaya matahari", "mangga"),
        ("buah", "mengandung vitamin", "jeruk"),
        ("buah", "berasal dari bunga", "apel"),
        ("kendaraan", "memiliki roda", "sepeda"),
        ("planet", "mengorbit matahari", "mars"),
        ("serangga", "memiliki enam kaki", "semut"),
    ]
    for _ in range(n_logic):
        kind = random.randint(0, 2)
        if kind == 0:
            n1, n2, n3 = random.sample(names, 3)
            adj, opp = random.choice([("lebih tinggi", "paling pendek"), ("lebih tua", "paling muda"), ("lebih berat", "paling ringan")])
            yang_opt = random.choice([f"siapa yang {opp}?", f"siapa {opp}?"])
            q = f"jika {n1} {adj} dari {n2} dan {n2} {adj} dari {n3}, {yang_opt}"
            th = f"Rantai urutan: {n1} paling {adj.split()[1]}, lalu {n2}, lalu {n3}. Maka yang {opp} adalah {n3}."
            rows.append(fmt_turn(q, f"<think> {th} </think> Yang {opp} adalah {n3}."))
        elif kind == 1:
            a = random.randint(11, 98)
            b = random.randint(11, 98)
            if a == b:
                b += 1
            ask_big = random.choice([True, False])
            if ask_big:
                ans = max(a, b)
                q = f"mana lebih besar antara {a} dan {b}?"
                th = f"Bandingkan puluhan dan satuannya antara {a} dan {b}: nilai yang lebih tinggi adalah {ans}."
                rows.append(fmt_turn(q, f"<think> {th} </think> Yang lebih besar adalah {ans}."))
            else:
                ans = min(a, b)
                q = f"mana lebih kecil antara {a} dan {b}?"
                th = f"Bandingkan {a} dan {b}: nilai yang lebih rendah adalah {ans}."
                rows.append(fmt_turn(q, f"<think> {th} </think> Yang lebih kecil adalah {ans}."))
        else:
            cat, prop, ex = random.choice(syllogism_bank)
            q = random.choice([
                f"semua {cat} {prop}. {ex} adalah {cat}. apakah {ex} {prop}?",
                f"semua {cat} {prop}, {ex} adalah {cat}. Apakah {ex} {prop}?",
            ])
            th = f"Premis umum: semua {cat} {prop}. Fakta khusus: {ex} termasuk {cat}. Jadi {ex} pasti {prop}."
            rows.append(fmt_turn(q, f"<think> {th} </think> Ya, karena {ex} termasuk {cat}, maka {ex} juga {prop}."))
    return rows


def build_epistemic_idk_and_chat():
    """Teaches clean epistemic <idk> abstention (with <think>, no <mem> literal tag inside output) ONLY on ungrounded trivia/private queries."""
    idk_prompts = [
        "siapa presiden mars tahun 2099?",
        "berapa nomor plat kendaraan saya hari ini?",
        "siapa pemenang piala dunia tahun 2042?",
        "apa kata sandi wifi tetangga sebelah?",
        "jam berapa kereta tujuan bandung berangkat besok pagi?",
        "siapa penemu telepon?",
        "siapa penemu bola lampu pijar?",
        "siapa penemu radio pertama kali?",
        "siapa pencipta pesawat terbang pertama?",
        "berapa populasi kota makassar tahun ini secara persis?",
        "berapa jumlah penduduk kota medan tahun 2024?",
        "siapa presiden amerika serikat tahun 1925?",
        "siapa perdana menteri jepang tahun 1972?",
        "apa ibukota negara madagaskar?",
        "apa ibukota negara islandia?",
        "tahun berapa menara eiffel selesai dibangun?",
        "kapan candi prambanan pertama kali didirikan secara pasti?",
        "siapa pelukis lukisan mona lisa?",
        "berapa jarak rata-rata bumi ke mars dalam kilometer?",
        "siapa pendiri perusahaan sony?",
        "siapa pendiri perusahaan nintendo?",
        "berapa tinggi gunung semeru dalam meter?",
        "berapa kedalaman palung mariana dalam meter?",
        "apa nama ibu kota negara kazakhstan sekarang?",
        "siapa penulis novel bumi manusia?",
        "siapa penulis novel laskar pelangi?",
        "berapa luas wilayah provinsi riau secara persis?",
        "siapa pemenang liga champions tahun 2038?",
        "berapa suhu di puncak gunung jayawijaya detik ini?",
        "siapa nama walikota surabaya tahun 1988?",
        "apa nomor rekening bank teman saya?",
        "kapan jembatan golden gate diresmikan?",
        "siapa penemu mesin uap pertama?",
        "siapa penemu kompas modern?",
        "berapa jumlah pulau di filipina secara pasti?",
        "apa nama makanan kesukaan tetangga saya?",
        "jam berapa pesawat dari jakarta ke bali mendarat besok?",
        "siapa peraih nobel fisika tahun 1994?",
        "siapa peraih nobel kimia tahun 2001?",
        "berapa berat molekul senyawa kompleks x-404?",
        "kapan hujan turun di kota xylar besok pagi?",
        "siapa nama kucing peliharaan tetangga baru saya?",
        "apa warna baju yang sedang saya pakai hari ini?",
        "berapa harga emas antam per gram hari ini?",
        "berapa kurs dolar terhadap rupiah detik ini?",
        "siapa gubernur bali pada tahun 1980?",
    ]
    idk_thinks = [
        "Pertanyaan ini membutuhkan fakta eksternal spesifik yang tidak tersedia di memori konteks saat ini, jadi saya tidak mengarang.",
        "Informasi spesifik yang ditanyakan tidak ada pada konteks memori maupun data umum terverifikasi di sesi ini.",
        "Ini menanyakan detail pribadi atau kejadian yang belum terjadi, sehingga paling aman menahan jawaban.",
        "Tanpa referensi data yang valid di memori aktif, menjawab langsung berisiko salah.",
    ]
    idk_rows = []
    for idx_q, q in enumerate(idk_prompts):
        idk_rows.append(fmt_turn(
            q,
            f"<think> {idk_thinks[idx_q % len(idk_thinks)]} </think> <idk>",
        ))

    # Positive grounded <mem> Q&A + multi-turn --history conversations (ensures <mem> triggers real comprehension, NOT <idk>!)
    grounded_mem_chat = [
        ("Red Queen versi 5 dirancang oleh ZeeXD404 pada tahun 2026 sebagai model neural hybrid bahasa Indonesia.",
         "kapan dan siapa yang merancang Red Queen?",
         "<think> Konteks memori menyebut perancang ZeeXD404 pada tahun 2026. </think> Red Queen versi 5 dirancang oleh ZeeXD404 pada tahun 2026 sebagai model neural hybrid bahasa Indonesia."),
        ("Konferensi Asia Afrika diadakan di Bandung pada tanggal 18 sampai 24 April 1955.",
         "kapan dan di mana konferensi Asia Afrika diadakan?",
         "<think> Konteks menyebutkan waktu 18 sampai 24 April 1955 dan tempat Bandung. </think> Konferensi Asia Afrika diadakan di Bandung pada tanggal 18 sampai 24 April 1955."),
        ("U: bro lagi gabut nih | B: Kalau lagi gabut coba dengerin musik santai atau jalan keluar cari angin bro.",
         "kalau lagi mager enaknya ngapain?",
         "Kalau lagi mager, nggak usah dipaksa berat dulu bro. Rebahan sambil dengerin podcast, minum air dingin, atau beresin hal kecil 5 menit juga udah lumayan bikin seger."),
        ("U: gue lagi capek banget tugas numpuk | B: Tarik napas dulu, pecah tugas jadi bagian kecil.",
         "terus mulai dari tugas yang mana dulu?",
         "Mulai dari tugas yang paling ringan atau deadline-nya paling dekat bro. Begitu satu kelar, biasanya semangat langsung naik buat lanjut ke tugas berikutnya."),
        ("U: kemarin gue begadang ngerjain laporan | B: Wah pasti ngantuk banget tuh hari ini.",
         "iya nih, biar nggak ngantuk pas siang gimana ya?",
         "Coba cuci muka pakai air dingin, minum air putih yang cukup, terus kena cahaya matahari atau jalan sebentar 5 menit biar badan bangun lagi."),
        ("Bandung dijuluki Kota Kembang dan dikenal dengan udara sejuk serta kuliner kreatifnya.",
         "apa julukan kota Bandung menurut catatan tersebut?",
         "<think> Dalam konteks memori tertulis Bandung dijuluki Kota Kembang. </think> Bandung dijuluki sebagai Kota Kembang."),
        ("Gated DeltaNet menyimpan memori asosiatif lewat pembaruan matriks rekuren dengan kompleksitas O(1) saat inferensi.",
         "bagaimana cara kerja memori di Gated DeltaNet?",
         "<think> Konteks menjelaskan Gated DeltaNet memakai pembaruan matriks rekuren berkecepatan O(1). </think> Gated DeltaNet menyimpan memori asosiatif lewat pembaruan matriks rekuren dengan kompleksitas O(1) saat inferensi."),
    ]
    grounded_rows = [fmt_turn(u, b, m) for m, u, b in grounded_mem_chat]

    natural_chat = [
        ("halo", "Halo! Ada yang lagi dipikirin atau mau ngobrol santai aja?"),
        ("hai", "Hai! Gimana harimu hari ini, lancar?"),
        ("halo bro apa kabar nih?", "Halo bro! Kabar baik nih, santai aja. Lu sendiri gimana hari ini?"),
        ("eh bro, lagi sibuk ga nih?", "Nggak sibuk kok bro, santai aja nih. Ada cerita atau pertanyaan apa?"),
        ("apa kabar?", "Baik banget! Kamu gimana kabarnya hari ini?"),
        ("p bro, lagi ngapain?", "Lagi santai aja nih bro. Lu ada rencana apa hari ini?"),
        ("lagi ngapain?", "Lagi santai sambil nunggu diajak ngobrol nih. Kamu lagi ngapain?"),
        ("bro lagi gabut nih, enaknya ngapain ya?", "Kalau lagi gabut, coba putar lagu favorit, jalan keluar bentar cari angin, atau nonton film pendek bro. Mau ngobrol topik seru aja?"),
        ("gue bosen banget di kosan sendirian, ngapain ya?", "Kalau lagi bosen di kosan, coba rapihin meja dikit biar suasananya ganti, seduh minuman hangat, atau jalan keluar cari udara segar bentar."),
        ("gue lagi stres banget tugas numpuk, saran dong", "<think> Pengguna lagi kewalahan karena banyak tugas. Saran terbaik: tenangkan diri dulu dan pecah tugas jadi langkah kecil. </think> Tarik napas dulu bro, jangan panik. Ambil satu tugas paling gampang, kerjain fokus 20 menit tanpa buka HP, baru istirahat bentar. Pelan-pelan beres kok."),
        ("apa yang sebaiknya dilakukan kalau lagi demam tinggi?", "<think> Demam tinggi butuh penurunan suhu aman, hidrasi, dan istirahat, serta pantau tanda bahaya medis. </think> Perbanyak minum air putih, kompres hangat di dahi atau ketiak, istirahat cukup, dan pakai pakaian tipis. Kalau demam lebih dari tiga hari atau disertai sesak dan kejang, segera periksa ke dokter."),
        ("hari ini capek banget abis kuliah seharian", "<think> Pengguna kelelahan setelah kuliah seharian, butuh empati dan saran pemulihan ringan. </think> Wajar banget sih capek abis kuliah seharian. Sekarang minum air putih dulu, mandi air hangat kalau bisa, terus istirahat santai tanpa mikirin tugas dulu."),
        ("banyak kerjaan bikin pusing, gimana cara aturnya?", "Coba tulis tiga hal paling mendesak dulu di kertas, kerjakan satu per satu selama 25 menit, lalu istirahat 5 menit biar fokus balik lagi."),
        ("capek banget hari ini kerjaan gak kelar-kelar", "Pelan-pelan aja, yang penting satu per satu beres. Jangan lupa minum air dan istirahat bentar biar kepala nggak ngebul."),
        ("susah tidur malem ini, overthinking terus", "Coba jauhkan HP 15 menit sebelum tidur, tarik napas pelan 4 detik lalu hembuskan, dan tulis hal yang bikin kepikiran biar kepala agak lega."),
        ("menurutmu biar ga overthinking terus gimana cara ngatasinnya?", "<think> Overthinking muncul saat pikiran berputar di hal yang belum tentu terjadi, perlu dipecah ke langkah nyata. </think> Tulis apa yang lagi dipikirin biar nggak muter terus di kepala, terus bedain mana yang bisa dikontrol sekarang dan mana yang belum perlu dipikirin malem ini."),
        ("makasih banyak ya bantuannya", "Sama-sama! Senang bisa bantu, kabari lagi aja kalau butuh teman diskusi."),
        ("terima kasih", "Sama-sama! Semoga harimu menyenangkan."),
        ("lu siapa sih?", "Gue Red Queen, model AI lokal yang dilatih khusus buat ngobrol bahasa Indonesia dengan luwes dan belajar bernalar."),
        ("siapa kamu?", "Saya Red Queen versi 5, model neural hybrid lokal yang dirancang buat ngobrol bahasa Indonesia secara alami dan bernalar."),
        ("selamat pagi", "Selamat pagi! Semoga aktivitasmu hari ini berjalan lancar dan penuh semangat."),
        ("selamat malam", "Selamat malam! Jangan begadang terlalu larut ya, istirahat biar besok segar lagi."),
        ("makan apa enaknya malem ini?", "Kalau lagi pengen yang hangat, nasi goreng atau soto ayam enak banget tuh. Kalau mau yang simpel bisa beli mie ayam deket rumah."),
        ("lagi badmood nih, kenapa ya?", "Wajar kok sesekali ngerasa badmood, apalagi kalau capek atau kurang istirahat. Coba dengerin musik santai atau keluar cari udara segar dulu."),
        ("weekend enaknya ngapain ya?", "Kalau lagi pengen santai, bisa nonton film, baca buku, atau nongkrong ngopi bentar bareng temen biar pikiran fresh lagi."),
        ("kasih motivasi buat belajar dong", "Mulai aja dari 15 menit tanpa distraksi bro. Bagian paling berat itu cuma memulainya, begitu jalan pasti kebawa fokusnya."),
        ("bingung nih mau mulai dari mana belajar pemrograman", "<think> Pemula butuh langkah awal yang sederhana agar tidak kewalahan. </think> Mulai dari dasar logika dan satu bahasa aja dulu, misalnya Python. Bikin proyek mini tiap hari 30 menit biar cepat kebayang alurnya."),
        ("kok hari ini rasanya cepet banget ya?", "Iya nih, kalau lagi sibuk atau asyik ngerjain sesuatu waktu emang berasa ngebut. Jangan lupa sempetin istirahat bentar."),
        ("kalau lagi hujan gini enaknya ngapain ya?", "Hujan emang paling pas ditemenin minuman hangat kayak teh atau kopi, sambil dengerin lagu santai atau nonton film."),
        ("gimana cara biar nggak males pas pagi?", "Begitu bangun langsung minum segelas air putih dan buka jendela biar kena cahaya pagi, habis itu gerak ringan 2 menit aja."),
    ]
    chat_rows = [fmt_turn(u, b) for u, b in natural_chat]
    return idk_rows, chat_rows, grounded_rows


def train_byte_bpe(corpus_lines, vocab_size=4096):
    print(f"[BPE] Training 4K Indonesian Byte-BPE from {len(corpus_lines)} clean lines...")
    word_freq = Counter()
    pat = re.compile(r" ?[A-Za-zÀ-ÿ0-9]+| ?[^\sA-Za-zÀ-ÿ0-9]+|\s+")
    special_re = re.compile("|".join(re.escape(s) for s in SPECIALS))
    for line in corpus_lines:
        for chunk in special_re.split(line):
            if not chunk:
                continue
            for m in pat.findall(chunk):
                b = m.encode("utf-8")
                if 1 <= len(b) <= 32:
                    word_freq[tuple(b)] += 1

    tokens = [[b + 8 for b in w] for w in word_freq.keys()]
    freqs = list(word_freq.values())
    pair_counts = Counter()
    pair_words = {}
    for wi, tok in enumerate(tokens):
        fr = freqs[wi]
        for j in range(len(tok) - 1):
            p = (tok[j], tok[j + 1])
            pair_counts[p] += fr
            pair_words.setdefault(p, set()).add(wi)

    n_merges = vocab_size - (8 + 256)
    merges = []
    for step in range(n_merges):
        if not pair_counts:
            break
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 2:
            break
        new_id = 264 + step
        merges.append([best_pair[0], best_pair[1], new_id])
        affected = list(pair_words.pop(best_pair, ()))
        del pair_counts[best_pair]
        a, b = best_pair
        for wi in affected:
            tok = tokens[wi]
            fr = freqs[wi]
            if len(tok) < 2:
                continue
            for j in range(len(tok) - 1):
                p = (tok[j], tok[j + 1])
                if p != best_pair:
                    pair_counts[p] -= fr
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                        pair_words.pop(p, None)
            out = []
            j = 0
            while j < len(tok):
                if j + 1 < len(tok) and tok[j] == a and tok[j + 1] == b:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(tok[j])
                    j += 1
            tokens[wi] = out
            for j in range(len(out) - 1):
                p = (out[j], out[j + 1])
                pair_counts[p] += fr
                pair_words.setdefault(p, set()).add(wi)
    return merges


def main():
    lorth_tr = load_conv_jsonl("data/external/id_v5/lorth_chat_train.jsonl", dedup_convs=True)
    lorth_va = load_conv_jsonl("data/external/id_v5/lorth_chat_val.jsonl", dedup_convs=True)
    tegar_tr = load_conv_jsonl("data/external/id_v5/tegar_chat.jsonl", dedup_convs=True)
    lorth_slang_tr = load_lorth_slang("data/external/id_v5/lorth_slang_train.jsonl", with_think=True)
    lorth_slang_va = load_lorth_slang("data/external/id_v5/lorth_slang_val.jsonl", with_think=True)
    lorth_inst_tr = load_lorth_inst("data/external/id_v5/lorth_inst_train.jsonl")
    lorth_inst_va = load_lorth_inst("data/external/id_v5/lorth_inst_val.jsonl")

    alp_pre, alp_sft = load_alpaca_and_sharegpt()
    slang_qa, baku_qa, kbbi_pre, social_chat = load_slang_baku_kbbi()
    facqa_all = load_facqa_with_think("data/external/facqa_id.csv")
    wiki_mem = load_wiki_grounding_with_think()
    math_logic_all = build_diverse_math_logic_think(n_math=2400, n_logic=1400)
    idk_rows, greetings, grounded_mem = build_epistemic_idk_and_chat()

    # Strictly disjoint splits: keep clean idk split in val_think, and build high-signal compact SFT (~8K lines)
    facqa_va, facqa_tr = facqa_all[:120], facqa_all[120:]
    math_va, math_tr = math_logic_all[:160], math_logic_all[160:]
    random.shuffle(idk_rows)
    idk_va = idk_rows[:20]
    idk_tr_pool = idk_rows[20:]

    val_casual = lorth_va + lorth_slang_va[:80] + lorth_inst_va[:40]
    val_think = math_va + facqa_va[:60] + idk_va
    random.shuffle(val_think)

    def usr_key(s):
        if "<usr>" in s and "<bot>" in s:
            return s.split("<usr>", 1)[1].split("<bot>", 1)[0].strip().lower()
        return s.strip().lower()

    val_keys = {usr_key(x) for x in (val_casual + val_think) if len(usr_key(x)) >= 10}
    val_hashes = {hashlib.sha1(x.encode("utf-8", "ignore")).digest() for x in (val_casual + val_think)}

    def clean_split(rows):
        out = []
        for r in rows:
            if hashlib.sha1(r.encode("utf-8", "ignore")).digest() in val_hashes:
                continue
            if usr_key(r) in val_keys:
                continue
            out.append(r)
        return out

    lorth_tr = clean_split(lorth_tr)
    tegar_tr = clean_split(tegar_tr)
    lorth_slang_tr = clean_split(lorth_slang_tr)
    alp_pre = clean_split(alp_pre)
    alp_sft = clean_split(alp_sft)
    facqa_tr = clean_split(facqa_tr)
    math_tr = clean_split(math_tr)
    idk_tr = clean_split(idk_tr_pool)

    # Balanced Stage 1 Pretrain
    pretrain = (
        lorth_tr * 5
        + tegar_tr * 6
        + lorth_slang_tr * 4
        + greetings * 16
        + grounded_mem * 12
        + alp_pre
        + slang_qa
        + baku_qa * 2
        + kbbi_pre
        + social_chat
        + facqa_tr * 2
        + wiki_mem * 4
        + math_tr
        + idk_tr * 10
    )
    random.shuffle(pretrain)

    # Clean, balanced Stage 2 SFT (~9.5K lines, unquoted slang + natural advice CoT + calibrated empty-<mem> <idk>)
    chat_sft = (
        lorth_tr * 3
        + tegar_tr * 4
        + lorth_slang_tr
        + lorth_inst_tr * 4
        + greetings * 10
        + grounded_mem * 12
        + alp_sft[:2800]
        + slang_qa[:1350]
        + baku_qa[:250]
        + facqa_tr[:1000]
        + wiki_mem * 6
        + math_tr[:1350]
        + idk_tr * 4
    )
    random.shuffle(chat_sft)

    random.shuffle(val_casual)
    val_id = val_casual[:200] + val_think[:120]
    random.shuffle(val_id)

    for name, rows in [
        ("pretrain.txt", pretrain),
        ("chat_sft.txt", chat_sft),
        ("val_casual.txt", val_casual[:260]),
        ("val_id.txt", val_id),
        ("val_think.txt", val_think),
    ]:
        p = os.path.join(OUT_DIR, name)
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(r + "\n")
        print(f"Wrote {p}: {len(rows)} lines ({os.path.getsize(p)/1024:.1f} KiB)")

    import sys
    bpe_txt = os.path.join(OUT_DIR, "bpe_4k.txt")
    if "--skip-bpe" in sys.argv and os.path.exists(bpe_txt):
        print(f"[BPE] Skipping BPE rebuild (--skip-bpe), preserving {bpe_txt}")
        vocab_count = 4096
    else:
        bpe_sample = (lorth_tr * 4 + tegar_tr * 4 + lorth_slang_tr * 3 + alp_sft + slang_qa[:2000] + facqa_tr + math_tr[:3000] + kbbi_pre[:3000])
        random.shuffle(bpe_sample)
        merges = train_byte_bpe(bpe_sample[:24000], vocab_size=4096)
        with open(bpe_txt, "w", encoding="utf-8") as f:
            f.write(f"4096 {len(merges)}\n")
            for a, b, nid in merges:
                f.write(f"{a} {b} {nid}\n")
        vocab_count = 8 + 256 + len(merges)

    manifest = {
        "lorth_chat_tr": len(lorth_tr),
        "tegar_chat_tr": len(tegar_tr),
        "lorth_slang_tr": len(lorth_slang_tr),
        "lorth_inst_tr": len(lorth_inst_tr),
        "alpaca_sharegpt_sft": len(alp_sft),
        "kamus_alay_qa": len(slang_qa),
        "baku_qa": len(baku_qa),
        "kbbi_clean": len(kbbi_pre),
        "facqa_cot": len(facqa_tr),
        "wiki_mem_cot": len(wiki_mem),
        "math_logic_cot": len(math_tr),
        "idk_epistemic": len(idk_tr),
        "pretrain_lines": len(pretrain),
        "chat_sft_lines": len(chat_sft),
        "val_casual_lines": len(val_casual[:260]),
        "val_id_lines": len(val_id),
        "val_think_lines": len(val_think),
        "bpe_vocab": vocab_count,
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
