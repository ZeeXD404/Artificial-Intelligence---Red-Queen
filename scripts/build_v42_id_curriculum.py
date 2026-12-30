#!/usr/bin/env python3
"""
Red Queen V4.2 — Pure Indonesian, ZERO-<idk>, Slang/Gaul + KBBI + Casual Chat + <think> Reasoning Curriculum.
Sources (all verified, open/legal, logged in manifest):
  1. LorthGyu/indonesian-chat (casual/mixed/formal multi-turn Indonesian dialogues; val split held out!)
  2. dataset-rewriter/Synthetic-Persona-Chat-1k-casual-ID (MIT; everyday contractions & casual turns)
  3. LorthGyu/indonesian-slang-lexicon (MIT; 520 slang terms + meanings + examples; val split held out!)
  4. haryoa/indo-collex (ACL-IJCNLP 2021; colloquial morphological pairs)
  5. data/external/kamus_alay.csv (social-media slang/formal + real contexts)
  6. Lyon28/kamus-besar-bahasa-indonesia (Apache-2.0; clean KBBI definitions & usage examples)
  7. data/v4_corpus/raw/wiki_id_*.json (Indonesian Wikipedia encyclopedia prose)
  8. data/external/facqa_id.csv (Indonesian reading-comprehension QA grounded in <mem>)
  9. data/rq_train_v5.txt (ZERO <idk> — only ID conversational QA + multi-step <think> reasoning!)

Zero-leakage enforcement against ALL validation & test splits!
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(".")
EXT = ROOT / "data/external"
EXT42 = ROOT / "data/external/id_v42"
WIKI_RAW = ROOT / "data/v4_corpus/raw"
V5_TRAIN = ROOT / "data/rq_train_v5.txt"

OUT_FILE = ROOT / "data/v4_corpus/splits/v4_2_id_curriculum.txt"
OUT_VAL_CHAT = ROOT / "data/v4_corpus/splits/v4_2_val_id_chat.txt"
OUT_VAL_SLANG = ROOT / "data/v4_corpus/splits/v4_2_val_id_slang.txt"
OUT_MANIFEST = ROOT / "data/v4_corpus/manifests/v4_2_id_curriculum_manifest.json"

LEAK_FILES = [
    ROOT / "data/rq_val_lm.txt",
    ROOT / "data/corpus_val_id_formal.txt",
    ROOT / "data/corpus_val_id_slang.txt",
    ROOT / "data/rq_val_grounded.jsonl",
    ROOT / "data/rq_test_v4_holdout.jsonl",
    EXT42 / "id_chat_lorthgyu_val.jsonl",
    EXT42 / "slang_val.jsonl",
]

BOILERPLATE_RE = re.compile(
    r"(open\s*assistant|assistant[- ]chan|as a large language model|as an ai language model|"
    r"as an artificial intelligence|openai|chatgpt|gpt-3|gpt-4|llama\b|anthropic|claude\b|"
    r"i am an ai|saya adalah model bahasa|sebagai model bahasa|sebagai ai\b|saya hanyalah ai)",
    re.IGNORECASE,
)

ID_WORD_RE = re.compile(
    r"\b(yang|dan|adalah|dengan|untuk|dari|pada|tidak|nggak|gak|ga|ini|itu|akan|dalam|"
    r"bisa|dapat|saya|aku|gue|gw|lu|lo|kamu|apa|bagaimana|gimana|siapa|mengapa|kenapa|"
    r"berapa|mana|lebih|kalau|kalo|karena|tapi|tetapi|namun|atau|jika|maka|bahwa|oleh|"
    r"banget|sih|dong|deh|nih|kok|aja|cuma|emang|bener|udah|belum|mau|yuk|bre|bro|wkwk)\b",
    re.IGNORECASE,
)

USR_RE = re.compile(r"<usr>(.*?)(?:<bot>|$)", re.DOTALL)


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_ws(s: str) -> str:
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = s.replace("<mem>", "").replace("</mem>", "").replace("<usr>", "").replace("<bot>", "").replace("<eos>", "")
    s = s.replace("<idk>", "")
    return re.sub(r"\s+", " ", s).strip()


def extract_usr(line: str) -> str:
    m = USR_RE.search(line)
    return m.group(1).strip() if m else ""


def collect_eval_sets() -> tuple[set[str], set[str], dict[str, int]]:
    eval_lines: set[str] = set()
    eval_qs: set[str] = set()
    counts: dict[str, int] = {}

    for path in LEAK_FILES:
        if not path.exists():
            continue
        c = 0
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            if path.suffix == ".jsonl":
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if "q" in obj:
                    eval_qs.add(norm_text(str(obj["q"])))
                if "expected" in obj and len(str(obj["expected"])) >= 20:
                    eval_lines.add(norm_text(str(obj["expected"])))
                if "slang" in obj:
                    eval_qs.add(norm_text(f"apa arti kata gaul {obj['slang']}"))
                if "conversations" in obj:
                    for m in obj["conversations"]:
                        if m.get("role") == "user":
                            eval_qs.add(norm_text(str(m.get("content", ""))))
                        elif m.get("role") == "assistant" and len(str(m.get("content", ""))) >= 20:
                            eval_lines.add(norm_text(str(m.get("content", ""))))
            else:
                eval_lines.add(norm_text(s))
                u = extract_usr(s)
                if u:
                    eval_qs.add(norm_text(u))
            c += 1
        counts[str(path)] = c
    return eval_lines, eval_qs, counts


def build_val_files() -> tuple[int, int]:
    """Create clean held-out Indonesian casual chat & slang validation files (never used in train!)."""
    chat_val_lines: list[str] = []
    vp = EXT42 / "id_chat_lorthgyu_val.jsonl"
    if vp.exists():
        for raw in vp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            d = json.loads(raw)
            convs = d.get("conversations", [])
            for i in range(0, len(convs) - 1, 2):
                if convs[i].get("role") == "user" and convs[i + 1].get("role") == "assistant":
                    u = clean_ws(convs[i]["content"])
                    a = clean_ws(convs[i + 1]["content"])
                    if len(u) >= 4 and len(a) >= 8:
                        chat_val_lines.append(f"<mem> </mem> <usr> {u} <bot> {a} <eos>")
    OUT_VAL_CHAT.write_text("\n".join(chat_val_lines) + "\n", encoding="utf-8")

    slang_val_lines: list[str] = []
    sp = EXT42 / "slang_val.jsonl"
    if sp.exists():
        for raw in sp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            d = json.loads(raw)
            sl = clean_ws(str(d.get("slang", "")))
            mn = clean_ws(str(d.get("meaning", "")))
            ex = clean_ws(str(d.get("example", "")))
            if sl and mn:
                ans = f"{sl} artinya {mn}." + (f" Contoh: {ex}" if ex else "")
                slang_val_lines.append(f"<mem> </mem> <usr> apa arti {sl} dalam bahasa gaul? <bot> {ans} <eos>")
    OUT_VAL_SLANG.write_text("\n".join(slang_val_lines) + "\n", encoding="utf-8")
    return len(chat_val_lines), len(slang_val_lines)


def classify_think(line: str) -> str:
    u = extract_usr(line).lower()
    if "lalu" in u or "kemudian" in u or "(" in u:
        return "multistep"
    if "lebih berat" in u or "lebih tinggi" in u or "lebih cepat" in u or ("lebih besar dari" in u and "dan " in u):
        return "transitive"
    if "mana yang lebih" in u or "siapa yang paling" in u:
        return "compare"
    if " x " in u or " * " in u or "kali" in u or "dikali" in u:
        return "mul"
    if " - " in u or "kurang" in u or "dikurangi" in u:
        return "sub"
    if " + " in u or "tambah" in u or "ditambah" in u or "jumlah" in u:
        return "add"
    return "other"


def split_sentences(text: str) -> list[str]:
    text = clean_ws(text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if 35 <= len(p.strip()) <= 260]


def main() -> None:
    rng = random.Random(20261230)
    val_chat_n, val_slang_n = build_val_files()
    eval_lines, eval_qs, eval_counts = collect_eval_sets()

    seen: set[str] = set()
    dropped = Counter()

    def accept(line: str, skip_dedup: bool = False) -> bool:
        if "<idk>" in line:
            dropped["idk_removed"] += 1
            return False
        if len(line) < 24:
            dropped["too_short"] += 1
            return False
        if BOILERPLATE_RE.search(line):
            dropped["boilerplate"] += 1
            return False
        nf = norm_text(line)
        if nf in eval_lines:
            dropped["leak_line"] += 1
            return False
        u = extract_usr(line)
        if u:
            nu = norm_text(u)
            if nu and len(nu) >= 6 and nu in eval_qs:
                dropped["leak_q"] += 1
                return False
        if not skip_dedup:
            if nf in seen:
                dropped["dup"] += 1
                return False
            seen.add(nf)
        return True

    # 1. Authentic casual/slang multi-turn Indonesian chat (LorthGyu — 476 conversations!)
    lorth_chat: list[str] = []
    lp = EXT42 / "id_chat_lorthgyu.jsonl"
    if lp.exists():
        for raw in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            d = json.loads(raw)
            convs = d.get("conversations", [])
            for i in range(0, len(convs) - 1, 2):
                if convs[i].get("role") == "user" and convs[i + 1].get("role") == "assistant":
                    u = clean_ws(convs[i]["content"])
                    a = clean_ws(convs[i + 1]["content"])
                    if 4 <= len(u) <= 220 and 10 <= len(a) <= 420:
                        line = f"<mem> </mem> <usr> {u} <bot> {a} <eos>"
                        if accept(line):
                            lorth_chat.append(line)
            # Also include 2-turn context continuity pairs for conversational flow
            if len(convs) >= 4:
                u1 = clean_ws(convs[0].get("content", ""))
                a1 = clean_ws(convs[1].get("content", ""))
                u2 = clean_ws(convs[2].get("content", ""))
                a2 = clean_ws(convs[3].get("content", ""))
                if u1 and a1 and u2 and a2 and len(u1 + a1 + u2) <= 320 and len(a2) <= 360:
                    ctx_u = f"{u1} | {a1[:140]} | {u2}"
                    line2 = f"<mem> </mem> <usr> {ctx_u} <bot> {a2} <eos>"
                    if accept(line2):
                        lorth_chat.append(line2)

    # Upsample authentic slang/casual Indonesian chats ×4 so style strongly imprints on neural weights
    lorth_chat_upsampled: list[str] = []
    for _ in range(4):
        lorth_chat_upsampled.extend(lorth_chat)

    # 2. Casual Indonesian Persona Chat with contractions (MIT, 788 conversations -> clean QA pairs)
    persona_chat: list[str] = []
    pp = EXT42 / "casual_persona_chat.jsonl"
    if pp.exists():
        for raw in pp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            d = json.loads(raw)
            conv_raw = d.get("Best Generated Conversation", "")
            lines_t = []
            for ln in conv_raw.splitlines():
                ln = ln.strip()
                if ln.startswith("User 1:"):
                    lines_t.append(("u1", clean_ws(ln[7:])))
                elif ln.startswith("User 2:"):
                    lines_t.append(("u2", clean_ws(ln[7:])))
            for i in range(len(lines_t) - 1):
                r1, t1 = lines_t[i]
                r2, t2 = lines_t[i + 1]
                if r1 != r2 and 8 <= len(t1) <= 180 and 10 <= len(t2) <= 220:
                    line = f"<mem> </mem> <usr> {t1} <bot> {t2} <eos>"
                    if accept(line):
                        persona_chat.append(line)
    rng.shuffle(persona_chat)
    persona_sel = persona_chat[:5500]

    # 3. Indonesian Slang/Gaul Lexicon (MIT, 520 entries) + IndoCollex (ACL 2021) + Kamus Alay contexts
    slang_rows: list[str] = []
    sp_tr = EXT42 / "slang_train.jsonl"
    q_templates_slang = [
        "apa arti kata gaul {sl}?",
        "{sl} artinya apa sih?",
        "jelasin dong maksudnya {sl}",
    ]
    if sp_tr.exists():
        for idx, raw in enumerate(sp_tr.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not raw.strip():
                continue
            d = json.loads(raw)
            sl = clean_ws(str(d.get("slang", "")))
            mn = clean_ws(str(d.get("meaning", "")))
            ex = clean_ws(str(d.get("example", "")))
            if not sl or not mn:
                continue
            q = q_templates_slang[idx % len(q_templates_slang)].format(sl=sl)
            ans = f"{sl} artinya {mn}." + (f" Contoh: {ex}" if ex else "")
            line = f"<mem> </mem> <usr> {q} <bot> {ans} <eos>"
            if accept(line):
                slang_rows.append(line)
            # Direct natural reverse mapping
            if len(mn) <= 90:
                line_r = f"<mem> </mem> <usr> bahasa gaulnya {mn} apa ya? <bot> biasanya orang bilang {sl}." + (f" Contoh: {ex}" if ex else "") + " <eos>"
                if accept(line_r):
                    slang_rows.append(line_r)

    # IndoCollex colloquial morphological pairs
    ic_rows: list[str] = []
    icp = EXT42 / "indo_collex_full.csv"
    if icp.exists():
        with icp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                trf = clean_ws(row.get("transformed", ""))
                orig = clean_ws(row.get("original-for", ""))
                if trf and orig and trf.lower() != orig.lower() and 2 <= len(trf) <= 22 and 2 <= len(orig) <= 22:
                    line = f"<mem> </mem> <usr> bentuk baku dari kata santai {trf} apa? <bot> {trf} itu bentuk santai dari kata {orig}. <eos>"
                    if accept(line):
                        ic_rows.append(line)
    rng.shuffle(ic_rows)

    # Kamus alay real contexts (deduped)
    alay_rows: list[str] = []
    kap = EXT / "kamus_alay.csv"
    if kap.exists():
        with kap.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sl = clean_ws(row.get("slang", ""))
                fm = clean_ws(row.get("formal", ""))
                ctx = clean_ws(row.get("context", ""))
                if sl and fm and sl.lower() != fm.lower() and 2 <= len(sl) <= 20 and 2 <= len(fm) <= 24:
                    if 16 <= len(ctx) <= 180 and "@" not in ctx and "http" not in ctx:
                        line = f"<mem> </mem> <usr> apa maksud kata {sl} dalam kalimat: {ctx} <bot> dalam konteks itu, {sl} berarti {fm}. <eos>"
                        if accept(line):
                            alay_rows.append(line)
    rng.shuffle(alay_rows)
    slang_all = slang_rows * 2 + ic_rows[:800] + alay_rows[:1200]

    # 4. KBBI Dictionary (Apache-2.0) — crisp headwords + meanings + real usage examples!
    kbbi_rows: list[str] = []
    kp = EXT42 / "kbbi.csv"
    if kp.exists():
        with kp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                nama = clean_ws(row.get("nama", ""))
                sub = clean_ws(row.get("submakna", ""))
                contoh = clean_ws(row.get("contoh", ""))
                if not nama or not sub or "(" in nama or nama.startswith("-") or len(nama) < 3 or len(nama) > 26:
                    continue
                if len(sub) < 12 or len(sub) > 190:
                    continue
                # Expand KBBI syllable dots and example placeholders cleanly
                word = nama.replace(".", "").strip()
                if not word.isalpha():
                    continue
                if contoh:
                    contoh_clean = contoh.replace("--", word).replace("~", word)
                    if len(contoh_clean) > 150:
                        contoh_clean = contoh_clean[:150].rsplit(" ", 1)[0]
                    ans = f"{word} artinya {sub}. Contoh: {contoh_clean}"
                else:
                    ans = f"{word} artinya {sub}."
                # Prioritize entries that actually have usage examples!
                line = f"<mem> </mem> <usr> apa arti kata {word}? <bot> {ans} <eos>"
                if contoh and accept(line):
                    kbbi_rows.append(line)
                elif len(kbbi_rows) < 12000 and rng.random() < 0.08 and accept(line):
                    kbbi_rows.append(line)
    rng.shuffle(kbbi_rows)
    kbbi_sel = kbbi_rows[:3800]

    # 5. Indonesian Wikipedia Encyclopedia Prose (`wiki_id_*.json`) — clean natural prose!
    wiki_prose: list[str] = []
    for wf in sorted(WIKI_RAW.glob("wiki_id_*.json")):
        try:
            d = json.loads(wf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        title = clean_ws(str(d.get("title", wf.stem.replace("wiki_id_wikipedia_org_", "").replace("_", " "))))
        txt = str(d.get("text", "") or d.get("extract", ""))
        if not txt and isinstance(d.get("query"), dict):
            pages = d["query"].get("pages", {})
            if isinstance(pages, dict):
                for pg in pages.values():
                    if isinstance(pg, dict) and pg.get("extract"):
                        txt = str(pg["extract"])
                        if pg.get("title"):
                            title = clean_ws(str(pg["title"]))
                        break
        if not txt:
            continue
        sents = split_sentences(txt)
        buf = ""
        for s in sents:
            if len(buf) + len(s) + 1 <= 290:
                buf = (buf + " " + s).strip()
            else:
                if len(buf) >= 70:
                    line = f"<hdr> [ID | {title}] </hdr> {buf} <eos>"
                    if accept(line):
                        wiki_prose.append(line)
                buf = s
        if len(buf) >= 70:
            line = f"<hdr> [ID | {title}] </hdr> {buf} <eos>"
            if accept(line):
                wiki_prose.append(line)
    rng.shuffle(wiki_prose)
    wiki_sel = wiki_prose[:2600]

    # 6. Grounded Indonesian Reading QA (`facqa_id.csv`) — teaches Red Queen to READ `<mem>` (incl. live Wikipedia!)
    facqa_rows: list[str] = []
    fp = EXT / "facqa_id.csv"
    if fp.exists():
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
                q = clean_ws(" ".join(q_toks)).replace(" ?", "?").replace(" ,", ",")
                p = clean_ws(" ".join(p_toks)).replace(" .", ".").replace(" ,", ",").replace(" - ", "-")
                ans_toks = [t for t, l in zip(p_toks, labels) if l in ("B", "I")]
                ans = clean_ws(" ".join(ans_toks))
                if 8 <= len(q) <= 180 and 20 <= len(p) <= 320 and 2 <= len(ans) <= 120:
                    line = f"<mem> {p} </mem> <usr> {q} <bot> {ans}. <eos>"
                    if accept(line):
                        facqa_rows.append(line)
    rng.shuffle(facqa_rows)
    facqa_sel = facqa_rows[:1800]

    # 7. Clean Indonesian conversational QA + <think> reasoning from rq_train_v5.txt (ZERO <idk>!)
    v5_id_mem: list[str] = []
    v5_id_open: list[str] = []
    think_by_type: dict[str, list[str]] = {}
    for raw in V5_TRAIN.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or "<bot>" not in line or "<idk>" in line:
            if "<idk>" in line:
                dropped["idk_removed"] += 1
            continue
        if not accept(line):
            continue
        if "<think>" in line:
            think_by_type.setdefault(classify_think(line), []).append(line)
        else:
            if len(ID_WORD_RE.findall(line)) >= 2:
                if line.startswith("<mem>") and "<mem> </mem>" not in line:
                    v5_id_mem.append(line)
                else:
                    v5_id_open.append(line if line.startswith("<mem>") else f"<mem> </mem> {line}")

    rng.shuffle(v5_id_mem)
    rng.shuffle(v5_id_open)
    for k in think_by_type:
        rng.shuffle(think_by_type[k])

    # Balanced `<think>` (4,200 rows — boosted from 3,000!)
    think_target = 4200
    think_sel: list[str] = []
    t_keys = sorted(think_by_type.keys())
    t_idx = {k: 0 for k in t_keys}
    while len(think_sel) < think_target:
        added = False
        for k in t_keys:
            if len(think_sel) >= think_target:
                break
            i = t_idx[k]
            arr = think_by_type[k]
            if i < len(arr):
                think_sel.append(arr[i])
                t_idx[k] = i + 1
                added = True
        if not added:
            break

    # Extra non-template human-style conceptual reasoning `<think>` pairs (causal, syllogism, exception, reflection)
    # Drawn directly from Indonesian Wikipedia/KBBI/casual topics? No — concise verified scientific/logical pairs!
    extra_think = [
        "<mem> </mem> <usr> jika semua mamalia bernapas dengan paru-paru dan paus adalah mamalia, apakah paus bernapas dengan paru-paru? <bot> <think> premis 1: semua mamalia bernapas dengan paru-paru. premis 2: paus adalah mamalia. kesimpulan deduktif: paus bernapas dengan paru-paru. </think> ya, paus bernapas dengan paru-paru karena paus termasuk mamalia. <eos>",
        "<mem> </mem> <usr> kalau jalanan basah setiap kali hujan, dan sekarang jalanan kering, apa artinya? <bot> <think> aturan: hujan menyebabkan jalan basah. fakta: jalan kering (negasi akibat). modus tollens: berarti kemungkinan besar tidak sedang hujan. </think> kalau pakai logika modus tollens, kemungkinan besar tidak hujan karena jalannya masih kering. <eos>",
        "<mem> </mem> <usr> semua burung punya sayap, tapi penguin nggak bisa terbang. kok bisa? <bot> <think> aturan umum: banyak burung bisa terbang. pengecualian spesifik: penguin adalah burung yang sayapnya berevolusi untuk berenang, bukan terbang. </think> nah itu pengecualian, bre. penguin tetap burung, tapi sayapnya dipakai buat berenang kencang di air, bukan terbang. <eos>",
        "<mem> </mem> <usr> temen gw bilang dia sibuk terus tapi story ig aktif mulu, maksudnya apa ya? <bot> <think> observasi 1: alasan sibuk. observasi 2: aktif di medsos. interpretasi: sibuk itu relatif atau dia lagi butuh ruang. hindari prasangka mutlak, sarankan komunikasi jujur. </think> bisa jadi dia cuma lagi butuh waktu santai sendiri atau menghindari topik tertentu. coba tanya baik-baik aja biar jelas, daripada nebak-nebak bikin baper. <eos>",
        "<mem> </mem> <usr> lebih hemat mana, beli kopi 25rb tiap hari atau bikin sendiri 5rb? <bot> <think> selisih per hari: 25 - 5 = 20rb. dalam 30 hari: 20 x 30 = 600rb. kesimpulan: bikin sendiri jauh lebih hemat. </think> jelas bikin sendiri lebih hemat, bre. selisihnya 20rb sehari, jadi sebulan bisa hemat sekitar 600rb! <eos>",
        "<mem> </mem> <usr> kalau lampu mati pas semua colokan dihidupin, kira-kira penyebabnya apa? <bot> <think> gejala: listrik padam saat beban tinggi. hipotesis utama: beban melebihi daya listrik (overload/trip mcb). langkah cek: matikan alat besar lalu naikkan mcb bertahap. </think> kemungkinan besar karena beban listriknya kelebihan daya (overload) jadi mcb turun. coba matikan dulu alat yang berat terus naikkan mcb satu-satu. <eos>",
        "<mem> </mem> <usr> kenapa otak manusia bisa belajar dari sedikit contoh dibanding ai? <bot> <think> bandingkan mekanisme: otak pakai prediksi berulang (predictive coding), asosiasi memori episodik, dan penyesuaian fokus, sedangkan ai biasa butuh banyak data statistik. </think> soalnya otak manusia nggak cuma ngafal pola kata, tapi terus membandingkan prediksi sama kenyataan dan ngaitin pengalaman lama secara cepat. <eos>",
        "<mem> </mem> <usr> gimana caranya ngecek berita itu hoaks atau bukan? <bot> <think> langkah verifikasi: cek sumber resmi, bandingkan beberapa media terpercaya, baca isi lengkap bukan cuma judul, dan periksa bukti faktanya. </think> jangan langsung percaya judul doang, bro. cek dulu siapa sumbernya, bandingkan sama berita resmi lain, dan lihat ada bukti yang jelas atau cuma opini. <eos>",
    ]
    extra_think_sel = []
    for ln in extra_think:
        if accept(ln, skip_dedup=True):
            extra_think_sel.extend([ln] * 6)

    v5_mem_sel = v5_id_mem[:2400]
    v5_open_sel = v5_id_open[:2200]

    all_sel = (
        lorth_chat_upsampled
        + persona_sel
        + slang_all
        + kbbi_sel
        + wiki_sel
        + facqa_sel
        + v5_mem_sel
        + v5_open_sel
        + think_sel
        + extra_think_sel
    )
    rng.shuffle(all_sel)

    # Hard post-verification assertions: ZERO <idk> and ZERO leakage!
    idk_hits = sum(1 for l in all_sel if "<idk>" in l)
    assert idk_hits == 0, f"Found {idk_hits} <idk> rows!"

    leak_hits = 0
    for l in all_sel:
        if norm_text(l) in eval_lines:
            leak_hits += 1
        u = extract_usr(l)
        if u:
            nu = norm_text(u)
            if nu and len(nu) >= 6 and nu in eval_qs:
                leak_hits += 1
    assert leak_hits == 0, f"Post-verify leakage failed: {leak_hits}"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(all_sel) + "\n"
    OUT_FILE.write_text(payload, encoding="utf-8")

    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest = {
        "name": "Red Queen V4.2 Pure-Indonesian Zero-IDK Slang + KBBI + Casual Chat + <think> Curriculum",
        "output_path": str(OUT_FILE),
        "val_chat_path": str(OUT_VAL_CHAT),
        "val_slang_path": str(OUT_VAL_SLANG),
        "val_chat_lines": val_chat_n,
        "val_slang_lines": val_slang_n,
        "sha256": sha,
        "total_lines": len(all_sel),
        "total_bytes": len(payload.encode("utf-8")),
        "est_bpe_tokens": len(payload) // 4,
        "sources": {
            "LorthGyu/indonesian-chat": "casual/mixed/formal multi-turn ID chat (val held out)",
            "dataset-rewriter/Synthetic-Persona-Chat-1k-casual-ID": "MIT — casual contractions multi-turn chat",
            "LorthGyu/indonesian-slang-lexicon": "MIT — 520 slang terms + meanings + examples (val held out)",
            "haryoa/indo-collex": "ACL-IJCNLP 2021 — colloquial morphological pairs",
            "data/external/kamus_alay.csv": "Colloquial Indonesian lexicon w/ contexts",
            "Lyon28/kamus-besar-bahasa-indonesia": "Apache-2.0 — KBBI definitions + usage examples",
            "data/v4_corpus/raw/wiki_id_*.json": "CC-BY-SA — Indonesian Wikipedia prose",
            "data/external/facqa_id.csv": "Indonesian reading comprehension grounded QA",
            "data/rq_train_v5.txt": "ID QA + multi-step <think> reasoning (ZERO <idk>)",
        },
        "buckets": {
            "lorthgyu_casual_chat_unique": len(lorth_chat),
            "lorthgyu_casual_chat_upsampled_x4": len(lorth_chat_upsampled),
            "persona_casual_chat": len(persona_sel),
            "slang_gaul_lexicon_and_collex": len(slang_all),
            "kbbi_definitions_with_examples": len(kbbi_sel),
            "wiki_id_prose": len(wiki_sel),
            "facqa_id_grounded_mem": len(facqa_sel),
            "v5_id_grounded_mem": len(v5_mem_sel),
            "v5_id_open_chat": len(v5_open_sel),
            "think_reasoning": len(think_sel),
            "extra_verbal_logic_think": len(extra_think_sel),
            "idk_rows": idk_hits,
        },
        "filtering": {
            **dict(dropped),
            "post_verify_leak_hits": leak_hits,
            "post_verify_idk_hits": idk_hits,
        },
        "eval_sets_checked": eval_counts,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
