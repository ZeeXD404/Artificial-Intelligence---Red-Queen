#!/usr/bin/env python3
"""
Red Queen V4.1 Balanced Bilingual Curriculum Builder (v4.1.1 — empty-<mem> distribution fix).
Combines verified legal e-books prose, clean Indonesian/English dialogue & grounded QA
(INCLUDING empty-<mem> conversational/general answers matching generate_v4 inference!),
<think> multi-step reasoning traces, and <idk> abstention/wrong-mem honesty examples.
Enforces strict zero-leakage filtering against ALL val/test splits.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(".")
BOOKS_TRAIN = ROOT / "data/v4_corpus/splits/v4_train_books.txt"
V5_TRAIN = ROOT / "data/rq_train_v5.txt"
EVAL_LM = ROOT / "data/rq_val_lm.txt"
EVAL_BOOKS = ROOT / "data/v4_corpus/splits/v4_val_books.txt"
EVAL_GROUNDED = ROOT / "data/rq_val_grounded.jsonl"
EVAL_HOLDOUT = ROOT / "data/rq_test_v4_holdout.jsonl"
EVAL_BOOKS_TEST = ROOT / "data/v4_corpus/splits/v4_test_books.jsonl"

OUT_FILE = ROOT / "data/v4_corpus/splits/v4_1_train_curriculum.txt"
OUT_MANIFEST = ROOT / "data/v4_corpus/manifests/v4_1_curriculum_manifest.json"

BOILERPLATE_RE = re.compile(
    r"(open\s*assistant|assistant[- ]chan|as a large language model|as an ai language model|"
    r"as an artificial intelligence|openai|chatgpt|gpt-3|gpt-4|llama\b|anthropic|claude\b|"
    r"i am an ai|saya adalah model bahasa|sebagai model bahasa|sebagai ai\b)",
    re.IGNORECASE,
)

ID_WORD_RE = re.compile(
    r"\b(yang|dan|adalah|dengan|untuk|dari|pada|tidak|ini|itu|akan|dalam|sebagai|"
    r"bisa|dapat|saya|kamu|apa|bagaimana|siapa|mengapa|berapa|mana|lebih|kalau|"
    r"karena|tetapi|namun|merupakan|atau|jika|maka|bahwa|oleh|antara)\b",
    re.IGNORECASE,
)

USR_RE = re.compile(r"<usr>(.*?)(?:<bot>|$)", re.DOTALL)
MEM_RE = re.compile(r"^<mem>.*?</mem>\s*", re.DOTALL)


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_usr(line: str) -> str:
    m = USR_RE.search(line)
    if m:
        return m.group(1).strip()
    return ""


def collect_eval_sets() -> tuple[set[str], set[str], dict[str, int]]:
    eval_lines: set[str] = set()
    eval_qs: set[str] = set()
    counts: dict[str, int] = {}

    for path in (EVAL_LM, EVAL_BOOKS):
        if not path.exists():
            continue
        c = 0
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            eval_lines.add(norm_text(s))
            u = extract_usr(s)
            if u:
                eval_qs.add(norm_text(u))
            c += 1
        counts[str(path)] = c

    for path in (EVAL_GROUNDED, EVAL_HOLDOUT, EVAL_BOOKS_TEST):
        if not path.exists():
            continue
        c = 0
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            q = str(obj.get("q", "")).strip()
            if q:
                eval_qs.add(norm_text(q))
            exp = str(obj.get("expected", "")).strip()
            if len(exp) >= 24:
                eval_lines.add(norm_text(exp))
            c += 1
        counts[str(path)] = c

    return eval_lines, eval_qs, counts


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


def to_empty_mem(line: str) -> str:
    """Wrap or convert a clean conversational QA row to `<mem> </mem> <usr> ... <bot> ...`."""
    if line.startswith("<mem>"):
        body = MEM_RE.sub("", line).strip()
        return f"<mem> </mem> {body}"
    return f"<mem> </mem> {line.strip()}"


def is_self_contained_qa(line: str) -> bool:
    """Check if the question is answerable without the exact `<mem>` passage (safe for mem-dropout)."""
    u = extract_usr(line).lower()
    if any(p in u for p in (
        "berdasarkan teks", "from the passage", "from the text", "in the text",
        "based on the context", "rewrite the following", "berikut ini",
        "kalimat di atas", "teks di atas", "paragraf di atas", "kutipan",
    )):
        return False
    return True


def main() -> None:
    rng = random.Random(20260417)
    eval_lines, eval_qs, eval_counts = collect_eval_sets()

    dropped_boilerplate = 0
    dropped_leak = 0
    dropped_dup = 0
    seen_norm: set[str] = set()

    def is_clean(line: str) -> bool:
        nonlocal dropped_boilerplate, dropped_leak, dropped_dup
        if len(line) < 20:
            return False
        if "<bot>" not in line and "</hdr>" not in line:
            return False
        if BOILERPLATE_RE.search(line):
            dropped_boilerplate += 1
            return False
        nfull = norm_text(line)
        if nfull in eval_lines:
            dropped_leak += 1
            return False
        u = extract_usr(line)
        if u:
            nu = norm_text(u)
            if nu and len(nu) >= 6 and nu in eval_qs:
                dropped_leak += 1
                return False
        if nfull in seen_norm:
            dropped_dup += 1
            return False
        seen_norm.add(nfull)
        return True

    # 1. Verified legal e-books prose (ALL ID + balanced EN across categories)
    books_id: list[str] = []
    books_en_by_cat: dict[str, list[str]] = {}
    for raw in BOOKS_TRAIN.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or "</hdr>" not in line:
            continue
        if not is_clean(line):
            continue
        if "[ID |" in line:
            books_id.append(line)
        else:
            m = re.search(r"\[EN\s*\|\s*([^|\]]+)", line)
            cat = m.group(1).strip() if m else "General"
            books_en_by_cat.setdefault(cat, []).append(line)

    en_target = max(0, 6000 - len(books_id))
    books_en_sel: list[str] = []
    for cat in sorted(books_en_by_cat):
        rng.shuffle(books_en_by_cat[cat])
    cats = sorted(books_en_by_cat.keys())
    idx_map = {c: 0 for c in cats}
    while len(books_en_sel) < en_target:
        added = False
        for c in cats:
            if len(books_en_sel) >= en_target:
                break
            i = idx_map[c]
            arr = books_en_by_cat[c]
            if i < len(arr):
                books_en_sel.append(arr[i])
                idx_map[c] = i + 1
                added = True
        if not added:
            break
    books_sel = books_id + books_en_sel

    # 2. Clean dialogue, grounded QA, <think>, and <idk> from rq_train_v5.txt
    plain_id_nomem: list[str] = []
    plain_id_mem: list[str] = []
    plain_en_nomem: list[str] = []
    plain_en_mem: list[str] = []
    think_by_type: dict[str, list[str]] = {}
    idk_empty: list[str] = []
    idk_wrong_mem: list[str] = []

    for raw in V5_TRAIN.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or "<bot>" not in line:
            continue
        if not is_clean(line):
            continue
        if "<idk>" in line:
            if "<mem> </mem>" in line or "<mem>" not in line:
                idk_empty.append(line)
            else:
                idk_wrong_mem.append(line)
        elif "<think>" in line:
            t = classify_think(line)
            think_by_type.setdefault(t, []).append(line)
        else:
            id_hits = len(ID_WORD_RE.findall(line))
            has_mem = line.startswith("<mem>") and "<mem> </mem>" not in line
            if id_hits >= 2:
                if has_mem:
                    plain_id_mem.append(line)
                else:
                    plain_id_nomem.append(to_empty_mem(line))
            else:
                if has_mem:
                    plain_en_mem.append(line)
                else:
                    plain_en_nomem.append(to_empty_mem(line))

    rng.shuffle(plain_id_nomem)
    rng.shuffle(plain_id_mem)
    rng.shuffle(plain_en_nomem)
    rng.shuffle(plain_en_mem)
    rng.shuffle(idk_empty)
    rng.shuffle(idk_wrong_mem)
    for k in think_by_type:
        rng.shuffle(think_by_type[k])

    # Apply principled 40% mem-dropout on self-contained ID/EN QA so `<mem> </mem>` matches generate_v4!
    id_grounded_sel = plain_id_mem[:4200]
    id_open_sel = list(plain_id_nomem)
    id_mem_drop_count = 0
    for row in plain_id_mem[4200:]:
        if len(id_open_sel) >= 4200:
            break
        if is_self_contained_qa(row):
            id_open_sel.append(to_empty_mem(row))
            id_mem_drop_count += 1

    en_grounded_sel = plain_en_mem[:1800]
    en_open_sel = list(plain_en_nomem)
    en_mem_drop_count = 0
    for row in plain_en_mem[1800:]:
        if len(en_open_sel) >= 1600:
            break
        if is_self_contained_qa(row):
            en_open_sel.append(to_empty_mem(row))
            en_mem_drop_count += 1

    # Balanced `<think>` (3,000) and `<idk>` (2,600: majority wrong-mem so empty-mem != automatic <idk>!)
    think_target = 3000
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

    idk_empty_sel = idk_empty[:700]
    idk_wrong_sel = idk_wrong_mem[:1900]
    idk_sel = idk_empty_sel + idk_wrong_sel

    all_sel = (
        books_sel
        + id_grounded_sel
        + id_open_sel
        + en_grounded_sel
        + en_open_sel
        + think_sel
        + idk_sel
    )
    rng.shuffle(all_sel)

    # Independent post-build zero-leakage check
    leak_verify_hits = 0
    for line in all_sel:
        if norm_text(line) in eval_lines:
            leak_verify_hits += 1
        u = extract_usr(line)
        if u:
            nu = norm_text(u)
            if nu and len(nu) >= 6 and nu in eval_qs:
                leak_verify_hits += 1
    assert leak_verify_hits == 0, f"Leakage verification failed: {leak_verify_hits}"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(all_sel) + "\n"
    OUT_FILE.write_text(payload, encoding="utf-8")

    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    est_tokens = len(payload) // 4
    empty_mem_ans = sum(1 for l in all_sel if "<mem> </mem>" in l and "<idk>" not in l and "<think>" not in l)
    manifest = {
        "name": "Red Queen V4.1.1 Balanced Bilingual Curriculum (Empty-Mem Fixed)",
        "output_path": str(OUT_FILE),
        "sha256": sha,
        "total_lines": len(all_sel),
        "total_bytes": len(payload.encode("utf-8")),
        "est_bpe_tokens": est_tokens,
        "buckets": {
            "books_prose_id": len(books_id),
            "books_prose_en": len(books_en_sel),
            "id_grounded_mem": len(id_grounded_sel),
            "id_open_empty_mem": len(id_open_sel),
            "id_mem_dropout_added": id_mem_drop_count,
            "en_grounded_mem": len(en_grounded_sel),
            "en_open_empty_mem": len(en_open_sel),
            "en_mem_dropout_added": en_mem_drop_count,
            "think_reasoning": len(think_sel),
            "think_subtypes": dict(Counter(classify_think(l) for l in think_sel)),
            "idk_empty_mem": len(idk_empty_sel),
            "idk_wrong_mem": len(idk_wrong_sel),
            "idk_total": len(idk_sel),
            "total_empty_mem_normal_answers": empty_mem_ans,
        },
        "filtering": {
            "dropped_boilerplate": dropped_boilerplate,
            "dropped_eval_leak": dropped_leak,
            "dropped_duplicates": dropped_dup,
            "post_verify_leak_hits": leak_verify_hits,
        },
        "eval_sets_checked": eval_counts,
        "proportions_by_lines": {
            "books_prose": round(len(books_sel) / len(all_sel), 4),
            "id_grounded_qa": round(len(id_grounded_sel) / len(all_sel), 4),
            "id_open_empty_mem": round(len(id_open_sel) / len(all_sel), 4),
            "en_grounded_qa": round(len(en_grounded_sel) / len(all_sel), 4),
            "en_open_empty_mem": round(len(en_open_sel) / len(all_sel), 4),
            "think_reasoning": round(len(think_sel) / len(all_sel), 4),
            "idk_abstention": round(len(idk_sel) / len(all_sel), 4),
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
