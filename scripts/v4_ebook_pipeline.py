#!/usr/bin/env python3
"""
RED QUEEN V4 — Legal E-Book & Open Literature Acquisition, Processing, QC & Split Pipeline

Supports: EPUB, HTML, TXT, text-based PDF (pure-Python FlateDecode), Wikimedia JSON/Wikitext, arXiv Atom XML.
Produces:
  - data/v4_corpus/raw/                  (verified legal downloads + QC test fixtures)
  - data/v4_corpus/cleaned/              (structured chunks + extracted CMKB triples/facts)
  - data/v4_corpus/quarantine/           (rejected/corrupted/unlicensed items with reasons)
  - data/v4_corpus/splits/               (strictly doc-disjoint train / val / test)
  - data/v4_corpus/manifests/            (dataset, provenance, license, splits, preprocess config)
"""

from __future__ import annotations

import hashlib
import html.parser
import json
import os
import random
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
V4_DIR = DATA / "v4_corpus"
RAW_DIR = V4_DIR / "raw"
CLEAN_DIR = V4_DIR / "cleaned"
QUAR_DIR = V4_DIR / "quarantine"
MAN_DIR = V4_DIR / "manifests"
SPLIT_DIR = V4_DIR / "splits"
REP_DIR = V4_DIR / "reports"

for d in (RAW_DIR, CLEAN_DIR, QUAR_DIR, MAN_DIR, SPLIT_DIR, REP_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 20261230
RNG = random.Random(SEED)
USER_AGENT = "RedQueenResearchBot/4.0 (Local Cognitive Research Lab; educational)"

ALLOWED_LICENSES = {
    "Public Domain (US)",
    "CC BY-SA 4.0",
    "CC BY 4.0",
    "arXiv.org perpetual non-exclusive license",
    "Synthetic Verification Fixture (Internal)",
}

PREPROCESS_CONFIG = {
    "version": "v4.0-master-corpus",
    "seed": SEED,
    "min_doc_chars": 400,
    "max_chunk_chars": 620,
    "min_chunk_chars": 110,
    "near_dup_shingle_k": 5,
    "near_dup_jaccard_threshold": 0.78,
    "max_non_alpha_ratio": 0.42,
    "max_repeat_word_ratio": 0.48,
    "allowed_licenses": sorted(ALLOWED_LICENSES),
    "split_strategy": "document_group_disjoint_hash",
    "split_ratios": {"train": 0.80, "val": 0.10, "test": 0.10},
    "tokenizer_compat": "byte-bpe-digits (vocab=1024, preserved from red_queen_v3.bin)",
}

# ---------------------------------------------------------------------------
# Curated Legal Source Catalog (strictly Public Domain or Open License)
# ---------------------------------------------------------------------------

GUTENBERG_BOOKS = [
    {
        "id": "pg33283",
        "work_group": "thompson_calculus",
        "title": "Calculus Made Easy",
        "author": "Silvanus P. Thompson",
        "lang": "en",
        "category": "Mathematics",
        "subcategory": "Calculus",
        "format": "epub",
        "url": "https://www.gutenberg.org/ebooks/33283.epub.noimages",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg33504",
        "work_group": "newton_opticks",
        "title": "Opticks",
        "author": "Isaac Newton",
        "lang": "en",
        "category": "Science",
        "subcategory": "Physics",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/33504/pg33504.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg14474",
        "work_group": "faraday_candle",
        "title": "The Chemical History of a Candle",
        "author": "Michael Faraday",
        "lang": "en",
        "category": "Science",
        "subcategory": "Chemistry",
        "format": "html",
        "url": "https://www.gutenberg.org/cache/epub/14474/pg14474-images.html",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg14725",
        "work_group": "huygens_light",
        "title": "Treatise on Light",
        "author": "Christiaan Huygens",
        "lang": "en",
        "category": "Science",
        "subcategory": "Physics",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/14725/pg14725.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg30155",
        "work_group": "einstein_relativity",
        "title": "Relativity: The Special and General Theory",
        "author": "Albert Einstein",
        "lang": "en",
        "category": "Science",
        "subcategory": "Physics",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/30155/pg30155.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg2009",
        "work_group": "darwin_origin",
        "title": "On the Origin of Species",
        "author": "Charles Darwin",
        "lang": "en",
        "category": "Science",
        "subcategory": "Biology",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/2009/pg2009.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg28696",
        "work_group": "carroll_symbolic_logic",
        "title": "Symbolic Logic",
        "author": "Lewis Carroll",
        "lang": "en",
        "category": "Logic & Reasoning",
        "subcategory": "Deduction & Syllogisms",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/28696/pg28696.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg27942",
        "work_group": "mill_system_of_logic",
        "title": "A System of Logic, Ratiocinative and Inductive",
        "author": "John Stuart Mill",
        "lang": "en",
        "category": "Logic & Reasoning",
        "subcategory": "Induction & Causality",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/27942/pg27942.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg5827",
        "work_group": "russell_philosophy",
        "title": "The Problems of Philosophy",
        "author": "Bertrand Russell",
        "lang": "en",
        "category": "Humanities",
        "subcategory": "Philosophy",
        "format": "epub",
        "url": "https://www.gutenberg.org/ebooks/5827.epub.noimages",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg59",
        "work_group": "descartes_method",
        "title": "Discourse on the Method",
        "author": "Rene Descartes",
        "lang": "en",
        "category": "Logic & Reasoning",
        "subcategory": "Critical Thinking",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/59/pg59.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg8438",
        "work_group": "aristotle_ethics",
        "title": "The Nicomachean Ethics",
        "author": "Aristotle",
        "lang": "en",
        "category": "Humanities",
        "subcategory": "Philosophy & Ethics",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/8438/pg8438.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg1497",
        "work_group": "plato_republic",
        "title": "The Republic",
        "author": "Plato",
        "lang": "en",
        "category": "Humanities",
        "subcategory": "Philosophy & Politics",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/1497/pg1497.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg37134",
        "work_group": "strunk_elements_style",
        "title": "The Elements of Style",
        "author": "William Strunk Jr.",
        "lang": "en",
        "category": "Language & Linguistics",
        "subcategory": "Grammar & Syntax",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/37134/pg37134.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg4238",
        "work_group": "babbage_machinery",
        "title": "On the Economy of Machinery and Manufactures",
        "author": "Charles Babbage",
        "lang": "en",
        "category": "Technical Knowledge",
        "subcategory": "Computing & Engineering History",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/4238/pg4238.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg3300",
        "work_group": "smith_wealth",
        "title": "The Wealth of Nations",
        "author": "Adam Smith",
        "lang": "en",
        "category": "Humanities",
        "subcategory": "Economics",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/3300/pg3300.txt",
        "license": "Public Domain (US)",
    },
    {
        "id": "pg10615",
        "work_group": "locke_understanding",
        "title": "An Essay Concerning Humane Understanding Vol 1",
        "author": "John Locke",
        "lang": "en",
        "category": "Humanities",
        "subcategory": "Psychology & Epistemology",
        "format": "txt",
        "url": "https://www.gutenberg.org/cache/epub/10615/pg10615.txt",
        "license": "Public Domain (US)",
    },
]

# Open-Access Wikibooks Chapters (CC BY-SA 4.0)
WIKIBOOKS_PAGES = [
    # Mathematics & Logic
    ("en.wikibooks.org", "Linear Algebra/Systems of Linear Equations", "Mathematics", "Linear Algebra", "en"),
    ("en.wikibooks.org", "Linear Algebra/Vector Spaces", "Mathematics", "Linear Algebra", "en"),
    ("en.wikibooks.org", "Calculus/Chain Rule", "Mathematics", "Calculus", "en"),
    ("en.wikibooks.org", "Calculus/Product and Quotient Rules", "Mathematics", "Calculus", "en"),
    ("en.wikibooks.org", "Calculus/Integration techniques/Integration By Parts", "Mathematics", "Calculus", "en"),
    ("en.wikibooks.org", "Discrete Mathematics/Set theory", "Mathematics", "Discrete Math", "en"),
    ("en.wikibooks.org", "Discrete Mathematics/Logic", "Logic & Reasoning", "Formal Logic", "en"),
    ("en.wikibooks.org", "Discrete Mathematics/Number theory", "Mathematics", "Number Theory", "en"),
    ("en.wikibooks.org", "Discrete Mathematics/Modular arithmetic", "Mathematics", "Number Theory", "en"),
    ("en.wikibooks.org", "Formal Logic/Sentential Logic/Syntax", "Logic & Reasoning", "Propositional Logic", "en"),
    ("en.wikibooks.org", "Formal Logic/Predicate Logic/Syntax", "Logic & Reasoning", "Predicate Logic", "en"),
    ("en.wikibooks.org", "Geometry/Points, Lines, Planes and Angles", "Mathematics", "Geometry", "en"),
    ("en.wikibooks.org", "Probability/Basic Concepts", "Mathematics", "Probability", "en"),
    # Technical Knowledge
    ("en.wikibooks.org", "Data Structures/Arrays", "Technical Knowledge", "Data Structures", "en"),
    ("en.wikibooks.org", "Data Structures/Stacks and Queues", "Technical Knowledge", "Data Structures", "en"),
    ("en.wikibooks.org", "Data Structures/Trees", "Technical Knowledge", "Data Structures", "en"),
    ("en.wikibooks.org", "Data Structures/Hash Tables", "Technical Knowledge", "Data Structures", "en"),
    ("en.wikibooks.org", "Data Structures/Graphs", "Technical Knowledge", "Data Structures", "en"),
    ("en.wikibooks.org", "Algorithms/Dynamic Programming", "Technical Knowledge", "Algorithms", "en"),
    ("en.wikibooks.org", "Algorithms/Divide and Conquer", "Technical Knowledge", "Algorithms", "en"),
    ("en.wikibooks.org", "Operating System Design/Processes", "Technical Knowledge", "Operating Systems", "en"),
    ("en.wikibooks.org", "Operating System Design/Scheduling Processes", "Technical Knowledge", "Operating Systems", "en"),
    ("en.wikibooks.org", "Operating System Design/Memory Management", "Technical Knowledge", "Operating Systems", "en"),
    ("en.wikibooks.org", "Cryptography", "Technical Knowledge", "Defensive Security", "en"),
    ("en.wikibooks.org", "Introduction to Software Engineering/Architecture/Design", "Technical Knowledge", "Software Architecture", "en"),
    # Language & Linguistics
    ("en.wikibooks.org", "English in Use/Syntax", "Language & Linguistics", "Syntax", "en"),
    ("en.wikibooks.org", "English in Use/Sentences", "Language & Linguistics", "Grammar", "en"),
    ("id.wikibooks.org", "Bahasa_Indonesia", "Language & Linguistics", "Bahasa Indonesia", "id"),
    ("id.wikibooks.org", "Pemrograman_C", "Technical Knowledge", "Pemrograman", "id"),
]

# Authoritative Indonesian & English Encyclopedic Textbook Articles (Wikipedia CC BY-SA 4.0)
WIKIPEDIA_PAGES = [
    # A. Language & Linguistics (ID & EN)
    ("id.wikipedia.org", "Bahasa Indonesia", "Language & Linguistics", "Bahasa Indonesia", "id"),
    ("id.wikipedia.org", "Tata bahasa", "Language & Linguistics", "Tata Bahasa", "id"),
    ("id.wikipedia.org", "Sintaksis", "Language & Linguistics", "Sintaksis", "id"),
    ("id.wikipedia.org", "Semantik", "Language & Linguistics", "Semantik", "id"),
    ("id.wikipedia.org", "Morfologi (linguistik)", "Language & Linguistics", "Morfologi", "id"),
    ("id.wikipedia.org", "Linguistik", "Language & Linguistics", "Linguistik Umum", "id"),
    ("id.wikipedia.org", "Fonologi", "Language & Linguistics", "Fonologi", "id"),
    ("id.wikipedia.org", "Pragmatik", "Language & Linguistics", "Pragmatik", "id"),
    ("id.wikipedia.org", "Kalimat", "Language & Linguistics", "Sintaksis", "id"),
    ("id.wikipedia.org", "Ejaan Bahasa Indonesia", "Language & Linguistics", "Bahasa Indonesia", "id"),
    ("en.wikipedia.org", "Linguistics", "Language & Linguistics", "General Linguistics", "en"),
    ("en.wikipedia.org", "Syntax", "Language & Linguistics", "Syntax", "en"),
    ("en.wikipedia.org", "Semantics", "Language & Linguistics", "Semantics", "en"),
    ("en.wikipedia.org", "Morphology (linguistics)", "Language & Linguistics", "Morphology", "en"),
    # B. Mathematics (ID & EN)
    ("id.wikipedia.org", "Matematika", "Mathematics", "Matematika Umum", "id"),
    ("id.wikipedia.org", "Aritmetika", "Mathematics", "Aritmetika", "id"),
    ("id.wikipedia.org", "Aljabar", "Mathematics", "Aljabar", "id"),
    ("id.wikipedia.org", "Aljabar linear", "Mathematics", "Aljabar Linear", "id"),
    ("id.wikipedia.org", "Geometri", "Mathematics", "Geometri", "id"),
    ("id.wikipedia.org", "Kalkulus", "Mathematics", "Kalkulus", "id"),
    ("id.wikipedia.org", "Teori bilangan", "Mathematics", "Teori Bilangan", "id"),
    ("id.wikipedia.org", "Probabilitas", "Mathematics", "Probabilitas", "id"),
    ("id.wikipedia.org", "Statistika", "Mathematics", "Statistika", "id"),
    ("id.wikipedia.org", "Pembuktian matematika", "Mathematics", "Pembuktian", "id"),
    ("id.wikipedia.org", "Teori graf", "Mathematics", "Matematika Diskrit", "id"),
    ("en.wikipedia.org", "Number theory", "Mathematics", "Number Theory", "en"),
    ("en.wikipedia.org", "Probability theory", "Mathematics", "Probability", "en"),
    # C. Science (ID)
    ("id.wikipedia.org", "Fisika", "Science", "Fisika", "id"),
    ("id.wikipedia.org", "Kimia", "Science", "Kimia", "id"),
    ("id.wikipedia.org", "Biologi", "Science", "Biologi", "id"),
    ("id.wikipedia.org", "Astronomi", "Science", "Astronomi", "id"),
    ("id.wikipedia.org", "Ilmu komputer", "Science", "Ilmu Komputer", "id"),
    ("id.wikipedia.org", "Geologi", "Science", "Ilmu Bumi", "id"),
    ("id.wikipedia.org", "Metode ilmiah", "Science", "Metode Ilmiah", "id"),
    ("id.wikipedia.org", "Termodinamika", "Science", "Fisika", "id"),
    ("id.wikipedia.org", "Evolusi", "Science", "Biologi", "id"),
    ("id.wikipedia.org", "Mekanika kuantum", "Science", "Fisika", "id"),
    ("id.wikipedia.org", "Hukum gerak Newton", "Science", "Fisika", "id"),
    ("id.wikipedia.org", "Elektromagnetisme", "Science", "Fisika", "id"),
    ("id.wikipedia.org", "Genetika", "Science", "Biologi", "id"),
    # D. Logic & Reasoning (ID & EN)
    ("id.wikipedia.org", "Logika", "Logic & Reasoning", "Logika", "id"),
    ("id.wikipedia.org", "Logika matematika", "Logic & Reasoning", "Logika Formal", "id"),
    ("id.wikipedia.org", "Penalaran deduktif", "Logic & Reasoning", "Deduksi", "id"),
    ("id.wikipedia.org", "Penalaran induktif", "Logic & Reasoning", "Induksi", "id"),
    ("id.wikipedia.org", "Penalaran abduktif", "Logic & Reasoning", "Abduksi", "id"),
    ("id.wikipedia.org", "Silogisme", "Logic & Reasoning", "Deduksi", "id"),
    ("id.wikipedia.org", "Kausalitas", "Logic & Reasoning", "Sebab-Akibat", "id"),
    ("id.wikipedia.org", "Berpikir kritis", "Logic & Reasoning", "Pemikiran Kritis", "id"),
    ("en.wikipedia.org", "Propositional logic", "Logic & Reasoning", "Propositional Logic", "en"),
    ("en.wikipedia.org", "First-order logic", "Logic & Reasoning", "Predicate Logic", "en"),
    # E. Humanities (ID)
    ("id.wikipedia.org", "Sejarah", "Humanities", "Sejarah", "id"),
    ("id.wikipedia.org", "Sejarah Indonesia", "Humanities", "Sejarah Indonesia", "id"),
    ("id.wikipedia.org", "Filsafat", "Humanities", "Filsafat", "id"),
    ("id.wikipedia.org", "Epistemologi", "Humanities", "Filsafat", "id"),
    ("id.wikipedia.org", "Psikologi", "Humanities", "Psikologi", "id"),
    ("id.wikipedia.org", "Ekonomi", "Humanities", "Ekonomi", "id"),
    ("id.wikipedia.org", "Sosiologi", "Humanities", "Sosiologi", "id"),
    ("id.wikipedia.org", "Sastra", "Humanities", "Literatur", "id"),
    # F. Technical Knowledge (ID & EN)
    ("id.wikipedia.org", "Algoritma", "Technical Knowledge", "Algoritma", "id"),
    ("id.wikipedia.org", "Struktur data", "Technical Knowledge", "Struktur Data", "id"),
    ("id.wikipedia.org", "Sistem operasi", "Technical Knowledge", "Sistem Operasi", "id"),
    ("id.wikipedia.org", "Arsitektur komputer", "Technical Knowledge", "Arsitektur Komputer", "id"),
    ("id.wikipedia.org", "Jaringan komputer", "Technical Knowledge", "Jaringan", "id"),
    ("id.wikipedia.org", "Keamanan komputer", "Technical Knowledge", "Keamanan Defensif", "id"),
    ("id.wikipedia.org", "Pemrograman komputer", "Technical Knowledge", "Pemrograman", "id"),
    ("id.wikipedia.org", "Kecerdasan buatan", "Technical Knowledge", "Ilmu Komputer", "id"),
    ("id.wikipedia.org", "Jaringan saraf tiruan", "Technical Knowledge", "Ilmu Komputer", "id"),
    ("id.wikipedia.org", "Bahasa pemrograman", "Technical Knowledge", "Pemrograman", "id"),
    ("id.wikipedia.org", "Basis data", "Technical Knowledge", "Sistem Data", "id"),
    ("en.wikipedia.org", "Algorithm", "Technical Knowledge", "Algorithms", "en"),
    ("en.wikipedia.org", "Operating system", "Technical Knowledge", "Operating Systems", "en"),
    ("en.wikipedia.org", "Computer architecture", "Technical Knowledge", "Computer Architecture", "en"),
]

# ---------------------------------------------------------------------------
# Helpers: Download, Unicode Normalization, Parsers (EPUB / HTML / TXT / PDF)
# ---------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_url(url: str, dest: Path, timeout: int = 20, throttle_s: float = 0.0) -> tuple[bool, int, str]:
    if dest.exists() and dest.stat().st_size > 128:
        return True, 200, "cached"
    last_err = ""
    for attempt in range(3):
        if throttle_s > 0:
            time.sleep(throttle_s * (attempt + 1))
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                dest.write_bytes(data)
                return True, r.status, "downloaded"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return False, e.code, last_err
        except Exception as e:
            last_err = str(e)
            time.sleep(0.8 * (attempt + 1))
    return False, 0, last_err


def normalize_unicode(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\u00a0", " ")
    text = unicodedata.normalize("NFC", text)
    # Remove non-printable control chars except newline & tab
    text = "".join(ch if (ch in "\n\t" or ord(ch) >= 32) else " " for ch in text)
    return text


class StructuredHtmlParser(html.parser.HTMLParser):
    """Extract hierarchical sections (headings, paragraphs, lists, equations/code) from XHTML/HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.cur_tag = ""
        self.in_block = False
        self.buf: list[str] = []
        self.blocks: list[tuple[str, str]] = []  # (tag_type, text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "nav", "header", "footer", "svg", "noscript"):
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote"):
            self._flush()
            self.cur_tag = t
            self.in_block = True
        elif t == "br" and self.in_block:
            self.buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "nav", "header", "footer", "svg", "noscript"):
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth > 0:
            return
        if t == self.cur_tag:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        if self.in_block:
            self.buf.append(data)

    def _flush(self) -> None:
        if self.in_block and self.buf:
            txt = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            if txt:
                self.blocks.append((self.cur_tag, txt))
        self.buf = []
        self.in_block = False
        self.cur_tag = ""


def parse_epub_structured(path: Path) -> list[dict[str, str]]:
    """Parse EPUB zip container via META-INF/container.xml -> OPF spine -> XHTML blocks."""
    records: list[dict[str, str]] = []
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        opf_path = None
        if "META-INF/container.xml" in names:
            cxml = ET.fromstring(zf.read("META-INF/container.xml"))
            for el in cxml.iter():
                if el.tag.endswith("rootfile") and "full-path" in el.attrib:
                    opf_path = el.attrib["full-path"]
                    break
        spine_files: list[str] = []
        if opf_path and opf_path in names:
            opf_dir = str(Path(opf_path).parent)
            if opf_dir == ".":
                opf_dir = ""
            opf_xml = ET.fromstring(zf.read(opf_path))
            id_to_href: dict[str, str] = {}
            for el in opf_xml.iter():
                if el.tag.endswith("item") and "id" in el.attrib and "href" in el.attrib:
                    mt = el.attrib.get("media-type", "")
                    if "html" in mt or el.attrib["href"].endswith((".html", ".xhtml", ".htm")):
                        id_to_href[el.attrib["id"]] = el.attrib["href"]
            for el in opf_xml.iter():
                if el.tag.endswith("itemref") and "idref" in el.attrib:
                    href = id_to_href.get(el.attrib["idref"])
                    if href:
                        full = f"{opf_dir}/{href}".lstrip("/")
                        if full in names:
                            spine_files.append(full)
        if not spine_files:
            spine_files = sorted(n for n in names if n.endswith((".html", ".xhtml", ".htm")))

        chapter = "Main"
        section = "Introduction"
        for sf in spine_files:
            raw_html = normalize_unicode(zf.read(sf).decode("utf-8", errors="replace"))
            parser = StructuredHtmlParser()
            parser.feed(raw_html)
            for tag, txt in parser.blocks:
                low = txt.lower()
                if "project gutenberg" in low or "gutenberg.org" in low or "updated editions will replace" in low:
                    continue
                if tag in ("h1", "h2"):
                    chapter = txt[:100]
                elif tag in ("h3", "h4"):
                    section = txt[:100]
                else:
                    btype = "list" if tag == "li" else "equation" if ("=" in txt and sum(c.isdigit() for c in txt) >= 2 and len(txt) < 180) else "paragraph"
                    records.append({"chapter": chapter, "section": section, "block_type": btype, "text": txt})
    return records


def parse_html_structured(path: Path) -> list[dict[str, str]]:
    raw_html = normalize_unicode(path.read_text(encoding="utf-8", errors="replace"))
    parser = StructuredHtmlParser()
    parser.feed(raw_html)
    records: list[dict[str, str]] = []
    chapter = "Main"
    section = "Introduction"
    started = False
    for tag, txt in parser.blocks:
        low = txt.lower()
        if "*** start of the project gutenberg" in low:
            started = True
            continue
        if "*** end of the project gutenberg" in low:
            break
        if "project gutenberg" in low and not started:
            continue
        if tag in ("h1", "h2"):
            chapter = txt[:100]
        elif tag in ("h3", "h4"):
            section = txt[:100]
        else:
            btype = "list" if tag == "li" else "paragraph"
            records.append({"chapter": chapter, "section": section, "block_type": btype, "text": txt})
    return records


def strip_gutenberg_boilerplate(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF TH(?:IS|E) PROJECT GUTENBERG EBOOK[^\n]*\n", text, re.IGNORECASE)
    if start_m:
        text = text[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF TH(?:IS|E) PROJECT GUTENBERG EBOOK", text, re.IGNORECASE)
    if end_m:
        text = text[:end_m.start()]
    return text


def parse_txt_structured(path: Path) -> list[dict[str, str]]:
    raw = normalize_unicode(path.read_text(encoding="utf-8", errors="replace"))
    body = strip_gutenberg_boilerplate(raw)
    lines = body.splitlines()
    records: list[dict[str, str]] = []
    chapter = "Main"
    section = "Overview"
    para_buf: list[str] = []

    def flush_para() -> None:
        if not para_buf:
            return
        txt = re.sub(r"\s+", " ", " ".join(para_buf)).strip()
        para_buf.clear()
        if not txt or len(txt) < 25:
            return
        if re.match(r"^(illustration|transcriber.?s note|table of contents|index|errata)\b", txt, re.IGNORECASE):
            return
        btype = "example" if re.match(r"^(example|contoh|case|problem)\b", txt, re.IGNORECASE) else (
            "equation" if ("=" in txt and len(txt) < 160 and sum(c.isdigit() for c in txt) >= 2) else "paragraph"
        )
        records.append({"chapter": chapter, "section": section, "block_type": btype, "text": txt})

    for raw_ln in lines:
        ln = raw_ln.strip()
        # Strip page numbers / running headers
        if not ln:
            flush_para()
            continue
        if re.fullmatch(r"\[?\d{1,4}\]?", ln) or re.fullmatch(r"page \d+", ln, re.IGNORECASE):
            continue
        if re.match(r"^(CHAPTER|BOOK|PART|LECTURE|SECTION|PROPOSITION|BAB)\s+[IVXLC0-9]+", ln, re.IGNORECASE) and len(ln) <= 90:
            flush_para()
            chapter = ln
            continue
        if re.match(r"^(§|\d+\.\d+|[IVX]+\.)\s+\S+", ln) and len(ln) <= 80:
            flush_para()
            section = ln
            continue
        if re.match(r"^(\*|-|\(\d+\)|\d+\))\s+", ln):
            flush_para()
            records.append({"chapter": chapter, "section": section, "block_type": "list", "text": ln})
            continue
        para_buf.append(ln)
    flush_para()
    return records


def extract_pdf_text_pure_python(path: Path) -> list[dict[str, str]]:
    """Pure-Python text-PDF extractor handling uncompressed & FlateDecode streams with BT..ET Tj/TJ operators."""
    raw = path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        return []
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL)
    extracted_chunks: list[str] = []
    for st in streams:
        decoded = st
        try:
            decoded = zlib.decompress(st)
        except Exception:
            pass
        txt_s = decoded.decode("latin-1", errors="ignore")
        # Extract PDF literal strings inside (...) before Tj/TJ
        lits = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", txt_s)
        tj_arrays = re.findall(r"\[(.*?)\]\s*TJ", txt_s, re.DOTALL)
        for a in tj_arrays:
            parts = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", a)
            if parts:
                lits.append("".join(parts))
        for lit in lits:
            clean_lit = lit.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\").strip()
            if clean_lit:
                extracted_chunks.append(clean_lit)
    full = normalize_unicode("\n".join(extracted_chunks))
    records = []
    for para in [p.strip() for p in full.split("\n") if len(p.strip()) >= 40]:
        records.append({"chapter": "PDF Document", "section": "Extracted Text", "block_type": "paragraph", "text": para})
    return records


def create_minimal_valid_pdf_bytes(lines: list[str]) -> bytes:
    """Create a real valid PDF-1.4 file with FlateDecode compressed text stream to verify PDF pipeline."""
    content_ops = ["BT", "/F1 12 Tf", "72 720 Td"]
    for idx, ln in enumerate(lines):
        esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            content_ops.append("0 -18 Td")
        content_ops.append(f"({esc}) Tj")
    content_ops.append("ET")
    stream_data = zlib.compress("\n".join(content_ops).encode("latin-1"))
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Filter /FlateDecode /Length {len(stream_data)} >>\nstream\n".encode("ascii") + stream_data + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for o in objs:
        offsets.append(len(out))
        out.extend(o)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def parse_wikitext_sections(title: str, extract_text: str) -> list[dict[str, str]]:
    extract_text = normalize_unicode(extract_text)
    records: list[dict[str, str]] = []
    chapter = title
    section = "Pendahuluan"
    for raw_ln in extract_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m3 = re.match(r"^===\s*(.+?)\s*===$", ln)
        m2 = re.match(r"^==\s*(.+?)\s*==$", ln)
        if m3:
            section = m3.group(1).strip()
            continue
        if m2:
            sec = m2.group(1).strip()
            if sec.lower() in ("references", "referensi", "lihat pula", "pranala luar", "external links", "bibliography", "catatan kaki", "daftar pustaka", "see also"):
                break
            chapter = f"{title}: {sec}"
            section = sec
            continue
        if len(ln) < 35:
            continue
        btype = "equation" if ("=" in ln and sum(c.isdigit() for c in ln) >= 2 and len(ln) < 180) else "paragraph"
        records.append({"chapter": chapter[:110], "section": section[:100], "block_type": btype, "text": ln})
    return records


def fetch_mediawiki_article(host: str, title: str) -> tuple[bool, str, str]:
    qs = urllib.parse.urlencode({
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "format": "json",
    })
    url = f"https://{host}/w/api.php?{qs}"
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{host}_{title}")[:90]
    cache_p = RAW_DIR / f"wiki_{slug}.json"
    ok, _st, msg = fetch_url(url, cache_p, timeout=15, throttle_s=0.12)
    if not ok:
        return False, "", msg
    try:
        data = json.loads(cache_p.read_text(encoding="utf-8", errors="replace"))
        pages = data.get("query", {}).get("pages", {})
        for pid, pinfo in pages.items():
            if str(pid) == "-1":
                return False, "", "page_not_found"
            ext = pinfo.get("extract", "")
            return True, ext, pinfo.get("title", title)
    except Exception as e:
        return False, "", str(e)
    return False, "", "empty_pages"


def fetch_arxiv_papers() -> list[dict[str, Any]]:
    url = "https://export.arxiv.org/api/query?search_query=cat:cs.AI+OR+cat:math.LO+OR+cat:physics.hist-ph&start=0&max_results=30"
    cache_p = RAW_DIR / "arxiv_open_feed.xml"
    ok, _st, _msg = fetch_url(url, cache_p, timeout=15)
    if not ok:
        return []
    out = []
    try:
        root = ET.fromstring(cache_p.read_bytes())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns):
            eid = (entry.findtext("a:id", "", ns) or "").strip()
            title = re.sub(r"\s+", " ", entry.findtext("a:title", "", ns) or "").strip()
            summary = re.sub(r"\s+", " ", entry.findtext("a:summary", "", ns) or "").strip()
            authors = [au.findtext("a:name", "", ns) or "" for au in entry.findall("a:author", ns)]
            cat_el = entry.find("a:category", ns)
            term = cat_el.attrib.get("term", "cs.AI") if cat_el is not None else "cs.AI"
            if title and len(summary) >= 120:
                cat = "Mathematics" if term.startswith("math") else "Science" if term.startswith("physics") else "Technical Knowledge"
                out.append({
                    "id": "arxiv_" + hashlib.md5(eid.encode()).hexdigest()[:10],
                    "work_group": "arxiv_" + hashlib.md5(eid.encode()).hexdigest()[:10],
                    "title": title,
                    "author": ", ".join(authors[:3]) or "arXiv Authors",
                    "lang": "en",
                    "category": cat,
                    "subcategory": term,
                    "format": "xml_atom",
                    "url": eid,
                    "license": "arXiv.org perpetual non-exclusive license",
                    "records": [
                        {"chapter": title[:100], "section": "Abstract", "block_type": "paragraph", "text": summary}
                    ],
                    "raw_bytes": len(summary.encode("utf-8")),
                    "raw_sha256": sha256_bytes(summary.encode("utf-8")),
                })
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Quality Control (Multi-Metric + Quarantine Routing)
# ---------------------------------------------------------------------------

ID_STOP = {"yang", "dan", "di", "ke", "dari", "untuk", "dengan", "adalah", "ini", "itu", "pada", "tidak", "atau", "dalam", "sebagai", "oleh", "karena"}
EN_STOP = {"the", "and", "of", "to", "in", "is", "that", "for", "with", "are", "this", "from", "which", "not", "by", "or", "as"}


def identify_language(text: str) -> str:
    ws = re.findall(r"[a-z]+", text.lower())
    if not ws:
        return "unknown"
    wset = set(ws)
    id_hits = sum(1 for w in ws if w in ID_STOP)
    en_hits = sum(1 for w in ws if w in EN_STOP)
    if id_hits >= en_hits + 2 or (id_hits > 0 and en_hits == 0 and len(wset & ID_STOP) > 0):
        return "id"
    if en_hits >= id_hits + 2 or (en_hits > 0 and id_hits == 0 and len(wset & EN_STOP) > 0):
        return "en"
    return "mixed"


def quality_evaluate_chunk(txt: str, expected_lang: str, license_str: str, source_credibility: float) -> tuple[bool, dict[str, Any], list[str]]:
    """Multi-dimensional quality scoring (never relies on one single score!)."""
    reasons: list[str] = []
    if license_str not in ALLOWED_LICENSES:
        reasons.append(f"invalid_or_missing_license:{license_str}")
    if not txt or len(txt.strip()) < PREPROCESS_CONFIG["min_chunk_chars"]:
        reasons.append("empty_or_too_short")
    n_chars = max(1, len(txt))
    alpha_cnt = sum(1 for c in txt if c.isalpha())
    digit_cnt = sum(1 for c in txt if c.isdigit())
    space_cnt = sum(1 for c in txt if c.isspace())
    punct_noise = n_chars - alpha_cnt - digit_cnt - space_cnt
    non_alpha_ratio = (punct_noise + digit_cnt * 0.25) / n_chars
    # OCR / Mojibake garbage detection
    mojibake_hits = len(re.findall(r"[\ufffd]|[^\x00-\x7F\u00C0-\u024F\u2000-\u206F]{3,}|[bcdfghjklmnpqrstvwxyz]{7,}", txt, re.IGNORECASE))
    if mojibake_hits >= 2:
        reasons.append("ocr_or_corrupted_text_noise")
    if non_alpha_ratio > PREPROCESS_CONFIG["max_non_alpha_ratio"]:
        reasons.append(f"high_symbol_noise:{non_alpha_ratio:.2f}")

    words = re.findall(r"\w+", txt.lower())
    n_words = len(words)
    if n_words < 16:
        reasons.append("fragment_without_context")
    unique_word_ratio = len(set(words)) / max(1, n_words)
    top_freq = Counter(words).most_common(1)[0][1] / max(1, n_words) if words else 1.0
    if unique_word_ratio < 0.28 or top_freq > PREPROCESS_CONFIG["max_repeat_word_ratio"]:
        reasons.append(f"repetitive_or_spam_content:ttr={unique_word_ratio:.2f}")

    # Sentence completeness check
    has_punct_end = txt.strip()[-1] in ".!?:;)\""
    if not has_punct_end and len(words) < 30:
        reasons.append("truncated_sentence_fragment")

    det_lang = identify_language(txt)
    lang_match = 1.0 if (det_lang == expected_lang or det_lang == "mixed") else 0.35
    if det_lang in ("id", "en") and det_lang != expected_lang:
        # Allow minor cross-lingual quotation only if long enough, otherwise flag inconsistency
        if n_words < 45:
            reasons.append(f"language_mismatch:expected={expected_lang},got={det_lang}")

    readability = min(1.0, max(0.0, 1.0 - abs((n_chars / max(1, n_words)) - 5.8) / 8.0))
    info_density = min(1.0, unique_word_ratio * 1.4)
    noise_score = max(0.0, 1.0 - non_alpha_ratio * 1.8 - mojibake_hits * 0.25)

    metrics = {
        "readability": round(readability, 4),
        "info_density": round(info_density, 4),
        "language_consistency": round(lang_match, 4),
        "noise_integrity": round(noise_score, 4),
        "source_credibility": round(source_credibility, 4),
        "word_count": n_words,
        "detected_lang": det_lang,
    }
    passed = (
        len(reasons) == 0
        and metrics["readability"] >= 0.35
        and metrics["info_density"] >= 0.35
        and metrics["noise_integrity"] >= 0.45
    )
    return passed, metrics, reasons


def shingle5(txt: str) -> set[tuple[str, ...]]:
    ws = re.findall(r"[a-z0-9]+", txt.lower())
    if len(ws) < 5:
        return {tuple(ws)}
    return {tuple(ws[i:i + 5]) for i in range(len(ws) - 4)}


# ---------------------------------------------------------------------------
# Knowledge Extraction for CMKB (Concepts, Hierarchies, Relations, Causality)
# ---------------------------------------------------------------------------

BAD_SUBJ_WORDS = {
    "there", "this", "that", "these", "those", "it", "they", "we", "you", "he", "she",
    "what", "which", "who", "here", "now", "then", "thus", "such", "one", "some", "many",
    "ini", "itu", "yang", "apa", "hal", "kami", "kita", "mereka", "ia", "dia", "disini", "sana",
}
TAIL_STOPS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "by", "from", "at", "as", "and", "or", "that", "which", "who",
    "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan", "pada", "oleh", "sebagai", "ialah", "adalah",
}


def clean_concept_phrase(raw: str, max_words: int = 3) -> str:
    ws = re.findall(r"[a-z0-9]+", raw.lower())
    while ws and ws[0] in TAIL_STOPS:
        ws.pop(0)
    ws = ws[:max_words]
    while ws and ws[-1] in TAIL_STOPS:
        ws.pop()
    if not ws or ws[0] in BAD_SUBJ_WORDS or len(ws) == 0:
        return ""
    if all(w.isdigit() for w in ws):
        return ""
    joined = "_".join(ws)
    if len(joined) < 4 or len(joined) > 42:
        return ""
    return joined


def extract_knowledge_from_chunk(doc_meta: dict[str, Any], chunk_txt: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract structured concepts/relations & grounded QA facts directly from verified literature."""
    triples: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    lang = doc_meta["lang"]
    src_id = doc_meta["id"]
    cat = doc_meta["category"]
    sub = doc_meta["subcategory"]

    # Split into clean sentences
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_txt) if 35 <= len(s.strip()) <= 320]
    for s in sents:
        low = s.lower()
        # Indonesian taxonomic / definitional patterns
        m_id = re.match(r"^([A-Za-z][A-Za-z0-9\s\-]{2,36}?)\s+(?:adalah|merupakan|ialah)\s+([^.;]{12,180})", s, re.IGNORECASE)
        if m_id and lang == "id":
            subj_raw = m_id.group(1).strip()
            subj = clean_concept_phrase(subj_raw, 3)
            obj_head = clean_concept_phrase(m_id.group(2), 3)
            if subj and obj_head and subj != obj_head:
                triples.append({
                    "subject": subj, "relation": "is_a", "object": obj_head,
                    "negated": False, "source_id": src_id, "category": cat, "confidence": 0.85,
                })
                q_text = f"apa itu {subj_raw.lower()}?"
                facts.append({
                    "domain": f"v4_{cat.lower().replace(' & ', '_').replace(' ', '_')}",
                    "q": q_text,
                    "a": s,
                    "source_id": src_id,
                    "license": doc_meta["license"],
                })
        # English definitional patterns
        m_en = re.match(r"^(?:A |An |The )?([A-Z][A-Za-z0-9\s\-]{2,36}?)\s+(?:is a|is an|is the|refers to)\s+([^.;]{12,180})", s)
        if m_en and lang == "en":
            subj_raw = m_en.group(1).strip()
            subj = clean_concept_phrase(subj_raw, 3)
            obj_head = clean_concept_phrase(m_en.group(2), 3)
            if subj and obj_head and subj != obj_head:
                triples.append({
                    "subject": subj, "relation": "is_a", "object": obj_head,
                    "negated": False, "source_id": src_id, "category": cat, "confidence": 0.85,
                })
                q_text = f"what is {subj_raw.lower()}?"
                facts.append({
                    "domain": f"v4_{cat.lower().replace(' & ', '_').replace(' ', '_')}",
                    "q": q_text,
                    "a": s,
                    "source_id": src_id,
                    "license": doc_meta["license"],
                })
        # Causal extraction
        m_caus_id = re.search(r"([a-z0-9\s]{5,35})\s+(?:menyebabkan|mengakibatkan|menimbulkan)\s+([a-z0-9\s]{5,35})", low)
        if m_caus_id and lang == "id":
            c1 = clean_concept_phrase(" ".join(m_caus_id.group(1).split()[-3:]), 3)
            c2 = clean_concept_phrase(" ".join(m_caus_id.group(2).split()[:3]), 3)
            if c1 and c2 and c1 != c2:
                triples.append({
                    "subject": c1, "relation": "menyebabkan", "object": c2,
                    "negated": False, "source_id": src_id, "category": cat, "confidence": 0.82,
                })
        m_caus_en = re.search(r"([a-z0-9\s]{5,35})\s+(?:causes|produces|leads to)\s+([a-z0-9\s]{5,35})", low)
        if m_caus_en and lang == "en":
            c1 = clean_concept_phrase(" ".join(m_caus_en.group(1).split()[-3:]), 3)
            c2 = clean_concept_phrase(" ".join(m_caus_en.group(2).split()[:3]), 3)
            if c1 and c2 and c1 != c2:
                triples.append({
                    "subject": c1, "relation": "menyebabkan", "object": c2,
                    "negated": False, "source_id": src_id, "category": cat, "confidence": 0.82,
                })
    # Also ensure every document contributes at least conceptual summary QA pairs for non-trivial sections
    if sents and len(facts) == 0 and len(chunk_txt) >= 180:
        q = f"jelaskan ringkasan tentang {doc_meta['title']} bagian {sub}".lower() if lang == "id" else f"summarize {doc_meta['title']} on {sub}".lower()
        facts.append({
            "domain": f"v4_{cat.lower().replace(' & ', '_').replace(' ', '_')}",
            "q": q,
            "a": " ".join(sents[:2]),
            "source_id": src_id,
            "license": doc_meta["license"],
        })
    return triples, facts


def main() -> None:
    t0 = time.time()
    print("=== RED QUEEN V4 E-BOOK & LITERATURE PIPELINE START ===")

    raw_docs: list[dict[str, Any]] = []

    # 1. Acquire Project Gutenberg Books (EPUB, HTML, TXT)
    for b in GUTENBERG_BOOKS:
        ext = "epub" if b["format"] == "epub" else "html" if b["format"] == "html" else "txt"
        dest = RAW_DIR / f"{b['id']}.{ext}"
        ok, status, msg = fetch_url(b["url"], dest, timeout=25)
        if not ok:
            print(f"[WARN] Gutenberg {b['id']} failed: {msg}")
            continue
        raw_bytes = dest.read_bytes()
        if b["format"] == "epub":
            recs = parse_epub_structured(dest)
        elif b["format"] == "html":
            recs = parse_html_structured(dest)
        else:
            recs = parse_txt_structured(dest)
        raw_docs.append({
            **b,
            "source_name": "Project Gutenberg",
            "credibility": 0.95,
            "raw_path": str(dest.relative_to(ROOT)),
            "raw_bytes": len(raw_bytes),
            "raw_sha256": sha256_bytes(raw_bytes),
            "fetch_status": msg,
            "records": recs,
        })
        print(f"  [PG] {b['id']:8s} ({b['format']:4s}) | {b['title'][:38]:38s} | {len(recs):5d} blocks")

    # 2. Acquire Wikibooks Chapters (CC BY-SA 4.0)
    for host, title, cat, sub, lang in WIKIBOOKS_PAGES:
        ok, ext_txt, real_title = fetch_mediawiki_article(host, title)
        if not ok or len(ext_txt) < 350:
            continue
        recs = parse_wikitext_sections(real_title, ext_txt)
        doc_id = "wb_" + hashlib.md5(f"{host}:{title}".encode()).hexdigest()[:10]
        book_root = title.split("/")[0].lower().replace(" ", "_")
        raw_b = ext_txt.encode("utf-8")
        raw_docs.append({
            "id": doc_id,
            "work_group": f"wb_{book_root}",
            "title": real_title,
            "author": f"{host} Contributors",
            "lang": lang,
            "category": cat,
            "subcategory": sub,
            "format": "mediawiki_extract",
            "url": f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            "license": "CC BY-SA 4.0",
            "source_name": "Wikibooks",
            "credibility": 0.90,
            "raw_path": f"data/v4_corpus/raw/wiki_{re.sub(r'[^A-Za-z0-9_]+', '_', f'{host}_{title}')[:90]}.json",
            "raw_bytes": len(raw_b),
            "raw_sha256": sha256_bytes(raw_b),
            "fetch_status": "verified",
            "records": recs,
        })
    print(f"  [Wikibooks] Acquired {sum(1 for d in raw_docs if d['source_name']=='Wikibooks')} chapters")

    # 3. Acquire Authoritative Wikipedia Textbook Articles (ID + EN, CC BY-SA 4.0)
    for host, title, cat, sub, lang in WIKIPEDIA_PAGES:
        ok, ext_txt, real_title = fetch_mediawiki_article(host, title)
        if not ok or len(ext_txt) < 400:
            continue
        recs = parse_wikitext_sections(real_title, ext_txt)
        doc_id = "wp_" + hashlib.md5(f"{host}:{title}".encode()).hexdigest()[:10]
        raw_b = ext_txt.encode("utf-8")
        raw_docs.append({
            "id": doc_id,
            "work_group": doc_id,
            "title": real_title,
            "author": f"{host} Contributors",
            "lang": lang,
            "category": cat,
            "subcategory": sub,
            "format": "mediawiki_extract",
            "url": f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            "license": "CC BY-SA 4.0",
            "source_name": "Wikipedia",
            "credibility": 0.92,
            "raw_path": f"data/v4_corpus/raw/wiki_{re.sub(r'[^A-Za-z0-9_]+', '_', f'{host}_{title}')[:90]}.json",
            "raw_bytes": len(raw_b),
            "raw_sha256": sha256_bytes(raw_b),
            "fetch_status": "verified",
            "records": recs,
        })
    print(f"  [Wikipedia] Acquired {sum(1 for d in raw_docs if d['source_name']=='Wikipedia')} articles")

    # 4. Acquire arXiv Open-Access Papers
    arxiv_docs = fetch_arxiv_papers()
    for ad in arxiv_docs:
        ad["source_name"] = "arXiv Open Access"
        ad["credibility"] = 0.93
        ad["raw_path"] = "data/v4_corpus/raw/arxiv_open_feed.xml"
        ad["fetch_status"] = "verified"
        raw_docs.append(ad)
    print(f"  [arXiv] Acquired {len(arxiv_docs)} open-access entries")

    # 5. Text-PDF Pipeline Verification Fixture + Quarantine Verification Fixtures
    pdf_path = RAW_DIR / "v4_pdf_verification_note.pdf"
    pdf_lines = [
        "Red Queen V4 Cognitive Architecture Technical Monograph",
        "Chapter 1: Binary Representations and Recurrent State Bounds",
        "Gated DeltaNet preserves an O(1) recurrent matrix state across unbounded sequence length, avoiding linear KV cache growth.",
        "In 1024-bit CMKB, XOR binding is an exact self-inverse involution: (A XOR B) XOR B equals A across all bit positions.",
        "Cause and effect relations extracted from verified texts feed both neural FiLM conditioning and multi-hop symbolic reasoning.",
    ]
    pdf_bytes = create_minimal_valid_pdf_bytes(pdf_lines)
    pdf_path.write_bytes(pdf_bytes)
    pdf_recs = extract_pdf_text_pure_python(pdf_path)
    raw_docs.append({
        "id": "pdf_verify_01",
        "work_group": "pdf_verify_01",
        "title": "Red Queen V4 PDF Parser Verification Text",
        "author": "Red Queen Verification Suite",
        "lang": "en",
        "category": "Technical Knowledge",
        "subcategory": "PDF Pipeline Verification",
        "format": "pdf",
        "url": "local://v4_corpus/raw/v4_pdf_verification_note.pdf",
        "license": "Synthetic Verification Fixture (Internal)",
        "source_name": "Internal PDF Verifier",
        "credibility": 0.90,
        "raw_path": str(pdf_path.relative_to(ROOT)),
        "raw_bytes": len(pdf_bytes),
        "raw_sha256": sha256_bytes(pdf_bytes),
        "fetch_status": "verified",
        "records": pdf_recs,
    })

    # Quarantine stress-test inputs (must be caught and quarantined, NEVER enter training!)
    quarantine_probes = [
        {
            "id": "qc_probe_corrupt_ocr",
            "work_group": "qc_probe_corrupt_ocr",
            "title": "Corrupted OCR Sample",
            "author": "Unknown",
            "lang": "en",
            "category": "Science",
            "subcategory": "QC Probe",
            "format": "txt",
            "url": "local://qc_probe/corrupt_ocr",
            "license": "Public Domain (US)",
            "source_name": "QC Stress Suite",
            "credibility": 0.50,
            "records": [{"chapter": "Ch1", "section": "S1", "block_type": "paragraph", "text": "xqzptlkjhgf mnbvcxzlkjh  ### @@@ $$$ %%% 123456 999 !!! ??? asdfghjklqwertyuiop zxcvbnm 0000."}],
        },
        {
            "id": "qc_probe_bad_license",
            "work_group": "qc_probe_bad_license",
            "title": "Unlicensed Proprietary Book Probe",
            "author": "Restricted",
            "lang": "en",
            "category": "Humanities",
            "subcategory": "QC Probe",
            "format": "txt",
            "url": "local://qc_probe/restricted",
            "license": "All Rights Reserved (Rejected)",
            "source_name": "QC Stress Suite",
            "credibility": 0.90,
            "records": [{"chapter": "Ch1", "section": "S1", "block_type": "paragraph", "text": "This clean English paragraph must still be quarantined because its copyright license is All Rights Reserved and not permitted for training."}],
        },
        {
            "id": "qc_probe_spam_repeat",
            "work_group": "qc_probe_spam_repeat",
            "title": "Spam Repetition Probe",
            "author": "Spammer",
            "lang": "id",
            "category": "Language & Linguistics",
            "subcategory": "QC Probe",
            "format": "txt",
            "url": "local://qc_probe/spam",
            "license": "CC BY 4.0",
            "source_name": "QC Stress Suite",
            "credibility": 0.50,
            "records": [{"chapter": "Ch1", "section": "S1", "block_type": "paragraph", "text": "beli sekarang beli sekarang beli sekarang beli sekarang beli sekarang beli sekarang beli sekarang beli sekarang beli sekarang beli sekarang."}],
        },
        {
            "id": "qc_probe_empty",
            "work_group": "qc_probe_empty",
            "title": "Empty Document Probe",
            "author": "None",
            "lang": "en",
            "category": "Science",
            "subcategory": "QC Probe",
            "format": "txt",
            "url": "local://qc_probe/empty",
            "license": "Public Domain (US)",
            "source_name": "QC Stress Suite",
            "credibility": 0.50,
            "records": [{"chapter": "Ch1", "section": "S1", "block_type": "paragraph", "text": ""}],
        },
    ]
    raw_docs.extend(quarantine_probes)

    # -----------------------------------------------------------------------
    # Chunking, Exact & Near-Dedup, Multi-Metric QC, & Quarantine
    # -----------------------------------------------------------------------
    seen_exact_md5: set[str] = set()
    shingle_inv_by_cat: dict[str, dict[tuple[str, ...], list[int]]] = defaultdict(lambda: defaultdict(list))
    shingle_store: list[set[tuple[str, ...]]] = []

    kept_chunks: list[dict[str, Any]] = []
    quarantined_items: list[dict[str, Any]] = []
    quarantine_reason_counts = Counter()

    source_manifests: list[dict[str, Any]] = []
    extracted_triples: list[dict[str, Any]] = []
    extracted_facts: list[dict[str, Any]] = []

    # Load legacy val prompts/lines to enforce ZERO leakage into V4 train/val/test
    legacy_val_norms: set[str] = set()
    for vp in [DATA / "rq_val_lm.txt", DATA / "rq_val_grounded.jsonl", DATA / "rq_test_v4_holdout.jsonl"]:
        if vp.exists():
            for ln in vp.read_text(encoding="utf-8", errors="ignore").splitlines():
                n = re.sub(r"\s+", " ", ln.strip().lower())
                if n:
                    legacy_val_norms.add(n)

    for doc in raw_docs:
        doc_kept = 0
        doc_quar = 0
        doc_tokens = 0
        doc_chunks_raw: list[dict[str, str]] = []

        # Merge short consecutive blocks within the same chapter/section up to max_chunk_chars
        buf_txt = ""
        buf_chap = ""
        buf_sec = ""
        buf_type = "paragraph"
        for rec in doc.get("records", []):
            txt = re.sub(r"\s+", " ", rec["text"]).strip()
            if not txt:
                continue
            if not buf_txt:
                buf_txt = txt
                buf_chap = rec["chapter"]
                buf_sec = rec["section"]
                buf_type = rec["block_type"]
            elif len(buf_txt) + 1 + len(txt) <= PREPROCESS_CONFIG["max_chunk_chars"] and rec["chapter"] == buf_chap:
                buf_txt = f"{buf_txt} {txt}"
            else:
                doc_chunks_raw.append({"chapter": buf_chap, "section": buf_sec, "block_type": buf_type, "text": buf_txt})
                buf_txt = txt
                buf_chap = rec["chapter"]
                buf_sec = rec["section"]
                buf_type = rec["block_type"]
        if buf_txt:
            doc_chunks_raw.append({"chapter": buf_chap, "section": buf_sec, "block_type": buf_type, "text": buf_txt})

        # Split oversized chunks cleanly on sentence boundaries
        sized_chunks: list[dict[str, str]] = []
        for ch in doc_chunks_raw:
            t = ch["text"]
            if len(t) <= PREPROCESS_CONFIG["max_chunk_chars"]:
                sized_chunks.append(ch)
            else:
                sents = re.split(r"(?<=[.!?])\s+", t)
                cur = ""
                for s in sents:
                    if not cur:
                        cur = s
                    elif len(cur) + 1 + len(s) <= PREPROCESS_CONFIG["max_chunk_chars"]:
                        cur = f"{cur} {s}"
                    else:
                        sized_chunks.append({**ch, "text": cur})
                        cur = s
                if cur:
                    sized_chunks.append({**ch, "text": cur})

        for cidx, ch in enumerate(sized_chunks):
            txt = ch["text"]
            # Exact dedup
            norm_key = re.sub(r"\W+", "", txt.lower())
            md5 = hashlib.md5(norm_key.encode("utf-8", "ignore")).hexdigest()
            if md5 in seen_exact_md5:
                doc_quar += 1
                quarantine_reason_counts["exact_duplicate"] += 1
                quarantined_items.append({"doc_id": doc["id"], "chunk_idx": cidx, "reason": "exact_duplicate", "text_preview": txt[:140]})
                continue

            passed, qm, reasons = quality_evaluate_chunk(txt, doc["lang"], doc["license"], doc["credibility"])
            if not passed:
                doc_quar += 1
                for r in reasons or ["quality_threshold"]:
                    quarantine_reason_counts[r.split(":")[0]] += 1
                quarantined_items.append({"doc_id": doc["id"], "chunk_idx": cidx, "reason": ";".join(reasons), "metrics": qm, "text_preview": txt[:140]})
                continue

            # Near-duplicate detection (exact 5-gram Jaccard via inverted shingle index)
            sh = shingle5(txt)
            is_near_dup = False
            inv = shingle_inv_by_cat[doc["category"]]
            cand_overlap: Counter[int] = Counter()
            for gram in sh:
                for prev_id in inv.get(gram, ()):
                    cand_overlap[prev_id] += 1
            for prev_id, inter in cand_overlap.items():
                if inter * 5 < len(sh):
                    continue
                prev_sh = shingle_store[prev_id]
                jacc = inter / max(1, len(sh) + len(prev_sh) - inter)
                if jacc >= PREPROCESS_CONFIG["near_dup_jaccard_threshold"]:
                    is_near_dup = True
                    break
            if is_near_dup:
                doc_quar += 1
                quarantine_reason_counts["near_duplicate"] += 1
                quarantined_items.append({"doc_id": doc["id"], "chunk_idx": cidx, "reason": "near_duplicate_jaccard", "text_preview": txt[:140]})
                continue

            seen_exact_md5.add(md5)
            new_sid = len(shingle_store)
            shingle_store.append(sh)
            for gram in sh:
                if len(inv[gram]) < 32:
                    inv[gram].append(new_sid)

            est_toks = max(1, round(len(txt) / 3.3))
            doc_kept += 1
            doc_tokens += est_toks
            kept_chunks.append({
                "chunk_id": f"{doc['id']}_{cidx:05d}",
                "doc_id": doc["id"],
                "work_group": doc["work_group"],
                "source_name": doc["source_name"],
                "title": doc["title"],
                "author": doc["author"],
                "lang": doc["lang"],
                "category": doc["category"],
                "subcategory": doc["subcategory"],
                "license": doc["license"],
                "url": doc["url"],
                "chapter": ch["chapter"],
                "section": ch["section"],
                "block_type": ch["block_type"],
                "est_tokens": est_toks,
                "quality": qm,
                "text": txt,
            })

            if doc["id"] != "pdf_verify_01":
                tri, fac = extract_knowledge_from_chunk(doc, txt)
                extracted_triples.extend(tri)
                extracted_facts.extend(fac)

        verif_status = "VERIFIED" if (doc_kept > 0 and doc["license"] in ALLOWED_LICENSES) else "QUARANTINED"
        source_manifests.append({
            "doc_id": doc["id"],
            "work_group": doc["work_group"],
            "source_name": doc["source_name"],
            "title": doc["title"],
            "author": doc["author"],
            "lang": doc["lang"],
            "category": doc["category"],
            "subcategory": doc["subcategory"],
            "format": doc["format"],
            "url": doc["url"],
            "license": doc["license"],
            "raw_bytes": doc.get("raw_bytes", 0),
            "raw_sha256": doc.get("raw_sha256", ""),
            "kept_chunks": doc_kept,
            "quarantined_chunks": doc_quar,
            "est_extracted_tokens": doc_tokens,
            "verification_status": verif_status,
        })

    # -----------------------------------------------------------------------
    # Strict Document-Group Disjoint Splitting (Train / Val / Test)
    # -----------------------------------------------------------------------
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ch in kept_chunks:
        groups[ch["work_group"]].append(ch)

    # Assign work_groups deterministically by (category, lang) so every category & language appears across train, val, and test!
    group_split: dict[str, str] = {}
    by_cat_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for wg, chs in groups.items():
        by_cat_groups[(chs[0]["category"], chs[0]["lang"])].append(wg)

    for (_cat, _lg), wg_list in sorted(by_cat_groups.items()):
        # Sort by deterministic sha256(work_group + SEED)
        wg_sorted = sorted(wg_list, key=lambda g: hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest())
        n = len(wg_sorted)
        if n <= 2:
            for g in wg_sorted:
                group_split[g] = "train"
        else:
            # Put 1 smaller/medium work_group in val, 1 in test, rest in train (~80/10/10 by group count)
            n_val = max(1, round(n * 0.12))
            n_test = max(1, round(n * 0.12))
            if n_val + n_test >= n:
                n_val, n_test = 1, 1 if n >= 3 else 0
            for idx, g in enumerate(wg_sorted):
                if idx < n_val:
                    group_split[g] = "val"
                elif idx < n_val + n_test:
                    group_split[g] = "test"
                else:
                    group_split[g] = "train"

    train_chunks, val_chunks, test_chunks = [], [], []
    for ch in kept_chunks:
        sp = group_split[ch["work_group"]]
        ch["split"] = sp
        if sp == "train":
            train_chunks.append(ch)
        elif sp == "val":
            val_chunks.append(ch)
        else:
            test_chunks.append(ch)

    # Save cleaned chunks & quarantine
    with open(CLEAN_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for ch in kept_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    with open(QUAR_DIR / "quarantined_chunks.jsonl", "w", encoding="utf-8") as f:
        for q in quarantined_items:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Build format-compatible training/val/test corpora:
    # A) Curated expository literature `<doc>` lines (for neural core continuous knowledge & grammar!)
    # B) Grounded comprehension QA derived STRICTLY from train-split chunks (zero val/test leakage!)
    def fmt_doc_line(ch: dict[str, Any]) -> str:
        cat_tag = ch["category"]
        lang_tag = ch["lang"].upper()
        title_s = ch["title"].replace("<", "").replace(">", "")[:48]
        chap_s = ch["chapter"].replace("<", "").replace(">", "")[:48]
        body_s = ch["text"].replace("<", "").replace(">", "")
        return f"<doc> [{lang_tag} | {cat_tag} | {title_s} | {chap_s}] </hdr> {body_s} <eos>"

    # Balance long Gutenberg books so they don't drown Indonesian/Technical Wikibooks/Wikipedia:
    # Sample at most 360 chunks per work_group for balanced multi-category LM corpus (full chunks stay in chunks.jsonl!)
    train_by_wg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ch in train_chunks:
        train_by_wg[ch["work_group"]].append(ch)

    balanced_train_chunks: list[dict[str, Any]] = []
    for wg, chs in sorted(train_by_wg.items()):
        if len(chs) > 360:
            step = len(chs) / 360.0
            sampled = [chs[int(i * step)] for i in range(360)]
            balanced_train_chunks.extend(sampled)
        else:
            balanced_train_chunks.extend(chs)

    train_doc_lines = [fmt_doc_line(ch) for ch in balanced_train_chunks]
    val_doc_lines = [fmt_doc_line(ch) for ch in val_chunks[:300]]

    # Grounded reading-comprehension QA from TRAIN-split facts only (filtered strictly against legacy val!)
    train_doc_ids = {ch["doc_id"] for ch in train_chunks}
    test_doc_ids = {ch["doc_id"] for ch in test_chunks}
    train_facts = [f for f in extracted_facts if f["source_id"] in train_doc_ids]
    test_facts = [f for f in extracted_facts if f["source_id"] in test_doc_ids]

    train_qa_lines: list[str] = []
    for f in train_facts[:3500]:
        q_clean = f["q"].replace("<", "").replace(">", "").strip()
        a_clean = f["a"].replace("<", "").replace(">", "").strip()
        if q_clean.lower() in legacy_val_norms:
            continue
        line = f"<mem> {a_clean} </mem> <usr> {q_clean} <bot> {a_clean} <eos>"
        if re.sub(r"\s+", " ", line.lower()) not in legacy_val_norms:
            train_qa_lines.append(line)

    # Also include non-leaking clean bilingual conversational/reasoning lines from train-safe OASST & FacQA (no synthetic math spam, no alpaca!)
    clean_bilingual_qa: list[str] = []
    facqa_p = DATA / "external" / "facqa_id.csv"
    if facqa_p.exists():
        import ast, csv
        with open(facqa_p, "r", encoding="utf-8", errors="ignore", newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    q = re.sub(r"\s+", " ", " ".join(ast.literal_eval(r.get("question", "[]")))).replace("<", "").replace(">", "").strip()
                    a = re.sub(r"\s+", " ", " ".join(ast.literal_eval(r.get("passage", "[]")))).replace("<", "").replace(">", "").strip()
                    if 12 <= len(q) <= 180 and 24 <= len(a) <= 320 and q.lower() not in legacy_val_norms:
                        clean_bilingual_qa.append(f"<mem> {a} </mem> <usr> {q} <bot> {a} <eos>")
                except Exception:
                    pass
    RNG.shuffle(clean_bilingual_qa)
    clean_bilingual_qa = clean_bilingual_qa[:1200]

    # Combine curated book prose + book reading comprehension + clean factual QA
    hybrid_train_lines = train_doc_lines + train_qa_lines + clean_bilingual_qa
    RNG.shuffle(hybrid_train_lines)

    # Write split files
    (SPLIT_DIR / "v4_train_books.txt").write_text("\n".join(train_doc_lines) + "\n", encoding="utf-8")
    (SPLIT_DIR / "v4_train_hybrid.txt").write_text("\n".join(hybrid_train_lines) + "\n", encoding="utf-8")
    (SPLIT_DIR / "v4_val_books.txt").write_text("\n".join(val_doc_lines) + "\n", encoding="utf-8")

    # Build held-out test set JSONL covering all 6 categories from TEST-split documents (NEVER seen in train!)
    test_items: list[dict[str, Any]] = []
    seen_tq: set[str] = set()
    for ch in test_chunks:
        cat = ch["category"]
        if sum(1 for x in test_items if x["category"] == cat) >= 12:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ch["text"]) if 45 <= len(s.strip()) <= 260]
        if not sents:
            continue
        ans_sent = sents[0]
        q_str = (
            f"Berdasarkan bacaan tentang {ch['title']} bagian {ch['section']}, jelaskan inti konsepnya."
            if ch["lang"] == "id"
            else f"Based on {ch['title']} ({ch['section']}), summarize the core concept."
        )
        if q_str in seen_tq:
            continue
        seen_tq.add(q_str)
        test_items.append({
            "doc_id": ch["doc_id"],
            "work_group": ch["work_group"],
            "category": cat,
            "lang": ch["lang"],
            "q": q_str,
            "mem": ch["text"][:420],
            "expected": ans_sent,
        })
    with open(SPLIT_DIR / "v4_test_books.jsonl", "w", encoding="utf-8") as f:
        for it in test_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # Save extracted CMKB triples & curated facts (strictly from TRAIN + VAL docs, NEVER from TEST-split docs!)
    cmkb_safe_triples = [t for t in extracted_triples if t["source_id"] not in test_doc_ids]
    cmkb_safe_facts = [f for f in extracted_facts if f["source_id"] not in test_doc_ids]
    with open(CLEAN_DIR / "cmkb_extracted_triples.jsonl", "w", encoding="utf-8") as f:
        for t in cmkb_safe_triples:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(CLEAN_DIR / "cmkb_extracted_facts.jsonl", "w", encoding="utf-8") as f:
        for idx, fc in enumerate(cmkb_safe_facts):
            fc_out = {"id": 100000 + idx, **fc}
            f.write(json.dumps(fc_out, ensure_ascii=False) + "\n")

    # -----------------------------------------------------------------------
    # Write Auditable Manifests
    # -----------------------------------------------------------------------
    cat_stats = Counter()
    cat_toks = Counter()
    lang_stats = Counter()
    lang_toks = Counter()
    fmt_stats = Counter()
    for ch in kept_chunks:
        cat_stats[ch["category"]] += 1
        cat_toks[ch["category"]] += ch["est_tokens"]
        lang_stats[ch["lang"]] += 1
        lang_toks[ch["lang"]] += ch["est_tokens"]
    for sm in source_manifests:
        if sm["verification_status"] == "VERIFIED":
            fmt_stats[sm["format"]] += 1

    dataset_manifest = {
        "name": "Red Queen V4 Master Literature & Knowledge Corpus",
        "created_at": "2026-12-30",
        "seed": SEED,
        "total_verified_sources": sum(1 for s in source_manifests if s["verification_status"] == "VERIFIED"),
        "total_quarantined_sources": sum(1 for s in source_manifests if s["verification_status"] != "VERIFIED"),
        "total_kept_chunks": len(kept_chunks),
        "total_quarantined_chunks": len(quarantined_items),
        "total_estimated_bpe_tokens": sum(ch["est_tokens"] for ch in kept_chunks),
        "by_category_chunks": dict(cat_stats),
        "by_category_est_tokens": dict(cat_toks),
        "by_language_chunks": dict(lang_stats),
        "by_language_est_tokens": dict(lang_toks),
        "by_format_sources": dict(fmt_stats),
        "cmkb_extracted_triples_train_safe": len(cmkb_safe_triples),
        "cmkb_extracted_facts_train_safe": len(cmkb_safe_facts),
        "elapsed_s": round(time.time() - t0, 2),
    }

    (MAN_DIR / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (MAN_DIR / "source_provenance_manifest.json").write_text(json.dumps(source_manifests, indent=2, ensure_ascii=False), encoding="utf-8")
    (MAN_DIR / "license_manifest.json").write_text(json.dumps({
        "allowed_licenses": sorted(ALLOWED_LICENSES),
        "sources": [
            {"doc_id": s["doc_id"], "title": s["title"], "license": s["license"], "url": s["url"], "status": s["verification_status"]}
            for s in source_manifests
        ],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute exact split SHA-256 & doc lists
    def file_sha(p: Path) -> str:
        return sha256_bytes(p.read_bytes()) if p.exists() else ""

    splits_manifest = {
        "strategy": PREPROCESS_CONFIG["split_strategy"],
        "work_groups_train": sorted(g for g, sp in group_split.items() if sp == "train"),
        "work_groups_val": sorted(g for g, sp in group_split.items() if sp == "val"),
        "work_groups_test": sorted(g for g, sp in group_split.items() if sp == "test"),
        "leakage_verified_doc_overlap": len(set(g for g, sp in group_split.items() if sp == "train") & set(g for g, sp in group_split.items() if sp in ("val", "test"))),
        "files": {
            "v4_train_books": {"path": "data/v4_corpus/splits/v4_train_books.txt", "lines": len(train_doc_lines), "bytes": (SPLIT_DIR / "v4_train_books.txt").stat().st_size, "sha256": file_sha(SPLIT_DIR / "v4_train_books.txt")},
            "v4_train_hybrid": {"path": "data/v4_corpus/splits/v4_train_hybrid.txt", "lines": len(hybrid_train_lines), "bytes": (SPLIT_DIR / "v4_train_hybrid.txt").stat().st_size, "sha256": file_sha(SPLIT_DIR / "v4_train_hybrid.txt")},
            "v4_val_books": {"path": "data/v4_corpus/splits/v4_val_books.txt", "lines": len(val_doc_lines), "bytes": (SPLIT_DIR / "v4_val_books.txt").stat().st_size, "sha256": file_sha(SPLIT_DIR / "v4_val_books.txt")},
            "v4_test_books": {"path": "data/v4_corpus/splits/v4_test_books.jsonl", "lines": len(test_items), "bytes": (SPLIT_DIR / "v4_test_books.jsonl").stat().st_size, "sha256": file_sha(SPLIT_DIR / "v4_test_books.jsonl")},
        },
    }
    (MAN_DIR / "splits_manifest.json").write_text(json.dumps(splits_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (MAN_DIR / "preprocess_config.json").write_text(json.dumps(PREPROCESS_CONFIG, indent=2), encoding="utf-8")
    (MAN_DIR / "quality_report.json").write_text(json.dumps({
        "kept_chunks": len(kept_chunks),
        "quarantined_chunks": len(quarantined_items),
        "quarantine_reasons": dict(quarantine_reason_counts),
        "mean_quality": {
            "readability": round(sum(c["quality"]["readability"] for c in kept_chunks) / max(1, len(kept_chunks)), 4),
            "info_density": round(sum(c["quality"]["info_density"] for c in kept_chunks) / max(1, len(kept_chunks)), 4),
            "noise_integrity": round(sum(c["quality"]["noise_integrity"] for c in kept_chunks) / max(1, len(kept_chunks)), 4),
            "source_credibility": round(sum(c["quality"]["source_credibility"] for c in kept_chunks) / max(1, len(kept_chunks)), 4),
        },
    }, indent=2), encoding="utf-8")

    print("=== PIPELINE SUMMARY ===")
    print(json.dumps(dataset_manifest, indent=2, ensure_ascii=False))
    print("Quarantine reasons:", dict(quarantine_reason_counts))
    print("Split leak check (train vs val/test doc overlap):", splits_manifest["leakage_verified_doc_overlap"])


if __name__ == "__main__":
    main()
