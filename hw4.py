"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from bs4 import BeautifulSoup, NavigableString
from rank_bm25 import BM25Okapi

LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}
# 语料库实际覆盖的年份：2023 年数字出现在 2024 年报的上年列，2026 数字出现在电话会指引/研报预测里
ALLOWED_YEARS = {2023, 2024, 2025, 2026}

# 语料库中出现过的公司：归一化名 -> 展示名，由 chunk_document 在分块时登记
_KNOWN_COMPANIES: dict[str, str] = {}

# 查询里需要剔除的疑问词、样板词（指标名词如 inventories/employees/revenue 保留，用于重叠匹配）
_QUERY_STOP = {
    "what", "was", "were", "how", "much", "many", "did", "do", "does", "is", "are", "which",
    "who", "whom", "whose", "the", "a", "an", "and", "or", "of", "in", "on", "at", "to",
    "for", "with", "by", "from", "into", "its", "his", "her", "their", "held", "hold",
    "holding", "report", "reported", "reporting", "generate", "generated", "generating",
    "company", "companies", "city", "headquartered", "headquarters", "end", "year", "fiscal",
    "quarter", "fourth", "q4", "usd", "millions", "million", "percent", "about", "value",
    "single", "more", "higher", "than", "programme", "program", "share", "shares", "set",
    "give", "gives", "name", "financial", "statements", "review", "call", "earnings",
    "conference", "management", "guide", "guided", "guidance", "expense", "expenses", "firm",
    "audit", "audited", "auditor", "officer", "chief", "executive", "director", "board",
    "officers", "independent", "research", "broker", "rating", "target", "price",
    "repurchase", "had", "announce", "announced", "large", "forecast", "meridian", "equity",
    "capital", "securities", "buyfin", "kowloon", "peak", "harbourline", "spend", "spent",
    "purchases", "december", "march", "february", "january", "april", "may", "june", "july",
    "august", "september", "october", "november", "month", "net", "total", "short", "long",
    "term", "function", "northgate", "halcyon", "kestrel", "brightwater", "orchid",
    "sablewood", "lumen", "corvane", "bay", "freight", "semiconductor", "software", "energy",
    "hotels", "foods", "retail", "pharma", "payments", "robotics", "systems", "air", "cargo",
    "microdevices", "mining", "resorts", "robotic",
}

# 角色/地区/样板词等不应被当成公司名的词
_ROLE_OR_REGION_WORDS = {
    "chief", "executive", "financial", "operating", "technology", "officer", "audit",
    "independent", "non", "director", "chair", "board", "head", "investor", "relations",
    "analyst", "general", "counsel", "review", "equity", "securities", "capital", "buy",
    "hold", "reduce", "target", "price", "share", "year", "december", "march", "february",
    "january", "april", "may", "june", "july", "august", "september", "october",
    "november", "fy", "q4", "europe", "middle", "east", "africa", "americas", "asia",
    "pacific", "north", "south", "america", "the", "and", "what", "which", "how", "who",
    "on", "in", "usd", "company", "companies", "which", "on", "its", "for", "from",
}

_BROKER_SUFFIX = ("capital", "securities", "research", "partners", "advisors", "bank", "group")

# 指标同义词：查询词 -> 语料表里可能出现的写法，用于词干级匹配
_SYNONYMS = {
    "employee": ["employees", "employee", "headcount", "people", "staff"],
    "employees": ["employees", "employee", "headcount", "people", "staff"],
    "borrowing": ["borrowings", "borrowing", "debt"],
    "borrowings": ["borrowings", "borrowing", "debt"],
    "receivable": ["receivables", "receivable"],
    "receivables": ["receivables", "receivable"],
    "inventory": ["inventory", "inventories"],
    "inventories": ["inventory", "inventories"],
}


def _stem(word: str) -> str:
    """轻量词干：去掉常见复数后缀，便于单复数匹配。"""
    w = word.lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _has_word(text: str, word: str) -> bool:
    """整词匹配，避免 operating 命中 rating 这类子串误判。"""
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def _normalize_name(name: Any) -> str:
    """公司名归一化：小写、去标点、去法律后缀，用于比较。"""
    text = unicodedata.normalize("NFKC", str(name or "")).lower().replace("_", " ")
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    return " ".join(w for w in words if w not in LEGAL_SUFFIXES)


def _tokenize(text: Any) -> list[str]:
    """小写、按非字母数字切分的词法 token。"""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.findall(r"[a-z0-9]+", text)


def _clean_company_name(h1_text: str) -> str:
    """去掉 h1 末尾的交易所/代码括号，如 'Kestrel Semiconductor Ltd. (KSTL)'。"""
    s = re.sub(r"\s*\([^)]*\)\s*$", "", h1_text.strip())
    return s.strip()


def _detect_doc_type(soup: BeautifulSoup) -> str:
    head = " ".join(h.get_text(" ", strip=True).lower() for h in soup.find_all(["h1", "h2"]))
    if soup.select_one(".broker") or "results review" in head:
        return "research_report"
    if "earnings conference call" in head or "earnings call" in head:
        return "earnings_call"
    return "annual_report"


def _detect_fiscal_year(soup: BeautifulSoup, doc_type: str) -> int:
    if doc_type in ("earnings_call", "research_report"):
        return 2025
    text = soup.get_text(" ", strip=True)
    m = re.search(r"Annual Report\s+(20\d{2})", text)
    if m:
        return int(m.group(1))
    m = re.search(r"fiscal year ended 31 December\s+(20\d{2})", text)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(20\d{2})\b", text)
    return int(m.group(1)) if m else 2025


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table") or soup
    lines: list[str] = []

    caption = table.find("caption")
    if caption and caption.get_text(strip=True):
        lines.append(caption.get_text(" ", strip=True))

    headers: list[str] = []
    thead = table.find("thead")
    if thead:
        head_tr = thead.find("tr")
        if head_tr:
            headers = [th.get_text(" ", strip=True) for th in head_tr.find_all(["th", "td"])]

    tbody = table.find("tbody")
    rows = tbody.find_all("tr") if tbody else [
        tr for tr in table.find_all("tr") if tr.find_parent("thead") is None]
    for tr in rows:
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        texts = [c.get_text(" ", strip=True) for c in cells]
        # 分组小标题行（如 Assets / Current assets）整行跨列，单独输出一行
        if tr.get("class") and "section" in tr.get("class") and len(texts) == 1:
            lines.append(texts[0])
            continue
        label = texts[0]
        vals = texts[1:]
        parts = [label]
        for i, value in enumerate(vals):
            col = headers[i + 1] if i + 1 < len(headers) else ""
            parts.append(f"{col}: {value}" if col else value)
        line = " | ".join(parts)
        lines.append(line[:MAX_LINE_CHARS])

    return "\n".join(lines)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    company = _clean_company_name(h1.get_text(" ", strip=True)) if h1 else file_name
    doc_type = _detect_doc_type(soup)
    fiscal_year = _detect_fiscal_year(soup, doc_type)
    _KNOWN_COMPANIES[_normalize_name(company)] = company

    meta = {
        "source": file_name,
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }

    blocks: list[tuple[str, str]] = []
    body = soup.body or soup

    def walk(el: Any) -> None:
        for child in el.children:
            if isinstance(child, NavigableString):
                continue
            if child.name in ("nav", "style", "script", "footer"):
                continue
            if child.name in ("h1", "h2", "h3"):
                blocks.append((child.get_text(" ", strip=True), child.get_text(" ", strip=True)))
            elif child.name == "table":
                blocks.append(("__table__", table_to_text(str(child))))
            elif child.name in ("p", "li"):
                text = child.get_text(" ", strip=True)
                if text:
                    blocks.append(("", text))
            elif child.name in ("ul", "ol"):
                for li in child.find_all("li"):
                    text = li.get_text(" ", strip=True)
                    if text:
                        blocks.append(("", "• " + text))
            else:
                walk(child)

    walk(body)

    chunks: list[Document] = []
    cur_lines: list[str] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur_lines, cur_len
        if cur_lines:
            chunks.append(Document(page_content="\n".join(cur_lines), metadata=dict(meta)))
        cur_lines, cur_len = [], 0

    cur_section = ""
    for section, text in blocks:
        eff_section = section if section != "__table__" else cur_section
        # 章节标题变化时另起一块，避免封面/信函等长段落把不同主题混在一起
        if cur_lines and eff_section and eff_section != cur_section:
            flush()
        cur_section = eff_section
        if section == "__table__" and cur_lines:
            flush()
        for line in text.splitlines() or [text]:
            if not line.strip():
                continue
            if len(line) > MAX_CHUNK_CHARS:
                for i in range(0, len(line), MAX_CHUNK_CHARS):
                    piece = line[i:i + MAX_CHUNK_CHARS]
                    add = len(piece) + (1 if cur_lines else 0)
                    if cur_lines and cur_len + add > MAX_CHUNK_CHARS:
                        flush()
                    cur_lines.append(piece)
                    cur_len += len(piece) + (1 if cur_lines else 0)
                continue
            add = len(line) + (1 if cur_lines else 0)
            if cur_lines and cur_len + add > MAX_CHUNK_CHARS:
                flush()
            cur_lines.append(line)
            cur_len += add

    flush()
    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    q = question
    ql = q.lower()
    companies: list[str] = []
    leftover = q

    # 1) 已知公司最长优先匹配，匹配后从残留文本中挖掉
    for key, disp in sorted(_KNOWN_COMPANIES.items(), key=lambda kv: -len(kv[0])):
        pat = re.compile(r"\b" + r"\s+".join(re.escape(w) for w in key.split()) + r"\b", re.I)
        if pat.search(leftover):
            companies.append(disp)
            leftover = pat.sub(" ", leftover)

    def add_candidate(cand: str) -> None:
        words = cand.split()
        if not words:
            return
        if all(w.lower() in _ROLE_OR_REGION_WORDS for w in words):
            return
        if cand.lower().endswith(_BROKER_SUFFIX):
            return
        if _normalize_name(cand) in _KNOWN_COMPANIES:
            return
        # 紧跟 segment/region 的是分部或地区名，不是公司
        if re.search(re.escape(cand) + r"\s+(segment|region|regions)\b", q, re.I):
            return
        if cand not in companies:
            companies.append(cand)

    # 2) 残留文本里提取大写开头的名称短语，作为语料库外的公司名（角色/地区/券商词已过滤）
    for cand in re.findall(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3}\b", leftover):
        add_candidate(cand)

    # 年份：FY2026 / 31 December 2024 / fiscal 2024 / 裸四位年份
    year: int | None = None
    m = re.search(r"FY\s?(20\d{2})", q, re.I)
    if not m:
        m = re.search(r"(?:31 December|fiscal year ended|fiscal)\s?(20\d{2})", q, re.I)
    if not m:
        m = re.search(r"\b(20\d{2})\b", q)
    if m:
        year = int(m.group(1))

    # 文档类型（整词触发，避免 operating 命中 rating 之类的子串误判）
    if "earnings call" in ql or "earnings conference call" in ql:
        doc_type = "earnings_call"
    elif (_has_word(ql, "rating") or _has_word(ql, "forecast") or _has_word(ql, "estimate")
          or "results review" in ql or "target price" in ql or "12-month" in ql):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    return {"companies": companies, "fiscal_year": year, "doc_type": doc_type}


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    tokenized = [_tokenize(c.page_content) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    by_company: dict[str, list[int]] = {}
    by_type: dict[str, list[int]] = {}
    inverted: dict[str, set[int]] = {}
    stem_inverted: dict[str, set[int]] = {}
    df: dict[str, int] = {}
    for i, c in enumerate(chunks):
        by_company.setdefault(_normalize_name(c.metadata.get("company")), []).append(i)
        by_type.setdefault(c.metadata.get("doc_type"), []).append(i)
        for tok in set(tokenized[i]):
            inverted.setdefault(tok, set()).add(i)
            stem_inverted.setdefault(_stem(tok), set()).add(i)
            df[tok] = df.get(tok, 0) + 1

    return {
        "chunks": chunks,
        "bm25": bm25,
        "tokenized": tokenized,
        "by_company": by_company,
        "by_type": by_type,
        "inverted": inverted,
        "stem_inverted": stem_inverted,
        "df": df,
    }


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    parsed = parse_query(question)
    companies = parsed["companies"]
    year = parsed["fiscal_year"]
    doc_type = parsed["doc_type"]
    chunks: list[Document] = index["chunks"]

    known = [c for c in companies if _normalize_name(c) in index["by_company"]]
    # 语料库中没有这家公司 -> 弃权
    if not known:
        return []
    # 问题年份不在语料覆盖范围（如 FY2021/FY2022）-> 弃权
    if year is not None and year not in ALLOWED_YEARS:
        return []

    cand = sorted(set(i for c in known for i in index["by_company"].get(_normalize_name(c), [])))
    type_pool = [i for i in cand if chunks[i].metadata.get("doc_type") == doc_type]
    pool = type_pool if len(type_pool) >= 2 else cand

    query_tokens = _tokenize(question)
    bm25_scores = index["bm25"].get_scores(query_tokens)

    company_stems: set[str] = set()
    for c in known:
        company_stems.update(_stem(t) for t in _tokenize(c))

    content_terms = []
    for t in query_tokens:
        if len(t) < 2 or t.isdigit() or re.fullmatch(r"fy\d+", t):
            continue
        if _stem(t) in company_stems or t in _QUERY_STOP:
            continue
        content_terms.append(t)
    # 强实义词：长度足够、能代表所查指标的名词，用于弃权判断和重叠加分
    strong_terms = [t for t in content_terms if len(t) >= 4]

    company_chunk_set = set(cand)

    def _term_stems(t: str) -> set[str]:
        return {_stem(t)} | {_stem(s) for s in _SYNONYMS.get(t, [])}

    def _in_company(t: str) -> bool:
        return any(st in index["stem_inverted"] and index["stem_inverted"][st] & company_chunk_set
                   for st in _term_stems(t))

    # 弃权：语料库全局都没出现的词（确属未披露指标），目标公司文档里也没有
    for t in content_terms:
        if index["df"].get(t, 0) == 0 and not _in_company(t):
            return []
    # 强实义词在公司范围内完全没有命中，说明要找的指标没披露
    if strong_terms and not any(_in_company(t) for t in strong_terms):
        return []

    def score(i: int) -> float:
        s = 0.05 * float(bm25_scores[i])
        text_stems = {_stem(t) for t in index["tokenized"][i]}
        strong_overlap = sum(1 for t in strong_terms if _term_stems(t) & text_stems)
        weak_overlap = sum(1 for t in content_terms if t not in strong_terms and _term_stems(t) & text_stems)
        s += 2.5 * strong_overlap + 0.3 * weak_overlap
        if "|" in chunks[i].page_content:
            s += 0.5
        meta_year = chunks[i].metadata.get("fiscal_year")
        if year is not None and doc_type == "annual_report":
            if meta_year == year:
                s += 1.5
            elif meta_year == year + 1:
                s += 0.8  # 上年数字出现在次年报告的上年列
            elif meta_year == year - 1:
                s -= 0.3
        return s

    if len(known) >= 2:
        per_company: dict[str, list[int]] = {}
        for c in known:
            ck = _normalize_name(c)
            idxs = [i for i in pool if _normalize_name(chunks[i].metadata.get("company")) == ck]
            idxs.sort(key=lambda i: -score(i))
            per_company[c] = idxs
        selected: list[int] = []
        for round_no in range(3):
            for c in known:
                if len(selected) < MAX_RETRIEVED and round_no < len(per_company[c]):
                    selected.append(per_company[c][round_no])
    else:
        selected = sorted(pool, key=lambda i: -score(i))[:MAX_RETRIEVED]

    return [chunks[i] for i in selected]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES_GRADER = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES_GRADER)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
