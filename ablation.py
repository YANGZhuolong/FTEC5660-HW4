"""Task 5 消融实验：在 public_test 上逐项叠加检索侧组件，离线统计指标（不调用 LLM）。

运行：
    python ablation.py

输出：控制台表格 + ablation_results.csv
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4

FOLDER = Path(__file__).parent / "public_test"
MAX_RETRIEVED = hw4.MAX_RETRIEVED


def _ws_tokenize(text: str) -> list[str]:
    """B0 基线分词：小写后按空白切分，和作业描述的朴素 BM25 一致。"""
    return str(text or "").lower().split()


def build_index_ws(chunks: list) -> dict:
    """用空白分词给 B0 建一个最小索引；其余倒排结构仍复用我方字段。"""
    tokenized = [_ws_tokenize(c.page_content) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    by_company, by_type, inverted, stem_inverted, df = {}, {}, {}, {}, {}
    for i, c in enumerate(chunks):
        by_company.setdefault(hw4._normalize_name(c.metadata.get("company")), []).append(i)
        by_type.setdefault(c.metadata.get("doc_type"), []).append(i)
        for tok in set(tokenized[i]):
            inverted.setdefault(tok, set()).add(i)
            stem_inverted.setdefault(hw4._stem(tok), set()).add(i)
            df[tok] = df.get(tok, 0) + 1
    return {"chunks": chunks, "bm25": bm25, "tokenized": tokenized,
            "by_company": by_company, "by_type": by_type, "inverted": inverted,
            "stem_inverted": stem_inverted, "df": df, "ws": True}


# ----------------------------------------------------------------------------- 两种分块器

def _naive_meta(html: str, file_name: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    company = hw4._clean_company_name(h1.get_text(" ", strip=True)) if h1 else file_name
    doc_type = hw4._detect_doc_type(soup)
    fiscal_year = hw4._detect_fiscal_year(soup, doc_type)
    return {"source": file_name, "company": company,
            "fiscal_year": fiscal_year, "doc_type": doc_type}


def naive_chunk_doc(file_name: str, html: str) -> list:
    """B0 基线：get_text 直接压平，再用递归字符分割器切块，不做表格转换。"""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    return splitter.create_documents([text], metadatas=[_naive_meta(html, file_name)])


# ----------------------------------------------------------------------------- 可变检索器

def retrieve_variant(index: Any, question: str, flags: dict) -> list:
    chunks = index["chunks"]
    parsed = hw4.parse_query(question) if flags["parse"] else {
        "companies": [], "fiscal_year": None, "doc_type": None}
    companies, year, doc_type = parsed["companies"], parsed["fiscal_year"], parsed["doc_type"]

    known = []
    if flags["parse"]:
        known = [c for c in companies if hw4._normalize_name(c) in index["by_company"]]

    if flags["abstain"] and flags["parse"]:
        if not known:
            return []
        if year is not None and year not in hw4.ALLOWED_YEARS:
            return []

    if flags["parse"] and known:
        cand = sorted({i for c in known for i in
                       index["by_company"].get(hw4._normalize_name(c), [])})
        if flags["type_filter"]:
            type_pool = [i for i in cand if chunks[i].metadata.get("doc_type") == doc_type]
            if len(type_pool) >= 2:
                cand = type_pool
    else:
        cand = list(range(len(chunks)))

    tok = _ws_tokenize if index.get("ws") else hw4._tokenize
    query_tokens = tok(question)
    bm25_scores = index["bm25"].get_scores(query_tokens)

    company_stems: set[str] = set()
    for c in known:
        company_stems.update(hw4._stem(t) for t in hw4._tokenize(c))

    content_terms, strong_terms = [], []
    if flags["parse"]:
        for t in query_tokens:
            if len(t) < 2 or t.isdigit() or re.fullmatch(r"fy\d+", t):
                continue
            if hw4._stem(t) in company_stems or t in hw4._QUERY_STOP:
                continue
            content_terms.append(t)
        strong_terms = [t for t in content_terms if len(t) >= 4]

    company_chunk_set = set(cand)

    def _term_stems(t: str) -> set[str]:
        return {hw4._stem(t)} | {hw4._stem(s) for s in hw4._SYNONYMS.get(t, [])}

    def _in_company(t: str) -> bool:
        return any(st in index["stem_inverted"] and index["stem_inverted"][st] & company_chunk_set
                   for st in _term_stems(t))

    if flags["abstain"] and flags["parse"]:
        for t in content_terms:
            if index["df"].get(t, 0) == 0 and not _in_company(t):
                return []
        if strong_terms and not any(_in_company(t) for t in strong_terms):
            return []

    def score(i: int) -> float:
        if not flags["overlap"]:
            return float(bm25_scores[i])
        s = 0.05 * float(bm25_scores[i])
        text_stems = {hw4._stem(t) for t in index["tokenized"][i]}
        strong = sum(1 for t in strong_terms if _term_stems(t) & text_stems)
        weak = sum(1 for t in content_terms if t not in strong_terms and _term_stems(t) & text_stems)
        s += 2.5 * strong + 0.3 * weak
        if "|" in chunks[i].page_content:
            s += 0.5
        meta_year = chunks[i].metadata.get("fiscal_year")
        if year is not None and doc_type == "annual_report":
            if meta_year == year:
                s += 1.5
            elif meta_year == year + 1:
                s += 0.8
            elif meta_year == year - 1:
                s -= 0.3
        return s

    if flags["compare"] and flags["parse"] and len(known) >= 2:
        per_company: dict[str, list[int]] = {}
        for c in known:
            ck = hw4._normalize_name(c)
            idxs = [i for i in cand if hw4._normalize_name(chunks[i].metadata.get("company")) == ck]
            idxs.sort(key=lambda i: -score(i))
            per_company[c] = idxs
        selected: list[int] = []
        for round_no in range(3):
            for c in known:
                if len(selected) < MAX_RETRIEVED and round_no < len(per_company[c]):
                    selected.append(per_company[c][round_no])
        return [chunks[i] for i in selected]

    selected = sorted(cand, key=lambda i: -score(i))[:MAX_RETRIEVED]
    return [chunks[i] for i in selected]


# ----------------------------------------------------------------------------- 变体定义

VARIANTS = [
    ("B0", "朴素 RAG：get_text 压平 + 递归字符切块，纯 BM25，不解析查询、不过滤、不弃权",
     {"chunker": "naive", "parse": False, "type_filter": False,
      "overlap": False, "compare": False, "abstain": False}),
    ("V1", "加入表格转文本与 DOM 章节分块，检索仍为纯 BM25 全库排序",
     {"chunker": "ours", "parse": False, "type_filter": False,
      "overlap": False, "compare": False, "abstain": False}),
    ("V2", "加入查询解析与元数据过滤（公司 / 文档类型 / 年份）",
     {"chunker": "ours", "parse": True, "type_filter": True,
      "overlap": False, "compare": False, "abstain": False}),
    ("V3", "加入词干 + 同义词重叠加分、表格块加成与年份加成",
     {"chunker": "ours", "parse": True, "type_filter": True,
      "overlap": True, "compare": False, "abstain": False}),
    ("V4", "比较题按公司轮流取块，保证两家公司都有上下文",
     {"chunker": "ours", "parse": True, "type_filter": True,
      "overlap": True, "compare": True, "abstain": False}),
    ("V5", "加入不可回答弃权规则（语料外公司 / 未覆盖年份 / 未披露指标）",
     {"chunker": "ours", "parse": True, "type_filter": True,
      "overlap": True, "compare": True, "abstain": True}),
]


def main() -> None:
    corpus = hw4.load_corpus(FOLDER / "corpus")
    questions = hw4.load_json(FOLDER / "questions.json")
    gold = hw4.load_json(FOLDER / "ground_truth.json")

    # 先用我方分块器登记语料内公司，保证 parse_query 能识别已知公司名
    ours_by_file = {fn: hw4.chunk_document(fn, html) for fn, html in corpus.items()}
    ours_chunks = [c for f in sorted(ours_by_file) for c in ours_by_file[f]]
    naive_by_file = {fn: naive_chunk_doc(fn, html) for fn, html in corpus.items()}
    naive_chunk_list = [c for f in sorted(naive_by_file) for c in naive_by_file[f]]

    answerable = [q for q, g in gold.items() if g["evidence"]]
    unanswerable = [q for q, g in gold.items() if not g["evidence"]]

    rows = []
    for name, desc, flags in VARIANTS:
        chunks = naive_chunk_list if flags["chunker"] == "naive" else ours_chunks
        index = build_index_ws(chunks) if flags["chunker"] == "naive" else hw4.build_index(chunks)
        recall = kept = rejected = 0.0
        parse_scores = []
        for qid, question in questions.items():
            result = retrieve_variant(index, question, flags)
            g = gold[qid]
            if flags["parse"]:
                parse_scores.append(hw4.parse_score(hw4.parse_query(question), g))
            if g["evidence"]:
                if hw4.retrieval_hit(result, g):
                    recall += 1
                if result:
                    kept += 1
            else:
                if not result:
                    rejected += 1
        recall /= max(len(answerable), 1)
        kept /= max(len(answerable), 1)
        rejected /= max(len(unanswerable), 1)
        parse_mean = sum(parse_scores) / len(parse_scores) if parse_scores else None
        rows.append({
            "variant": name,
            "description": desc,
            "chunks": len(chunks),
            "parse": f"{parse_mean:.1%}" if parse_mean is not None else "-",
            "recall@5": f"{recall:.1%}",
            "kept": f"{kept:.1%}",
            "rejected": f"{rejected:.1%}",
        })

    out = Path(__file__).parent / "ablation_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'变体':<5}{'块数':>6}{'解析':>8}{'Recall@5':>11}{'保留':>8}{'弃权':>8}")
    for r in rows:
        print(f"{r['variant']:<5}{r['chunks']:>6}{r['parse']:>8}{r['recall@5']:>11}{r['kept']:>8}{r['rejected']:>8}")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
