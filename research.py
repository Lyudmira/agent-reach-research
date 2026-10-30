"""Cross-platform active research: Agent Reach + Zhihu + embeddings + cited briefs.

Requires an installed agent-reach CLI and an OpenAI-compatible embeddings endpoint.
No credentials are persisted. All external source failures are reported, never hidden.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_CHANNELS = "zhihu,bilibili,youtube,reddit,github,xiaohongshu,twitter,web"
PLATFORM_DOMAINS = {"zhihu": ("zhihu.com", "zhuanlan.zhihu.com")}
DATE = dt.timezone.utc


def ai_request(path, payload, *, base=None, model_key="OPENAI_API_KEY", timeout=80):
    endpoint = (base or os.getenv("RESEARCH_LLM_URL", "http://127.0.0.1:11434/v1")).rstrip("/")
    req = urllib.request.Request(
        endpoint + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {os.environ[model_key]}"} if os.getenv(model_key) else {}),
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def chat(prompt, *, system, model=None):
    name = model or os.getenv("RESEARCH_CHAT_MODEL", "qwen2.5:7b")
    response = ai_request("/chat/completions", {
        "model": name, "temperature": 0.2,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    })
    return response["choices"][0]["message"]["content"]


def parse_json_object(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM did not return a JSON object") from None
        return json.loads(text[start : end + 1])


def plan_queries(topic, count=3, use_llm=True):
    if not use_llm:
        return [topic]
    try:
        raw = chat(
            f"Goal: {topic}\nReturn JSON {{\"queries\": [..]}} with 2-{count} short search queries, "
            "including Chinese and English synonyms where relevant. Do not invent facts.",
            system="You plan targeted searches for cross-platform research. Return JSON only.",
        )
        found = parse_json_object(raw).get("queries", [])
        queries = [topic] + [str(x).strip() for x in found if isinstance(x, str) and x.strip()]
        return list(dict.fromkeys(queries))[:count]
    except (OSError, KeyError, ValueError, urllib.error.URLError) as exc:
        print(f"warning: query planning unavailable: {exc}", file=sys.stderr)
        return [topic]


def reach(channel, query, limit, *, runner=subprocess.run):
    if channel == "zhihu":
        # Agent Reach currently has no built-in Zhihu channel. Query Exa using
        # site restrictions and VERIFY result URLs instead of relabeling web hits.
        actual_channel, actual_query = "web", f"site:zhihu.com {query}"
    else:
        actual_channel, actual_query = channel, query
    proc = runner(
        ["agent-reach", actual_channel, "search", actual_query, "--limit", str(limit)],
        capture_output=True, text=True, timeout=85, check=False,
    )
    if proc.returncode:
        raise RuntimeError(f"{channel}: {(proc.stderr or proc.stdout).strip()[:400]}")
    data = json.loads(proc.stdout)
    if not data.get("ok"):
        raise RuntimeError(f"{channel}: {str(data.get('error') or data)[:350]}")
    items = data.get("items") or data.get("results") or []
    if isinstance(items, dict):
        items = items.get("items", [])
    if not isinstance(items, list):
        raise ValueError(f"{channel}: unexpected response items shape")
    normalized = [normalize(channel, row, query) for row in items if isinstance(row, dict)]
    return [item for item in normalized if item is not None]


def normalize(channel, raw, query):
    url = str(raw.get("url") or raw.get("link") or "").strip()
    if channel == "zhihu":
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if host != "zhihu.com" and not host.endswith(".zhihu.com"):
            return None
    title = str(raw.get("title") or raw.get("name") or "")
    content = str(raw.get("text") or raw.get("description") or raw.get("content") or "")
    published = str(raw.get("published_at") or raw.get("date") or "")
    author = str(raw.get("author") or "")
    if not url or not (title or content):
        return None
    return {
        "id": hashlib.sha256(url.split("#")[0].encode()).hexdigest()[:20],
        "source": channel, "query": query, "url": url,
        "title": title[:500], "text": content[:12000], "author": author,
        "published_at": published, "retrieved_at": dt.datetime.now(DATE).isoformat(),
    }


def collect(channels, queries, limit, *, search=reach, workers=4):
    tasks = [(c, q) for c in channels for q in queries]
    entries, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(search, c, q, limit): (c, q) for c, q in tasks}
        for future in concurrent.futures.as_completed(futures):
            channel, query = futures[future]
            try:
                entries.extend(x for x in future.result() if x is not None)
            except Exception as exc:
                errors.append(f"{channel} [{query}]: {exc}")
    dedup = {}
    for item in entries:
        dedup.setdefault(item["id"], item)
    return list(dedup.values()), sorted(errors)


def embed(texts, model=None, *, batch_size=16):
    if not texts:
        return []
    model = model or os.getenv("RESEARCH_EMBED_MODEL", "bge-m3")
    vectors = []
    for i in range(0, len(texts), batch_size):
        payload = {"model": model, "input": texts[i:i + batch_size]}
        response = ai_request("/embeddings", payload)
        rows = sorted(response["data"], key=lambda r: r.get("index", 0))
        if len(rows) != len(payload["input"]):
            raise RuntimeError("embedding service returned incomplete batch")
        vectors.extend([r["embedding"] for r in rows])
    if any(len(v) != len(vectors[0]) for v in vectors):
        raise RuntimeError("embedding vector dimension mismatch")
    return vectors


def similarity(a, b):
    if len(a) != len(b):
        raise ValueError("embedding dimension mismatch")
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / (na*nb) if na and nb else 0.0


def rank_items(topic, items, top_k=12, *, embed_fn=embed):
    if not items:
        return []
    passages = [(x["title"] + "\n" + x["text"])[:3500] for x in items]
    vectors = embed_fn([topic] + passages)
    ranked = [dict(item, score=round(similarity(vectors[0], vec), 5), embedding=vec)
              for item, vec in zip(items, vectors[1:])]
    return sorted(ranked, key=lambda x: x["score"], reverse=True)[:top_k]


def persist(path, topic, ranked, errors):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS observations (
          id TEXT PRIMARY KEY, url TEXT NOT NULL, source TEXT NOT NULL,
          title TEXT, content TEXT, author TEXT, published_at TEXT,
          retrieved_at TEXT, score REAL, query_text TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS vectors (
          id TEXT PRIMARY KEY, model TEXT NOT NULL, vector_json TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS runs (
          id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT,
          topic TEXT, result_count INTEGER, errors TEXT)""")
        for x in ranked:
            if "embedding" in x:
                conn.execute("INSERT OR REPLACE INTO vectors (id,model,vector_json) VALUES (?,?,?)",
                             (x["id"], os.getenv("RESEARCH_EMBED_MODEL", "bge-m3"), json.dumps(x["embedding"])))
            conn.execute("""INSERT OR REPLACE INTO observations
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (x["id"], x["url"], x["source"], x["title"], x["text"],
                 x["author"], x["published_at"], x["retrieved_at"],
                 x["score"], x["query"]))
        conn.execute("INSERT INTO runs (created_at,topic,result_count,errors) VALUES (?,?,?,?)",
                     (dt.datetime.now(DATE).isoformat(), topic, len(ranked),
                      json.dumps(errors, ensure_ascii=False)))


def search_index(path, topic, top_k, *, embed_fn=embed):
    """Semantic search across persisted observations using stored vectors."""
    if not path.exists():
        raise FileNotFoundError(f"No research index at {path}")
    query = embed_fn([topic])[0]
    model = os.getenv("RESEARCH_EMBED_MODEL", "bge-m3")
    with sqlite3.connect(path) as conn:
        records = conn.execute("""SELECT o.id,o.url,o.source,o.title,o.content,o.author,
            o.published_at,o.retrieved_at,o.query_text,v.vector_json FROM observations o
            JOIN vectors v ON o.id=v.id WHERE v.model=?""", (model,)).fetchall()
    out = []
    for row in records:
        vector = json.loads(row[9])
        try:
            score = round(similarity(query, vector), 5)
        except ValueError:
            continue
        out.append(dict(zip(("id","url","source","title","text","author","published_at",
                             "retrieved_at","query"), row[:9]), score=score))
    return sorted(out, key=lambda x: x["score"], reverse=True)[:top_k]


def recent(item, days):
    value = item.get("published_at", "").strip()
    if not value:
        return False
    try:
        moment = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=DATE)
        return dt.datetime.now(DATE) - dt.timedelta(days=days) <= moment <= dt.datetime.now(DATE)
    except ValueError:
        return False


def report(topic, rows, errors, *, days=30, generate=True):
    now = dt.datetime.now(DATE).strftime("%Y-%m-%d %H:%M UTC")
    recent_rows = [x for x in rows if recent(x, days)]
    unknown = [x for x in rows if not x.get("published_at")]
    evidence_rows = recent_rows  # Strict recent window: unknown dates never silently count.
    head = f"# {topic} — 近 {days} 天跨平台研究\n\n生成时间：{now}\n\n"
    head += (f"检索得到 {len(rows)} 条相关结果，其中 {len(recent_rows)} 条有可验证的"
             f"近 {days} 天发布时间；{len(unknown)} 条缺少发布时间，未计入近 {days} 天结论。\n\n")
    refs = "\n".join(
        f"[{i}] {x['title'] or '未命名'} | {x['source']} | {x['published_at']} "
        f"| score={x['score']:.3f} | {x['url']}\n{x['text'][:900]}"
        for i, x in enumerate(evidence_rows, 1)
    )
    if generate and refs:
        try:
            narrative = chat(
                f"Research question: {topic}\nEvidence:\n{refs[:26000]}\n"
                "Write a Chinese Markdown briefing with: key findings, disagreements, trends, "
                "limitations and actionable next steps. Cite every factual claim with [1], [2] etc. "
                "Only cite IDs present in evidence. Do not invent sources, dates or quotations.",
                system="Evidence-grounded research analyst. Strictly use supplied evidence. "
                       "When sources are insufficient say so explicitly.",
            )
        except Exception as exc:
            narrative = f"报告模型未能生成综合分析：{exc}"
    elif not evidence_rows:
        narrative = "没有找到发布时间可验证且处于时间范围内的证据，暂不能形成近30天趋势判断。"
    else:
        narrative = "未启用 LLM 综合分析，以下为经过向量匹配和时间筛选的候选证据。"
    output = head + "## 研究结论\n\n" + narrative + "\n\n## 可追溯证据\n\n"
    if evidence_rows:
        output += "\n".join(f"- [{i}] [{x['title'] or x['url']}]({x['url']}) "
                            f"({x['source']}, {x['published_at']}, 相似度 {x['score']:.3f})"
                            for i, x in enumerate(evidence_rows, 1)) + "\n"
    else:
        output += "无符合时间要求的证据。\n"
    if rows and not evidence_rows:
        output += "\n## 待核实的搜索命中\n\n" + "\n".join(
            f"- [{x['title'] or x['url']}]({x['url']}) ({x['source']}, "
            f"发布时间：{x['published_at'] or '未知'})" for x in rows
        ) + "\n"
    if errors:
        output += "\n## 数据源故障与覆盖缺口\n\n" + "\n".join(
            f"- {err}" for err in errors) + "\n"
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", help="Natural-language research intent")
    parser.add_argument("--channels", default=DEFAULT_CHANNELS)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("report.md"))
    parser.add_argument("--db", type=Path, default=Path("research.sqlite3"))
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--search-index", action="store_true", help="Semantic search over saved vectors, without new retrieval")
    args = parser.parse_args(argv)
    channels = [x.strip() for x in args.channels.split(",") if x.strip()]
    if min(args.limit, args.queries, args.top_k, args.days) < 1:
        parser.error("numeric limits must be positive")
    if args.search_index:
        try:
            ranked = search_index(args.db, args.topic, args.top_k)
        except Exception as exc:
            parser.exit(2, f"Index search failed: {exc}\n")
        rows, errors = ranked, []
    else:
        queries = plan_queries(args.topic, args.queries, not args.no_llm)
        rows, errors = collect(channels, queries, args.limit)
        if rows:
            try:
                ranked = rank_items(args.topic, rows, args.top_k)
            except Exception as exc:
                parser.exit(2, f"Embedding failure (no fake relevance scores used): {exc}\n")
        else:
            ranked = []
        persist(args.db, args.topic, ranked, errors)
    result = report(args.topic, ranked, errors, days=args.days, generate=not args.no_llm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8")
    print(json.dumps({"report": str(args.output), "hits": len(rows),
                      "ranked": len(ranked), "errors": errors}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
