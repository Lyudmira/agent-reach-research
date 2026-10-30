# Agent Reach Research

Standalone proof of concept using Agent Reach for search, an OpenBiliClaw-style embedding reranker, and last30days-style evidence-linked reports. It does not vendor the latter repositories or claim compatibility with their internal APIs.

## Requirements

Python 3.10+, Agent Reach CLI, an OpenAI-compatible embedding server (Ollama defaults to localhost:11434/v1 with bge-m3). For LLM-assisted query expansion and reports, provide qwen2.5:7b or configure RESEARCH_CHAT_MODEL. Set RESEARCH_LLM_URL for another endpoint. OPENAI_API_KEY is read from the environment if present.

## Usage

    ollama pull bge-m3
    ollama pull qwen2.5:7b
    cd ~/Projects/agent-reach-research
    python3 research.py "recent conversations about inaccurate AI subtitles and alternatives" --channels zhihu,bilibili,youtube,reddit,github,web --output report.md
    python3 -m unittest discover -s tests -v

Add and sign in to optional Agent Reach channels separately. Use --no-llm for retrieval and cosine ranking without generative queries or synthesis (embeddings are still mandatory).

## Zhihu

Agent Reach currently has no native Zhihu channel. This virtual adapter routes searches through Agent Reach web search with site:zhihu.com and checks result hosts before accepting them. It retrieves indexed public results only; it does not guarantee live or exhaustive native Zhihu search or comments.

## Data and limitations

Results are deduplicated by URL, ranked by embedding cosine similarity, and written to SQLite with persistent embeddings, source, date and URL metadata. Re-query the saved vector store without collecting again:

    python3 research.py "new natural language intent" --search-index --db research.sqlite3 --output from-index.md A cited Markdown report is built from results with confirmed dates within the requested time window. Failures per source are explicitly reported. Unknown-dated hits are not presented as fresh.

The OpenBiliClaw-inspired portion is the query planning and embedding ranking pattern, not its complete evolving profile, persistent embedding index or candidate pool. The last30days-inspired report is a separate evidence-grounded generation stage; original scripts for watchlists and multi-source story clustering have not yet been integrated. This is a runnable prototype, not a finished production scheduler. Platform access policies, rate limits and login requirements apply. Research is read-only.
