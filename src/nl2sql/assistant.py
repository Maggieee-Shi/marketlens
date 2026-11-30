"""Natural-language-to-SQL assistant over the Olist SQLite warehouse.

Pipeline
  1. Retrieve: TF-IDF over the schema docs picks the top-k relevant tables.
  2. Generate: an LLM writes one SQLite SELECT using only those tables.
  3. Guard: reject anything that isn't a single read-only SELECT/WITH, and run it
     on a read-only connection with a row limit.
  4. Self-correct: if SQLite raises an error, send the error back once for a fix.

Usage (works with either provider; picked from whichever key is set)
  export ANTHROPIC_API_KEY=sk-ant-...      # Claude
  # or
  export OPENAI_API_KEY=sk-proj-...        # OpenAI
  python -m src.nl2sql.assistant "Which 5 categories had the highest late-delivery rate?"

Override the model with NL2SQL_MODEL, or force a provider with NL2SQL_PROVIDER=anthropic|openai.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schema_docs import SCHEMA_DOCS, table_card

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "warehouse.db"
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-5.6-luna"}
MAX_ROWS = 200

SYSTEM_PROMPT = """You are a careful analytics engineer. Write ONE SQLite query that answers the
user's question using only the tables given. Rules:
- Output only the SQL, no explanation and no markdown fences.
- Read-only: SELECT or WITH ... SELECT only.
- Prefer fct_orders; it already joins orders, payments, reviews and categories.
- Revenue = SUM(payment_value).
- For delivery metrics, use delivered orders (order_status = 'delivered'). For other metrics,
  including reviews, only filter by status when the question asks; if it says "all", add no
  status filter.
- Exclude rows where a grouping column is NULL unless the question asks about missing values.
- Only return rows that exist in the data; don't add calendar rows (e.g. months with no orders).
- Count customers with COUNT(DISTINCT customer_unique_id).
- Rates are fractions between 0 and 1; round money and rates to 4 decimals with ROUND().
- Timestamps are text 'YYYY-MM-DD HH:MM:SS'; use purchase_month for monthly grouping.
"""

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|pragma|replace|vacuum)\b", re.I)


class SchemaRetriever:
    def __init__(self, k: int = 4):
        self.k = k
        self.names = list(SCHEMA_DOCS)
        docs = [table_card(n) for n in self.names]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(docs)
        self.matrix = self.vec.transform(docs)

    def retrieve(self, question: str) -> list[str]:
        sims = cosine_similarity(self.vec.transform([question]), self.matrix)[0]
        ranked = [self.names[i] for i in sims.argsort()[::-1]]
        top = ranked[: self.k]
        if "fct_orders" not in top:          # the fact table is almost always needed
            top = ["fct_orders"] + top[: self.k - 1]
        return top


def clean_sql(text: str) -> str:
    text = re.sub(r"^```(?:sql)?|```$", "", text.strip(), flags=re.M).strip()
    return text.rstrip(";").strip()


def check_sql(sql: str) -> None:
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        raise ValueError("only SELECT/WITH queries are allowed")
    if ";" in sql:
        raise ValueError("only one statement is allowed")
    if FORBIDDEN.search(sql):
        raise ValueError("write/DDL keywords are not allowed")


def run_sql(sql: str, db_path: Path = DB_PATH) -> list[tuple]:
    check_sql(sql)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return con.execute(sql).fetchmany(MAX_ROWS)
    finally:
        con.close()


@dataclass
class Answer:
    question: str
    tables: list[str]
    sql: str
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    retried: bool = False
    latency_s: float = 0.0


class NL2SQLAssistant:
    def __init__(self, llm=None, k: int = 4):
        self.retriever = SchemaRetriever(k=k)
        self.llm = llm or make_llm()

    def ask(self, question: str) -> Answer:
        t0 = time.time()
        tables = self.retriever.retrieve(question)
        context = "\n\n".join(table_card(t) for t in tables)
        prompt = f"{context}\n\nQuestion: {question}\nSQL:"
        sql = clean_sql(self.llm(SYSTEM_PROMPT, prompt))
        ans = Answer(question, tables, sql)
        try:
            ans.rows = run_sql(sql)
        except Exception as e:  # one self-correction round with the error message
            fix_prompt = (f"{prompt}\n{sql}\n\nThat query failed with: {e}\n"
                          "Return a corrected SQLite query only.")
            ans.sql, ans.retried = clean_sql(self.llm(SYSTEM_PROMPT, fix_prompt)), True
            try:
                ans.rows = run_sql(ans.sql)
            except Exception as e2:
                ans.error = str(e2)
        ans.latency_s = round(time.time() - t0, 2)
        return ans


def make_llm():
    """Pick the provider from NL2SQL_PROVIDER, else from whichever API key is set."""
    provider = os.environ.get("NL2SQL_PROVIDER", "").lower()
    anth, oai = os.environ.get("ANTHROPIC_API_KEY", ""), os.environ.get("OPENAI_API_KEY", "")
    if anth and not anth.startswith("sk-ant-"):
        raise SystemExit("ANTHROPIC_API_KEY doesn't look like an Anthropic key (should start with "
                         "sk-ant-). For an OpenAI key, use OPENAI_API_KEY instead.")
    if not provider:
        provider = "anthropic" if anth else "openai" if oai else ""
    if not provider:
        raise SystemExit("Set ANTHROPIC_API_KEY or OPENAI_API_KEY first.")
    model = os.environ.get("NL2SQL_MODEL", DEFAULT_MODELS[provider])
    return AnthropicLLM(model) if provider == "anthropic" else OpenAILLM(model)


class OpenAILLM:
    def __init__(self, model: str):
        import openai
        self.client = openai.OpenAI()
        self.model = model

    def __call__(self, system: str, prompt: str) -> str:
        resp = self.client.responses.create(
            model=self.model, instructions=system, input=prompt, max_output_tokens=2000,
        )
        return resp.output_text


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def __call__(self, system: str, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model, max_tokens=800,
            system=system, messages=[{"role": "user", "content": prompt}],
        )
        # the response can contain non-text blocks; keep only the text
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What was total revenue by month in 2017?"
    a = NL2SQLAssistant().ask(q)
    print(f"tables: {a.tables}\n\n{a.sql}\n")
    print(a.error or "\n".join(map(str, a.rows[:20])))
