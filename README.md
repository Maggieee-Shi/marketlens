# MarketLens: E-Commerce Customer Analytics & NL-to-SQL Assistant

**[📊 Live Tableau dashboard](https://public.tableau.com/app/profile/qiannan.shi/viz/MarketLens-OlistE-CommerceAnalytics/MarketLensDashboard)** · **[💻 Code](https://github.com/Maggieee-Shi/marketlens)**

MarketLens analyzes 99K real orders from **Olist**, a Brazilian online marketplace (2016–2018), to answer three business questions:

1. **Who are our customers, and where does revenue come from?** RFM segmentation with k-means.
2. **What drives bad reviews?** A hypothesis test plus a model that flags orders at risk of a 1–2 star review.
3. **Can non-technical teammates ask the data questions in plain English?** An LLM assistant that turns questions into SQL, scored for accuracy on 30 labeled questions.

**Stack:** PySpark · pandas · scikit-learn · SciPy · SQLite · OpenAI API (Claude also supported) · Tableau Public

## Key findings

| | |
|---|---|
| **Late delivery is the biggest driver of bad reviews** | Late orders get a 1–2 star review **54.5%** of the time, vs **9.2%** for on-time orders (**5.9×**; +45.2 pp, 95% CI 44.1–46.4 pp; two-proportion z = 113.3, p < 0.001). The rate jumps from 20% at 0–3 days late to 62% at 3–7 days late, so the first 3 days are the window to intervene. |
| **Revenue is concentrated in high-value one-time buyers** | k-means (k = 4 by silhouette) on 93K customers: high-value one-time buyers are **30% of customers but 57.5% of revenue**. They also have the highest late-delivery share (10%) and the lowest average review (4.04). |
| **Repeat purchase is rare** | Only **3.0%** of customers bought more than once, so retention is the biggest growth lever. |
| **At-risk orders can be flagged early** | Gradient boosting trained on earlier months and tested on later ones (out-of-time split): ROC-AUC **0.71**, PR-AUC **0.35** vs a 10.4% base rate. Flagging the top 10% riskiest orders catches **38%** of negative reviews at **39% precision (3.8× the base rate)**. |

![Negative reviews by delivery timing](outputs/figures/lateness_vs_reviews.png)

## Project structure

```
src/
  etl_spark.py          PySpark: 8 raw CSVs -> order-level fact table (parquet) + SQLite warehouse
  segmentation.py       RFM features, k-means, silhouette-based k, segment profiles
  review_model.py       late vs on-time hypothesis test; negative-review classifier
  export_tableau.py     tidy CSV extracts for the Tableau dashboard + README chart
  nl2sql/
    schema_docs.py      table and column docs the retriever indexes
    assistant.py        retrieve tables -> LLM writes SQL -> guardrails -> run -> self-correct
    eval_set.json       30 questions (10 easy / 10 medium / 10 hard) with gold SQL
    evaluate.py         execution-accuracy eval, retrieval recall, latency
outputs/                results JSON, Tableau extracts, figures
```

## NL-to-SQL assistant

```
question ──► TF-IDF schema retrieval (top 4 of 8 tables) ──► LLM writes SQLite
        ──► guardrails (single SELECT/WITH, no DDL/DML, read-only connection, row cap)
        ──► execute ──► on error, send the error back once for a fix
```

**How it's evaluated:** every question has a hand-written gold query. A prediction is correct when the gold result's columns all appear in the predicted result with the same rows (order-insensitive, numbers compared to 2 decimals; extra columns allowed). *Strict* accuracy also requires no extra columns. One genuinely ambiguous question (Q28: installments per order vs per payment) accepts both readings. Schema retrieval recall is **30/30**: the retriever surfaces every table each gold query needs.

Results with `gpt-5.6-luna`, 4 retrieved tables:

| Metric | Result |
|---|---|
| **Execution accuracy** | **90% (27/30)** |
| Strict accuracy (no extra columns) | 80% (24/30) |
| Easy / medium / hard | 10/10 · 9/10 · 8/10 |
| Valid SQL rate | 100% |
| Average latency | 2.95 s |

**Error analysis.** The first run scored 57%. Reviewing the 13 misses showed two kinds of problems:
- **Scorer too strict (5 cases):** correct answers that included an extra column, such as the order count used in a filter. The scorer now allows extra columns. 57% → 73%.
- **Prompt issues (4 cases):** the default "use delivered orders for review metrics" overrode questions that said "all orders" (2); a NULL payment type showed up as a group (1); months with no orders were added (1). Three general prompt rules fixed these.
- **Ambiguous question (1 case):** Q28 now accepts both the per-order and per-payment reading. Together with the prompt fixes: 73% → 90%.

The 3 remaining misses (Q14, Q22, Q25) return the right numbers labeled `'late'`/`'on-time'` instead of `1`/`0`. They are correct on manual review, but the scorer deliberately does not fuzzy-match labels, because that could also accept swapped labels.

*Caveat:* the same 30 questions were used to find these issues, so this is a development set. A held-out set of new questions is the next step.

```bash
export OPENAI_API_KEY=...                # or ANTHROPIC_API_KEY=... for Claude
python -m src.nl2sql.assistant "Which 5 categories with 500+ orders have the lowest review score?"
python -m src.nl2sql.evaluate            # full eval -> outputs/nl2sql_eval_k4.json
python -m src.nl2sql.evaluate --rescore  # re-score saved SQL without API calls
python -m src.nl2sql.evaluate --k 8      # ablation: whole schema in the prompt
```

## Run it

```bash
pip install -r requirements.txt          # PySpark 3.5 needs Java 17 (not 24+); see below
bash scripts/download_data.sh            # Kaggle API, or download the CSVs into data/raw/
bash scripts/run_all.sh                  # ETL -> segmentation -> model -> Tableau extracts
```

On macOS with a newer default Java: `brew install openjdk@17`, then
`export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"` before running.

## Tableau dashboard

**Live:** [MarketLens dashboard on Tableau Public](https://public.tableau.com/app/profile/qiannan.shi/viz/MarketLens-OlistE-CommerceAnalytics/MarketLensDashboard)

Built from `outputs/tableau/MarketLens_Tableau.xlsx` (one sheet per extract below):
- `monthly_kpis.csv`: orders, customers, revenue, AOV, late rate, negative-review rate by month
- `state_fulfillment.csv`: delivery time, late rate and freight ratio by customer state (map)
- `category_performance.csv`: revenue, review score and late rate by category
- `segment_summary.csv`: customer and revenue share per RFM segment
- `lateness_vs_reviews.csv`: negative-review rate by delivery timing


## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0). Raw data is not committed.
