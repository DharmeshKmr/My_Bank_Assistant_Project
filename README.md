# SBI Personalised Banking Chat Assistant

Multi-agent (CrewAI) assistant with a Chainlit UI that

* answers **transaction questions** over 1 lakh+ rows (max / min amount, company-wise spend, dates, balances, account profile…),
* answers **policy / charges questions** from the SBI PDFs (ATM charges, safe custody, advances, BC channel, privacy, notices, annexures),
* reads **any extra document you attach in the chat** (PDF, DOCX, TXT, MD, Excel/CSV),
* **masks account numbers** and other PII end-to-end.

```
                         ┌────────────────────────── Chainlit UI (app.py) ───────────────────────────┐
 user message ─► INPUT GUARDRAILS ─► Router (regex fast-path → LLM only if ambiguous)
 + attachments     (PII mask, injection,                │
                    unmask/fraud/secret checks)         ▼
                         ┌───────────────┬──────────────┴───────┬────────────────────────────┐
                         ▼               ▼                      ▼                            ▼
                 Transaction Analyst  Policy & Charges      Document Analyst          HYBRID: Analyst ‖ Policy
                 (pandas tool)        Expert (hybrid RAG)   (session RAG)             (parallel) → Composer
                         │               │                      │                            │
                         └───────────────┴─────── tool outputs re-masked ──────────────────────┘
                                                  ▼
                                   OUTPUT GUARDRAILS (PII scrub, scaffolding strip, disclaimer, sources) ─► stream to UI
```

## Run it (Anaconda Prompt / conda terminal)

```bat
cd sbi_banking_assistant
conda env create -f environment.yml
conda activate sbi-bank-ai

copy .env.example .env          (Linux/macOS: cp .env.example .env)
:: edit .env -> set LLM_MODEL and the matching API key (or use Ollama for a fully local run)

:: 1. put your SBI PDFs in  data\pdfs\
:: 2. put your statement (.xlsx / .csv) in  data\transactions\      (optional: attach it in the chat instead)
:: no data yet?  python scripts\make_sample_data.py --rows 150000 --format xlsx

python scripts\ingest.py        :: optional pre-build of the index (otherwise done at first start)
chainlit run app.py -w          :: open http://localhost:8000
```

Terminal-only check (same pipeline, no browser): `python scripts\cli_chat.py` (`/attach <file>`, `/status`, `/quit`).
Unit tests (no LLM / no internet): `pytest -q`.

First start downloads the local embedding model (~130 MB, needs internet once; afterwards everything except the LLM call runs offline)
and indexes the PDFs (a minute or two for ~10 MB). Later starts reuse the index and only re-embed new / changed PDFs.

## Why this process (sequential vs hierarchical vs managerial)

| | Sequential (chosen) | Hierarchical |
|---|---|---|
| Extra LLM calls per question | 0 – 1 (router only if ambiguous) | manager plans + delegates + reviews: 2-4 more |
| Latency / cost | lowest | highest |
| Failure modes | few, deterministic wiring | manager may mis-delegate or loop |
| Good for | well-defined specialists (our case) | open-ended, unknown task decomposition |

* A cheap router picks the intent, then a **small crew containing only the needed agents** is built.
* `HYBRID` questions ("how much ATM charges did I pay and what is the official fee?") run the Transaction Analyst and Policy Expert
  **in parallel** (async tasks), then a Composer merges them.
* Prefer to compare? Set `CREW_PROCESS=hierarchical` in `.env` – a manager LLM then delegates to the same specialists.

## How the three hard requirements are met

**1 lakh+ transactions, fast and exact.** The LLM never reads the table. It calls `transaction_analytics`, a pandas tool with
structured arguments (operation, direction, period/dates, company, channel, category, amount range, group-by…). Statement is parsed once
(header-row auto-detection, `1,00,000.00 Cr` style numbers, Excel numeric accounts, many date formats), enriched
(channel, **company/counterparty extracted from UPI/NEFT/IMPS/POS narration**, spend category) and cached. Measured on 150 000 rows
(sandbox CPU): first parse 16 s (CSV) / 27 s (XLSX; installing `python-calamine`, already in requirements, is used automatically and should be faster - not measured here), cached reload 0.13 s, queries 15–175 ms.
Misspelt company names return "did you mean…" suggestions. "Last month / this year" are relative to the **last date in the statement**.

**PDFs + annexures (≈10 MB) + your own uploads.** PyMuPDF extracts text *and tables* (charge schedules are tables; each table chunk repeats its
header row). Retrieval is **hybrid**: local bge-small embeddings in ChromaDB + BM25, merged by Reciprocal Rank Fusion, with a relevance
gate so the bot says "not found in the loaded documents" instead of guessing. When two documents disagree (e.g. *Service Charges as on
30.09.2024* vs *ATM revision w.e.f. 1 Dec 2025*) the Policy Expert is told to prefer the most recent effective date. `read_document`
lets it summarise whole circulars. Files attached in chat go into a **private, per-chat index that is deleted when the chat ends**;
an attached CSV/XLSX that looks like a bank statement replaces the statement for that chat only.

**Guardrails & privacy** (all deterministic code in `banking_ai/guardrails.py`, not prompts):

| Layer | What happens |
|---|---|
| Input | length cap; prompt-injection, "show full account number / unmask", fraud-help requests are refused; PIN/OTP/CVV/passwords stripped; PAN, Aadhaar, card, phone, e-mail, UPI IDs masked before any LLM sees them |
| Data | account numbers masked at load (`XXXXXXX8901`), UPI refs/IDs masked inside narrations, raw values never kept |
| Tools | every tool result is masked again and length-capped |
| Output | PII scrub, agent scaffolding removed, SBI-document disclaimer + source citations on policy answers |
| Privacy | telemetry disabled (CrewAI, Chroma, HF); local embeddings; per-session uploads wiped; audit log (`logs/audit.jsonl`) holds masked text only; use Ollama for a zero-cloud setup |

## Files

```
app.py                 Chainlit UI (starters, attachments, live agent steps, streaming)
config.py / .env       settings
banking_ai/
  guardrails.py        masking + input/output checks + audit
  transactions.py      loader, enrichment, query engine
  rag.py               extraction, chunking, hybrid retrieval, session indexes
  tools.py             CrewAI tools
  routing.py           intent fast-path
  crew.py              agents, tasks, process, error handling
  session.py           per-chat state, upload handling
  bootstrap.py         start-up (index + load data)
scripts/ ingest.py · cli_chat.py · make_sample_data.py        tests/test_core.py
```

## Tuning & troubleshooting

* **Wrong / missing answers from PDFs** – raise `TOP_K`, lower `MIN_SIMILARITY` (0.30), or try `EMBED_MODEL=BAAI/bge-base-en-v1.5`; rebuild with `python scripts\ingest.py --rebuild`.
* **Scanned / image-only PDFs** (e.g. a web page "printed to PDF" as pictures) are OCR'd automatically via `rapidocr-onnxruntime` (pip only; PyMuPDF+Tesseract is used first if you happen to have it). OCR is slower (a few seconds per page). If it is missing you now get an explicit message telling you to install it.
* **New PDFs while the app is running** – dropping a file into `data/pdfs/` is picked up on the next question (the first question after that waits while it is embedded).
* **Attached file ignored?** With an attachment in the chat, policy-style questions go to the Document Analyst, which searches your file first and the official SBI index second.
* **Statement not recognised** – needs a header row containing DATE and WITHDRAWAL/DEPOSIT (or Debit/Credit) columns; other column names can be added to `_ALIASES` in `transactions.py`. Add merchants/categories in `_CATEGORY_RULES`.
* **Offline embedding model** – download once, then set `EMBED_MODEL` to the local folder path.
* **pip dependency conflict between crewai and chainlit** – install each with a fresh resolver (`pip install -U crewai chainlit`) or keep them in the same env using `uv pip install -r requirements.txt`.
* **Slow answers** – use a fast model (e.g. `gpt-4o-mini`, a Haiku-class model) and keep `CREW_PROCESS=sequential`.
* Not financial advice: the assistant states facts from your data and SBI documents only.

## Look & feel (public/ folder)

| File | What it controls |
|---|---|
| `public/theme.json` | **Colours** (light + dark), corner radius, font. Values are HSL triplets, e.g. `"--primary": "217 88% 40%"`. Change `--primary` to re-brand everything. |
| `public/custom.css` | Shapes and motion: gradient user bubbles, fade-in messages, glowing message box, card-style starters, pill buttons, neat tables, slim scrollbars. |
| `public/logo_light.png`, `logo_dark.png` | Header logo for light / dark mode (replace with your own PNGs of the same names). |
| `app.py` top (`cl_config.ui...`) | App name, description and default theme (dark). |

Chainlit's inner CSS class names can change between versions; if a CSS rule stops working press F12, inspect the element and adjust the selector. If the stylesheet does not load at all, add `custom_css = "/public/custom.css"` under `[UI]` in the auto-generated `.chainlit/config.toml`.

**Typing speed.** Answers appear word by word (about 55 words/s; long answers speed up so they never take more than ~6 s). Change it live with the *Typing speed* slider in the chat settings, or edit `DEFAULT_WORDS_PER_SEC` / `MAX_STREAM_SECONDS` in `app.py`.
(CrewAI returns the finished answer at once, so this is a presentation effect, not token-by-token model streaming.)

**Extras:** quick-action buttons under each answer (📈 monthly trend chart, 🏢 top-payees chart, follow-up questions, ⬇️ save chat as a masked .md file), live "Agents at work" panel, intent/time footer, starter cards. Charts need `plotly` (in requirements.txt) and are computed directly from the statement, so they are instant and exact.

## Where does the transaction file come from?

Nothing is hard-coded: `config.py` sets `transactions_dir` (default `data/transactions`, override with `TRANSACTIONS_DIR` in `.env`);
at start-up `bootstrap.load_resources` calls `TransactionStore.from_folder(...)`, which loads **every** `.csv / .tsv / .xlsx / .xlsm / .xls` in that folder,
detects the header row and columns by name, skips files that are not statements, and merges the rest (duplicates removed). Remove the sample file when you add real data.
Files added or changed while the app runs are picked up on the next question. A statement attached in chat overrides the default for that chat only.
