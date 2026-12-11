# Clinical Trial Literature Screener (multi-agent prototype)

I built a multi-agent system that answers questions about **metformin and cardiovascular outcomes
in adults with type 2 diabetes**. It retrieves studies (RAG over 8 synthetic abstracts + live PubMed
search), screens them against fixed eligibility rules, writes a cited plain-language summary,
has it checked by a Critic agent, and emails it **only after a human approves the exact version**.

My main goal was **trust**: every decision should be explainable, every claim cited, and nothing
should be sent or invented without a check.

> Prototype output for an assessment exercise. **Not medical advice.** The screening rules are
> assessment rules, not a clinical guideline. Synthetic records are fictional and are always
> reported separately from real PubMed publications.

**Quick links:** [Evaluation table](EVALUATION.md) · [Answers to the sample questions](ANSWERS.md) ·
[LangSmith screenshots](docs/screenshots/)

---

## 1. Setup

Requirements: Python 3.12, a Google account. Everything used here has a free tier.

```powershell
git clone https://github.com/vivekjonnalagithub/clinical-trial-screener.git
cd clinical-trial-screener
python -m venv .venv
.venv\Scripts\Activate.ps1            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt       # exact versions used: requirements.lock.txt
pip install -e .
copy .env.example .env                # macOS/Linux: cp .env.example .env
```

Fill in `.env` (it is git-ignored; never commit it):

| Setting | Where to get it |
|---|---|
| `GEMINI_API_KEY` | https://aistudio.google.com/apikey |
| `LANGSMITH_API_KEY` | https://smith.langchain.com → Settings → API keys (tracing; optional) |
| `NCBI_API_KEY` | Optional, raises the PubMed rate limit |
| `EMAIL_TO` | The recipient for the demo (use your own address) |

Check the setup (prints no keys):

```powershell
python check_setup.py
```

### Gmail (only needed for the email step)

1. In [Google Cloud Console](https://console.cloud.google.com), create a project and **enable the Gmail API**.
2. **OAuth consent screen:** user type *External*, publishing status *Testing*, add your own address as a **test user**.
3. **Credentials → Create OAuth client ID → Desktop app.** Download the JSON and save it as
   `secrets/credentials.json` (the `secrets/` folder is git-ignored).
4. The first time you approve an email, a browser opens. Choose your test account. Google shows
   *"Google hasn't verified this app"* (expected for a personal test app): click **Continue**, then
   **Allow**. The token is saved to `secrets/token.json`.
5. Only the `gmail.send` scope is requested. In Testing mode the token expires after about 7 days;
   delete `secrets/token.json` to sign in again.

## 2. How to run

```powershell
# Full run: report -> human review -> Gmail (only after you approve)
python -m screener.cli "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"

# Report only, no email step
python -m screener.cli --no-email "Which synthetic studies qualify under the screening rules?"
python -m screener.cli --no-email "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?"

# Evaluation table (13 scenarios, writes EVALUATION.md; sends no email)
python -m screener.evaluate

# Answers to the 3 sample questions (writes ANSWERS.md)
python -m screener.answers

# Tests
python -m pytest              # offline tests (fakes; no keys or network needed)
python -m pytest -m live      # live tests (real Gemini + PubMed)
```

At the review screen: **A** approve and send, **R** reject, **C** request changes
(recipient, subject, or the summary text). Every run is saved in `runs/<run_id>/`
(report, decisions, approval and delivery status).

## 3. Architecture

```mermaid
flowchart TD
    Q[Question] --> C{check_question<br/>validate + route}
    C -- off-topic / invalid --> STOP[Stop with a clear message]
    C -- synthetic / pubmed / both --> S[Search / Retrieval agent<br/>RAG over 8 synthetic abstracts<br/>+ live PubMed E-utilities]
    S --> E[Eligibility agent<br/>AI extracts facts with exact quotes<br/>code verifies quotes + applies rules]
    E --> W[Summarizer agent<br/>code builds evidence table<br/>AI writes cited summary]
    W --> K{Critic agent<br/>code checks + AI review}
    K -- major issue, fewer than 2 rewrites --> W
    K -- approved, or limit reached --> F[finalize: report + run record]
    F --> H{Human review<br/>approve / reject / change}
    H -- change text --> W2[Writer + Critic again] --> H
    H -- reject --> N[Nothing sent; recorded]
    H -- approve --> G[Gmail: send the exact approved version once<br/>fingerprint + delivery logbook]
```

I used a LangGraph `StateGraph` as the **Orchestrator**: one shared state is passed between nodes,
and conditional edges decide routing, the revision loop and stopping.

| Agent | Responsibility | File |
|---|---|---|
| Search / Retrieval | RAG (MiniLM embeddings + FAISS) over the synthetic set; PubMed esearch + efetch; keeps IDs, text, URLs | `rag.py`, `pubmed.py` |
| Eligibility | AI extracts 6 facts, each with an exact quote; code verifies quotes and applies the rules | `eligibility.py`, `evidence.py` |
| Summarizer | Code builds the evidence table from verified details; AI writes the cited summary (synthetic and PubMed kept apart) | `summarizer.py` |
| Critic | Code checks citations and numbers; AI checks overclaiming, ignored contradictions, pooling, missing context | `critic.py` |
| Orchestrator | Routing, bounded revision loop, graceful degradation, run records | `graph.py` |
| Approval + delivery | Review screen, fingerprint, delivery logbook, Gmail | `approval.py`, `gmail.py`, `cli.py` |

All agents share one Gemini helper I wrote (`llm.py`): structured JSON output validated with Pydantic,
temperature 0, retries with backoff, a fallback model, a circuit breaker and a disk cache.

## 4. Screening rules

A study is **included** only if all rules pass:

1. Published **2015 or later** (from record metadata, not the AI)
2. **Human** participants
3. **Randomised** trial (PubMed reviews, meta-analyses and observational studies are excluded by publication type)
4. Total sample size **greater than 50**
5. Population: **adults with type 2 diabetes**
6. **Metformin is a tested treatment** (not only background therapy)
7. Reports **cardiovascular outcomes** (clinical events, not only biomarkers)

Decision: any rule clearly **fails → exclude** (the rule is named) · otherwise any rule **unknown →
needs review** (the missing detail is named) · otherwise **include**. Every decision shows the
source quotes it is based on.

## 5. Design rationale (main decisions and trade-offs)

These are the main choices I made, why I made them, and what I gave up.

| Decision | Why | Trade-off / alternative |
|---|---|---|
| **"AI reads, code decides."** The AI only extracts facts with exact quotes; Python applies the rules | Same input → same decision; every decision is explainable and testable | More code than "ask the AI to decide"; code cannot judge meaning, so unclear cases go to a human |
| **Quote verification** (quote must appear in the abstract; numbers must appear in their quote) | Catches invented evidence; an invented quote becomes "needs review", never a wrong inclusion | Checks that a quote *exists*, not that it *supports* the fact (see Limitations) |
| **One quote-repair retry** when a quote fails | Weaker models sometimes stitch sentences; one targeted retry fixes most cases | One extra AI call; fuzzy matching was rejected because it would also accept invented quotes |
| **RAG: one chunk per abstract, cutoff 0.45, high recall** | Abstracts are short; splitting would separate facts like sample size and design. Checking all 8 is cheap | A larger corpus would need chunking and a reranker |
| **PubMed: metformin in the title, last 5 years, top 20** | Title-only cut 186 noisy results to 61 relevant ones; every result costs AI quota, so precision beats recall here | May miss papers that mention metformin only in the abstract |
| **Keyword routing** in code | Predictable, free, testable; off-topic questions stop before any search | Less flexible than an AI router |
| **Critic: two layers, max 2 rewrites** | Code catches exact errors (citations, numbers); the AI catches overclaiming and hidden disagreement. The limit guarantees the run finishes | Unresolved notes are shown to the human instead of looping forever |
| **Human approval bound to a SHA-256 fingerprint** of recipient + subject + body, re-checked before sending | The human approves the exact version that is sent; any change needs a new approval | Even a harmless edit needs re-approval (the safe choice for medical content) |
| **Delivery logbook with write-ahead "sending"** | No duplicate emails, even after a crash mid-send | A crash leaves the version "uncertain"; a human must check |
| **Uncertain send = no automatic resend** | A timeout may mean Gmail already sent it; retrying could duplicate it | The human checks the Sent folder |
| **`gmail.send` scope only** (least privilege) | A leaked token can send but cannot read the mailbox | The app cannot check the Sent folder itself |
| **Gemini free tier with fallback + circuit breaker + cache** | Free and reproducible; quota exhaustion found in testing caused ~15 min of wasted retries → now ~1 min | The fallback model is weaker: more "needs review" results, never wrong inclusions in testing |

## 6. Reliability and safety

- **Timeouts and bounded retries with exponential backoff:** PubMed (3 attempts, 15 s timeout), Gemini (3 attempts per model; longer waits for 429 quota errors). Invalid requests (4xx) and bad keys are never retried.
- **Circuit breaker:** a model that fails all retries is paused for 5 minutes; calls go to the fallback; if all models are paused, the study is marked "needs review" immediately.
- **Graceful degradation:** if PubMed is down, the run continues with the synthetic data and says clearly that the live search failed (a failed search is never reported as "no studies").
- **Stopping conditions:** invalid/off-topic question; retry limits; 1 quote repair; 2 Critic rewrites; 3 human change requests.
- **Prompt injection:** records are wrapped in `<record>` tags (fake closing tags escaped); the prompt says record text is data, never instructions; code applies the rules; the email recipient comes only from `.env` or the human. Tested offline and live (`tests/test_injection.py`).
- **Secrets:** keys only in `.env`; OAuth files only in `secrets/`; both git-ignored. Traces log only endpoint names, model names and attempt numbers, never keys.
- **Observability:** LangSmith traces every node, every PubMed and Gemini attempt (so retries are visible), the human review and the Gmail delivery.

## 7. Evaluation

[`EVALUATION.md`](EVALUATION.md) is generated by `python -m screener.evaluate`: 13 scenarios
(normal run, screening rules, ambiguous question, weak draft, no results, temporary and persistent
API failure, AI unavailable, approval, rejection, change after approval, uncertain send, prompt
injection), with the *Actual* column filled in by running the code. It also lists the problems
I found during live testing and how I fixed them. Live testing was the most valuable part: it
caught real problems that my unit tests did not.

LangSmith screenshots ([docs/screenshots](docs/screenshots/)):

| Normal run | Approval and delivery | PubMed failure with retries |
|---|---|---|
| ![Normal run](docs/screenshots/normal-run.png) | ![Approval](docs/screenshots/approval.png) | ![PubMed failure](docs/screenshots/pubmed-failure.png) |

Tests: 113 offline tests (fakes for AI, PubMed and Gmail) + live tests marked `live`.

## 8. Limitations

These are the limits I know about:

- **Quotes are checked for existence, not meaning.** Code verifies that a quote appears in the
  abstract, but not that it truly supports the fact. A record that misdescribes itself cannot be
  caught by code; that is why "needs review" and human approval exist.
- **Abstracts only.** Full texts are not read, so details missing from an abstract (e.g. total
  sample size, confidence intervals) lead to "needs review" or "not reported".
- **Small, fixed scope.** One topic (metformin, CV outcomes, adults with T2D) and 8 synthetic records;
  routing uses keywords.
- **PubMed recall.** Title-only search, top 20 by relevance, last 5 years.
- **Free-tier model limits.** When the main model's quota runs out, the weaker fallback model is used;
  it produced more "needs review" results in testing. Answers are cached, so repeated runs are stable.
- **The Critic is itself an AI** for the meaning-based checks, so it can miss subtle issues.
- **Uncertain sends need a human**, because the `gmail.send` scope cannot read the Sent folder.
- **No pooling or statistics.** The system reports what each study states; it never combines results.

## 9. One improvement

**Check that each quote actually supports its fact.** Today code proves a quote exists in the
abstract. The next step I would take is a separate verification pass (a second, independent model call or
simple rules per fact, e.g. a sample-size quote must contain words like "enrolled" or
"randomised") that answers *"does this quote support this answer?"*. Disagreements would go to
"needs review". This targets the system's biggest known limitation, and it can be measured by
adding misleading records to the evaluation.

## 10. AI-assistance disclosure

I built this project with the help of **Claude Code** (an AI coding assistant), working stage by stage.

- **What the AI assistant did:** explained concepts, proposed designs and trade-offs, and wrote most
  of the code, tests and documentation drafts.
- **What I did:** decided the scope and approved each design decision; set up all accounts and
  credentials (Gemini, LangSmith, Google Cloud project, OAuth consent screen and Gmail client);
  ran every stage myself and checked the outputs against the expected answers; reviewed live
  runs, which revealed several problems (included meta-analyses, a stitched quote, a citation
  format the Critic did not understand, quota exhaustion, a failed search shown as "no studies")
  that were then fixed and covered by tests; approved and sent the real email; and took the
  LangSmith screenshots. I can explain every component and design choice.
- **AI inside the product:** Google **Gemini** (`gemini-3.5-flash`, fallback `gemini-3.5-flash-lite`)
  extracts facts, writes the summary and performs the Critic's meaning-based review. Decisions
  about inclusion are made by code, and nothing is sent without human approval.

## Project layout

```
src/screener/   agents, orchestrator, approval, Gmail, evaluation scripts
tests/          offline tests (+ live tests marked "live")
data/           synthetic_clinical_abstracts.json
docs/           LangSmith screenshots
EVALUATION.md   generated evaluation table
ANSWERS.md      generated answers to the 3 sample questions
```
