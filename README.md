# JobPilot 🛩️

**An open-source AI job-search agent.** It scans 30+ job sources, scores each role against your resume using ML embeddings, and autonomously drafts tailored outreach — so applying stops being a numbers game and starts being a targeting game.

🔗 **Live:** [jobpilot-coral-nu.vercel.app](https://jobpilot-coral-nu.vercel.app)

> This is the **public showcase** of JobPilot — it explains how the system works and shows selected pieces of the design. The full source lives in a private repository. Want to see it or run it? **[Request access →](mailto:tijiljha8@gmail.com?subject=JobPilot%20access%20request)** and I'll grant you read access.

---

## What it does

1. **Scans** — pulls fresh roles from 30+ sources (LinkedIn via Apify, company boards, ATS feeds).
2. **Scores** — embeds each JD and your resume with `sentence-transformers` and ranks roles by semantic fit, not keyword matching.
3. **Tailors** — for a matched role, it reorders and emphasises the *real* skills that map to the JD and renders a one-page PDF resume.
4. **Drafts outreach** — writes a personalised cold email per contact and saves it as a **Gmail draft** (never auto-sends — you review and hit send).
5. **Tracks** — records who was contacted so the same role never resurfaces, and reports match metrics.

## Architecture (high level)

```
 Job sources ──► Scraper ──► Normalizer ──► Embedding scorer ──► Match ranker
 (Apify, ATS)                                (sentence-transformers)     │
                                                                         ▼
                          Gmail drafts ◄── Email drafter ◄── Resume tailor (PDF)
                          (review + send)      │                   │
                                               └──── History / metrics store
```

- **Language:** Python
- **Backend / APIs:** FastAPI, REST integrations
- **ML:** sentence-transformers embeddings, cosine-similarity scoring
- **Data:** PostgreSQL, Pandas ETL
- **Integrations:** Apify (scraping), Gmail API (drafts), reportlab (PDF)
- **Infra:** AWS Lambda, Docker, GitHub Actions

## Design principles

- **Human-in-the-loop by default.** JobPilot *drafts*, it never sends. Every outbound action waits for you.
- **Honest tailoring.** It only reorders and emphasises skills you actually have — it never fabricates experience.
- **Semantic matching over keywords.** Embeddings catch "built REST APIs" ↔ "API integration" that keyword filters miss.

## Selected snippet — semantic scoring (illustrative)

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

def score_role(jd_text: str, resume_text: str) -> float:
    """Return a 0–1 semantic-fit score between a JD and a resume."""
    jd_vec, res_vec = model.encode([jd_text, resume_text], convert_to_tensor=True)
    return float(util.cos_sim(jd_vec, res_vec))
```

## Screenshots

**Scored review batch** — 234 roles scraped, filtered, and scored (heuristic + ML semantic), sorted by fit, each with a suggested action and a plain-English reason it matched:

![Scored review batch](assets/01_scored_jobs.png)

**LinkedIn scan (scored & enriched)** — 251 LinkedIn roles narrowed to product companies, enriched with company size and seniority, and scored end-to-end:

![LinkedIn scored](assets/02_linkedin_scored.png)

---

## Want the full source?

The complete implementation is private. **[Request access →](mailto:tijiljha8@gmail.com?subject=JobPilot%20access%20request)** — happy to grant read access or walk you through the code and architecture.

**Built by [Tijil Jha](https://linkedin.com/in/tijiljha).**
