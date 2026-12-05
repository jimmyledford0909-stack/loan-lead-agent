# Business Loan Lead Agent

An evidence-first business-loan lead discovery MVP. It searches public web sources with Tavily, uses the NVIDIA API to extract/classify evidence, deduplicates leads, and exports CSV/JSON reports.

## What it does
- Searches rotating groups covering all 50 US states.
- Prioritizes businesses explicitly seeking business financing, not businesses merely showing growth or cash pressure.
- Classifies leads as HOT, WARM, COLD/POTENTIAL, or DISQUALIFIED.
- Records source URLs, evidence, dates, stated amounts/purposes, public business contact details when found, scores, and suggested next steps.
- Produces CSV/JSON reports as GitHub Actions artifacts.

## Important safeguards
- Discovery and drafting only: it does not email, text, call, or otherwise contact prospects.
- HOT requires direct, current evidence of an active business-loan request.
- WARM requires strong but incomplete evidence. Indirect signals alone are COLD/POTENTIAL.
- Personal loans, irrelevant results, duplicates, unverifiable businesses, and stale requests without continuing-interest evidence are DISQUALIFIED.
- AI output is untrusted; deterministic rules enforce category and score.
- Respect source terms, access restrictions, privacy rules, and applicable marketing laws. Verify evidence and contact details before any outreach.

## GitHub setup
1. Open **Settings → Secrets and variables → Actions**.
2. Add/confirm repository secrets named `TAVILY_API_KEY` and `NVIDIA_API_KEY`. Never put keys in source code.
3. Open **Actions → Daily Business Loan Lead Search → Run workflow** for a manual test.
4. The workflow runs daily. Download CSV/JSON reports from the workflow run's artifacts.

## Local setup
Python 3.11+:
```bash
pip install -r requirements.txt
cp .env.example .env
# Put your keys in .env; never commit .env
python lead_agent.py
```

## Configuration
- `MAX_RESULTS_PER_QUERY`: results per search (default 8)
- `MAX_QUERIES`: maximum queries per run (default 10)
- `DAYS_BACK`: preferred recency window (default 45)
- `MIN_SCORE`: minimum score included in the report (default 25)

The daily workflow rotates through ten groups covering all 50 states. Reports are research queues, not verified loan applications or endorsements. Review original source evidence before acting.
