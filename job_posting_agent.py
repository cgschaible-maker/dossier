#!/usr/bin/env python3
"""
Job Posting Agent: Finds Fortune 1,000 companies hiring Director of Real Estate roles.

Usage:
    APOLLO_API_KEY=<key> ANTHROPIC_API_KEY=<key> python job_posting_agent.py

Optional env vars:
    MAX_COMPANIES   Max companies to fetch job postings for (default: 20, costs 1 credit each)
    OUTPUT_DIR      Directory for output files (default: ./output)
"""

import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APOLLO_API_KEY = os.environ.get("APOLLO_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
APOLLO_BASE_URL = "https://api.apollo.io/v1"
MAX_COMPANIES = int(os.environ.get("MAX_COMPANIES", "20"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "./output"))

# Fortune 1,000 proxy filters: US HQ, 10,000+ employees, $2B+ revenue
FORTUNE_1000_EMPLOYEE_RANGES = ["10001,50000", "50001,100000", "100001,"]
FORTUNE_1000_REVENUE_MIN = 2_000_000_000


# ---------------------------------------------------------------------------
# Apollo API helpers
# ---------------------------------------------------------------------------

def _apollo_headers() -> dict:
    return {
        "Content-Type": "application/json",
        "Cache-Control": "no-cache",
    }


def _apollo_post(path: str, body: dict) -> dict:
    """POST to Apollo API with exponential-backoff retry on rate limits."""
    url = f"{APOLLO_BASE_URL}{path}"
    body["api_key"] = APOLLO_API_KEY
    for attempt in range(4):
        resp = requests.post(url, json=body, headers=_apollo_headers(), timeout=30)
        if resp.status_code == 429:
            wait = 2 ** attempt
            print(f"  [rate-limit] waiting {wait}s …", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}


def _apollo_get(path: str, params: dict | None = None) -> dict:
    """GET from Apollo API with exponential-backoff retry on rate limits."""
    url = f"{APOLLO_BASE_URL}{path}"
    params = params or {}
    params["api_key"] = APOLLO_API_KEY
    for attempt in range(4):
        resp = requests.get(url, params=params, headers=_apollo_headers(), timeout=30)
        if resp.status_code == 429:
            wait = 2 ** attempt
            print(f"  [rate-limit] waiting {wait}s …", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def search_companies_hiring_real_estate(page: int = 1, per_page: int = 100) -> dict:
    """
    Search Apollo for large US companies actively posting Director of Real Estate jobs.
    Uses Fortune 1,000 proxies: 10,000+ employees, $2B+ revenue, US HQ.
    """
    body = {
        "q_organization_job_titles": [
            "Director of Real Estate",
            "Director, Real Estate",
            "Director Real Estate",
        ],
        "organization_locations": ["United States"],
        "organization_num_employees_ranges": FORTUNE_1000_EMPLOYEE_RANGES,
        "revenue_range": {"min": FORTUNE_1000_REVENUE_MIN},
        "page": page,
        "per_page": per_page,
    }
    data = _apollo_post("/mixed_companies/search", body)
    orgs = data.get("organizations", [])
    pagination = data.get("pagination", {})

    companies = []
    for org in orgs:
        companies.append({
            "id": org.get("id"),
            "name": org.get("name"),
            "domain": org.get("primary_domain"),
            "industry": org.get("industry"),
            "employees": org.get("estimated_num_employees"),
            "hq_location": ", ".join(filter(None, [
                org.get("city"), org.get("state"), org.get("country")
            ])),
            "linkedin_url": org.get("linkedin_url"),
            "num_job_postings": org.get("publicly_traded_symbol") and None or org.get("num_jobs"),
        })

    return {
        "companies": companies,
        "total_count": pagination.get("total_entries", len(companies)),
        "page": page,
        "per_page": per_page,
        "total_pages": pagination.get("total_pages", 1),
    }


def get_company_job_postings(organization_id: str, company_name: str) -> dict:
    """
    Fetch active job postings for one company. Costs 1 Apollo credit.
    Filters results to Director-level Real Estate roles.
    """
    data = _apollo_get(f"/organizations/{organization_id}/job_postings")
    all_postings = data.get("job_postings", [])

    real_estate_keywords = {
        "real estate", "realty", "property", "facilities", "lease",
        "site selection", "corporate real estate",
    }
    director_keywords = {"director", "head of", "vp", "vice president", "svp"}

    matched = []
    for posting in all_postings:
        title = (posting.get("title") or "").lower()
        if any(kw in title for kw in real_estate_keywords) and any(kw in title for kw in director_keywords):
            matched.append({
                "company": company_name,
                "organization_id": organization_id,
                "job_title": posting.get("title"),
                "job_url": posting.get("job_url"),
                "location": posting.get("location"),
                "posted_at": posting.get("posted_at"),
                "job_function": posting.get("job_function"),
                "employment_type": posting.get("employment_type"),
            })

    return {
        "company": company_name,
        "organization_id": organization_id,
        "total_postings": len(all_postings),
        "matched_postings": matched,
        "matched_count": len(matched),
    }


def save_results(results: list[dict]) -> dict:
    """Write results to timestamped JSON and CSV files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUTPUT_DIR / f"real_estate_director_jobs_{ts}.json"
    csv_path = OUTPUT_DIR / f"real_estate_director_jobs_{ts}.csv"

    json_path.write_text(json.dumps(results, indent=2, default=str))

    if results:
        fieldnames = list(results[0].keys())
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    return {
        "json_file": str(json_path),
        "csv_file": str(csv_path),
        "records_saved": len(results),
    }


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

TOOL_MAP = {
    "search_companies_hiring_real_estate": search_companies_hiring_real_estate,
    "get_company_job_postings": get_company_job_postings,
    "save_results": save_results,
}

TOOLS = [
    {
        "name": "search_companies_hiring_real_estate",
        "description": (
            "Search Apollo.io for large US companies (Fortune 1,000 proxied by 10,000+ "
            "employees and $2B+ revenue) that are actively posting Director of Real Estate "
            "job openings. Returns company names, IDs, industries, and headcounts. "
            "Paginate with `page` and `per_page` to retrieve more results."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "page": {
                    "type": "integer",
                    "description": "Page number for pagination (default 1).",
                },
                "per_page": {
                    "type": "integer",
                    "description": "Results per page, max 100 (default 100).",
                },
            },
        },
    },
    {
        "name": "get_company_job_postings",
        "description": (
            "Retrieve all active job postings for a specific company by Apollo organization "
            "ID, then filter to Director-level Real Estate titles. "
            "IMPORTANT: this costs 1 Apollo credit per call. Only call for confirmed companies."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "organization_id": {
                    "type": "string",
                    "description": "Apollo organization ID (from search_companies result).",
                },
                "company_name": {
                    "type": "string",
                    "description": "Human-readable company name for labelling output.",
                },
            },
            "required": ["organization_id", "company_name"],
        },
    },
    {
        "name": "save_results",
        "description": "Persist all collected job postings to JSON and CSV files in the output directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "description": "Flat list of matched job posting records to save.",
                    "items": {"type": "object"},
                },
            },
            "required": ["results"],
        },
    },
]


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""\
You are a market intelligence agent. Your task is to compile a list of Fortune 1,000 \
companies that are actively hiring for Director of Real Estate (or equivalent) roles.

Strategy:
1. Call `search_companies_hiring_real_estate` to find large US companies with active \
   Director of Real Estate postings. Paginate if needed to collect up to {MAX_COMPANIES} \
   unique companies.
2. For each company (up to {MAX_COMPANIES}), call `get_company_job_postings` to retrieve \
   and filter the specific job postings. Process companies one at a time; do not batch.
3. Accumulate all matched postings across all companies.
4. Call `save_results` once with the complete flat list of matched postings.
5. Summarize your findings: total companies checked, total matched postings, notable \
   companies and roles.

Be methodical. After each search page, decide whether you have enough companies \
or need to paginate further before moving to job-posting retrieval.
"""


def run_agent() -> None:
    if not APOLLO_API_KEY:
        sys.exit("ERROR: APOLLO_API_KEY environment variable is not set.")
    if not ANTHROPIC_API_KEY:
        sys.exit("ERROR: ANTHROPIC_API_KEY environment variable is not set.")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    messages: list[dict] = [
        {
            "role": "user",
            "content": (
                f"Find Fortune 1,000 companies hiring Director of Real Estate roles. "
                f"Retrieve job postings for up to {MAX_COMPANIES} companies, then save "
                f"the results and give me a summary."
            ),
        }
    ]

    print("Starting Director of Real Estate job posting agent …", flush=True)
    print(f"  MAX_COMPANIES = {MAX_COMPANIES}", flush=True)
    print(f"  OUTPUT_DIR    = {OUTPUT_DIR}", flush=True)
    print()

    credits_used = 0

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Collect assistant message
        messages.append({"role": "assistant", "content": response.content})

        # Print any text blocks
        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"[agent] {block.text.strip()}", flush=True)

        if response.stop_reason == "end_turn":
            break

        if response.stop_reason != "tool_use":
            print(f"[warn] unexpected stop_reason: {response.stop_reason}", flush=True)
            break

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            tool_name = block.name
            tool_input = block.input
            print(f"[tool] {tool_name}({json.dumps(tool_input)})", flush=True)

            try:
                fn = TOOL_MAP[tool_name]
                result = fn(**tool_input)
                if tool_name == "get_company_job_postings":
                    credits_used += 1
                    print(
                        f"  → {result['matched_count']} match(es) out of "
                        f"{result['total_postings']} postings  [credits used: {credits_used}]",
                        flush=True,
                    )
                elif tool_name == "search_companies_hiring_real_estate":
                    print(
                        f"  → {len(result['companies'])} companies returned "
                        f"(total available: {result['total_count']})",
                        flush=True,
                    )
                elif tool_name == "save_results":
                    print(f"  → saved {result['records_saved']} records", flush=True)
                    print(f"     JSON: {result['json_file']}", flush=True)
                    print(f"     CSV:  {result['csv_file']}", flush=True)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, default=str),
                })
            except Exception as exc:
                print(f"  [error] {exc}", flush=True)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "is_error": True,
                    "content": str(exc),
                })

        messages.append({"role": "user", "content": tool_results})

    print(f"\nDone. Apollo credits consumed: {credits_used}", flush=True)


if __name__ == "__main__":
    run_agent()
