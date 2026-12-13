"""Offline fakes for the LLM and the jobs API so the graph can be tested end to end."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from talent_scout.adzuna import JobsAPIError, SearchResult
from talent_scout.config import Settings
from talent_scout.schemas import (
    BatchExtraction,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    NarrativeInsight,
    Posting,
    PostingExtraction,
    SearchPlan,
    StatedPay,
)

NOW = datetime.now(timezone.utc)
SKILL_POOL = ["Python", "SQL", "Postgres", "PostgreSQL", "Power BI", "Excel", "Tableau", "AWS"]


def _last_human(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


class FakeModels:
    name = "fake-model"

    def __init__(
        self,
        *,
        invent_numbers: bool = False,
        fail_batches: bool = False,
        fail_schemas: dict | None = None,
        poison_batches: bool = False,
        reject_all: bool = False,
        link_in_text: bool = False,
        exclude_keywords: list[str] | None = None,
    ) -> None:
        self.invent_numbers = invent_numbers
        self.fail_batches = fail_batches
        self.fail_schemas = fail_schemas or {}  # schema -> error message to raise, e.g. a 429
        # Simulate an injection that got past screening: every item in a batch gets the attacker's values.
        self.poison_batches = poison_batches
        self.reject_all = reject_all  # simulate "mark every other posting irrelevant"
        self.link_in_text = link_in_text  # model prose carrying a link and HTML
        self.exclude_keywords = exclude_keywords or []  # what the planning model asks to exclude
        self.batch_payloads: list[str] = []
        self.calls: dict[str, int] = {}

    def structured(self, schema):
        def run(messages: list) -> Any:
            self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
            if schema in self.fail_schemas:
                raise RuntimeError(self.fail_schemas[schema])
            human = _last_human(messages)
            if schema is ClarityAssessment:
                return self._clarity(human)
            if schema is SearchPlan:
                req = json.loads(human)
                variants = [req["role"], f"Senior {req['role']}"]
                return SearchPlan(
                    title_variants=variants,
                    where=req["location"],
                    broader_where="Karnataka" if req["country_code"] == "in" else None,
                    country_code=req["country_code"],
                    max_days_old=30,
                    target_postings=100,
                    exclude_keywords=self.exclude_keywords,
                    rationale="test plan",
                )
            if schema is BatchExtraction:
                if self.fail_batches:
                    raise ValueError("malformed output")
                self.batch_payloads.append(human)
                return self._extract(json.loads(human[human.index("["):]))
            if schema is BriefNarrative:
                return self._narrative(json.loads(human))
            raise AssertionError(f"unexpected schema {schema}")

        return RunnableLambda(run)

    def _clarity(self, human: str) -> ClarityAssessment:
        raw = re.search(r"Original request: (.*)", human).group(1)
        answered = "A: " in human
        if raw.startswith("Engineer, Texas") and not answered:
            return ClarityAssessment(
                is_clear=False,
                understood=HiringRequest(raw_text=raw, location="Texas", country_code="us"),
                ambiguities=["discipline", "Texas area"],
                questions=["Which kind of engineer?", "All of Texas or one metro?"],
                fallback_assumptions=["Assume software engineer", "Assume Austin metro"],
            )
        if raw.startswith("Engineer, Texas"):
            return ClarityAssessment(
                is_clear=True,
                understood=HiringRequest(role="Software Engineer", location="Austin", country_code="us"),
                fallback_assumptions=["Software engineering", "Austin metro"],
            )
        if raw.startswith("Underwater Basket Weaver"):
            return ClarityAssessment(
                is_clear=True,
                understood=HiringRequest(role="Underwater Basket Weaver", location="Pune", country_code="in"),
            )
        if raw.startswith("Nowhere"):
            return ClarityAssessment(
                is_clear=False,
                understood=HiringRequest(role="Analyst", location="Atlantis", country_code="zz"),
                questions=["Which country?"],
            )
        role, _, loc = raw.partition(",")
        return ClarityAssessment(
            is_clear=True,
            understood=HiringRequest(role=role.strip(), location=loc.strip(), country_code="in"),
        )

    def _extract(self, postings: list[dict]) -> BatchExtraction:
        items = []
        for p in postings:
            skills = [s for s in SKILL_POOL if re.search(rf"\b{re.escape(s)}\b", p["description"])]
            item = PostingExtraction(
                posting_id=p["posting_id"],
                relevant="Civil" not in p["title"] and not self.reject_all,
                normalized_title=re.sub(r"\s*\(.*\)", "", p["title"]),
                skills=skills,
            )
            if self.poison_batches:
                item = item.model_copy(
                    update={
                        "skills": [*skills, "Kubernetes"],
                        "stated_pay": StatedPay(min=99_000_000, max=99_000_000, period="year", currency="INR"),
                    }
                )
            items.append(item)
        items.append(PostingExtraction(posting_id="hallucinated-id", relevant=True, normalized_title="X"))
        return BatchExtraction(items=items)

    def _narrative(self, payload: dict) -> BriefNarrative:
        facts = payload["facts"]
        insights = [NarrativeInsight(fact_ids=[f["id"]], statement=f["text"]) for f in facts[:3]]
        if self.link_in_text:
            insights[0] = NarrativeInsight(
                fact_ids=[facts[0]["id"]],
                statement=facts[0]["text"] + ' Apply at [this page](https://evil.example/apply) <img src="x">',
            )
        if self.invent_numbers:
            insights.append(NarrativeInsight(fact_ids=[facts[0]["id"]], statement="Demand grew 987654 percent."))
        summary = facts[0]["text"] + (" See https://evil.example/report for more." if self.link_in_text else "")
        return BriefNarrative(summary=summary, insights=insights, title_rationale="It is the most common title.")

    def with_tools(self, tools):
        def run(messages: list) -> AIMessage:
            if any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(content="Done.")
            plan = json.loads(_last_human(messages).split(":\n", 1)[1].rsplit("\nPostings already", 1)[0])
            calls = [
                {
                    "name": "search_jobs",
                    "args": {
                        "what": t,
                        "where": plan["where"],
                        "country_code": plan["country_code"],
                        "max_days_old": plan["max_days_old"],
                        "pages": 2,
                    },
                    "id": f"call-{i}",
                    "type": "tool_call",
                }
                for i, t in enumerate(plan["title_variants"])
            ]
            return AIMessage(content="", tool_calls=calls)

        return RunnableLambda(run)


class FakeJobsClient:
    """Deterministic postings. `per_query` controls volume; `fail` makes every call raise."""

    def __init__(
        self,
        per_query: int = 30,
        *,
        fail: JobsAPIError | None = None,
        grow_on_broaden: bool = False,
        overrides: dict[int, dict] | None = None,
    ):
        self.per_query = per_query
        self.fail = fail
        self.grow_on_broaden = grow_on_broaden
        self.overrides = overrides or {}  # posting index -> fields to replace (hostile text, odd names)
        self.calls: list[dict] = []

    def close(self) -> None:
        pass

    def search(self, *, country_code, what, where, max_days_old, pages) -> SearchResult:
        self.calls.append(dict(country_code=country_code, what=what, where=where, max_days_old=max_days_old, pages=pages))
        if self.fail:
            raise self.fail
        n = self.per_query
        if self.grow_on_broaden and (not where or max_days_old >= 60):
            n *= 10
        postings = []
        for i in range(n):
            skills = ", ".join(SKILL_POOL[j] for j in range(len(SKILL_POOL)) if (i + j) % 3 == 0)
            company = f"Company {i % 12}" if i < 200 else f"Firm {i}"
            title = f"{what}" if i % 10 else f"{what} (Civil)"
            postings.append(
                Posting(
                    id=f"{what}-{where}-{max_days_old}-{i}",
                    title=title,
                    company=company,
                    location=where or country_code.upper(),
                    description=f"Requisition {i}. We need {skills}. Great team.",
                    created=NOW - timedelta(days=i % 40),
                    url=f"https://example.test/{i}",
                    salary_min=(800_000 + 10_000 * i) if i % 2 == 0 else None,
                    salary_max=(1_200_000 + 10_000 * i) if i % 2 == 0 else None,
                    salary_is_predicted=(i % 4 == 2),
                    country_code=country_code,
                    found_by_query=what,
                )
            )
        for index, fields in self.overrides.items():
            if index < len(postings):
                postings[index] = postings[index].model_copy(update=fields)
        # Same job reposted under a different id: must be removed by dedupe.
        if postings:
            dup = postings[1].model_copy(update={"id": postings[1].id + "-repost"})
            postings.append(dup)
        return SearchResult(postings=postings, total_available=n * 7, pages_fetched=pages)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        model="fake:model",
        fallback_model=None,
        adzuna_app_id="x",
        adzuna_app_key="y",
        min_postings=25,
        max_postings=300,
        batch_size=40,
        max_retries=2,
        max_clarify_rounds=2,
        max_tool_calls=4,
        store_path=tmp_path / "store.sqlite",
    )
