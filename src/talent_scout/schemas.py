"""Pydantic models: LLM structured outputs, internal records and the final brief."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Adzuna country endpoints and their posting currency.
ADZUNA_COUNTRIES: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

Seniority = Literal["intern", "entry", "mid", "senior", "lead", "principal", "executive", "any"]
WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill", "Not enough data"]
PayPeriod = Literal["hour", "day", "week", "month", "year"]


# --------------------------------------------------------------------------- #
# Intake and clarification
# --------------------------------------------------------------------------- #
class HiringRequest(BaseModel):
    """The request as understood so far. Every field is optional until clarified."""

    raw_text: str = Field("", description="Leave empty; filled in by the system.")
    role: str | None = Field(None, description="Specific role title, e.g. 'Data Analyst'.")
    role_family: str | None = Field(None, description="Discipline, e.g. 'software engineering', 'civil engineering'.")
    location: str | None = Field(None, description="City, region or country as the user means it.")
    country_code: str | None = Field(None, description="Lowercase ISO-3166 alpha-2 code of the market.")
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: str | None = Field(None, description="ISO-4217 code the user wants pay reported in.")

    @field_validator("country_code")
    @classmethod
    def _lower_country(cls, value: str | None) -> str | None:
        return value.strip().lower() if value else value

    @field_validator("currency")
    @classmethod
    def _upper_currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else value


class ClarityAssessment(BaseModel):
    """LLM verdict on whether the request is specific enough to search."""

    is_clear: bool = Field(description="True only if role discipline and search location are both unambiguous.")
    understood: HiringRequest = Field(description="Best current reading of the request, merged with any answers.")
    ambiguities: list[str] = Field(default_factory=list, description="What is still ambiguous, one item per issue.")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 targeted questions that resolve the ambiguities. Empty when is_clear is true.",
    )
    fallback_assumptions: list[str] = Field(
        default_factory=list,
        description="If the user cannot clarify, the assumptions you would make, phrased as statements.",
    )


class QAPair(BaseModel):
    round: int
    question: str
    answer: str


# --------------------------------------------------------------------------- #
# Search plan
# --------------------------------------------------------------------------- #
class SearchPlan(BaseModel):
    """What to search for. Produced by the planner, optionally edited by the user."""

    model_config = ConfigDict(extra="forbid")

    title_variants: list[str] = Field(min_length=1, max_length=6, description="Job titles employers actually use.")
    where: str = Field(description="Location string for the jobs API, e.g. 'Bangalore' or 'Texas'.")
    broader_where: str | None = Field(
        None, description="Wider area to fall back to if too few postings, e.g. 'Karnataka'. Null if already broad."
    )
    country_code: str = Field(description="Adzuna country code, lowercase.")
    max_days_old: int = Field(30, ge=1, le=120)
    target_postings: int = Field(100, ge=10, le=500)
    exclude_keywords: list[str] = Field(default_factory=list, max_length=8)
    rationale: str = Field("", description="One sentence on why these titles and this area.")

    @field_validator("country_code")
    @classmethod
    def _supported_country(cls, value: str) -> str:
        code = value.strip().lower()
        if code not in ADZUNA_COUNTRIES:
            raise ValueError(f"country_code {value!r} is not served by the jobs API")
        return code

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, value: list[str]) -> list[str]:
        seen: list[str] = []
        for title in value:
            cleaned = " ".join(title.split())
            if cleaned and cleaned.lower() not in {s.lower() for s in seen}:
                seen.append(cleaned)
        if not seen:
            raise ValueError("title_variants must contain at least one non-empty title")
        return seen


class FetchRecord(BaseModel):
    attempt: int
    query: str
    where: str
    max_days_old: int
    pages: int
    returned: int
    new_unique: int
    total_available: int | None = None
    error: str | None = None
    fatal: bool = False
    via: Literal["model_tool_call", "deterministic_fallback"] = "model_tool_call"


# --------------------------------------------------------------------------- #
# Postings
# --------------------------------------------------------------------------- #
class Posting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: datetime | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    country_code: str
    found_by_query: str = ""


class StatedPay(BaseModel):
    min: float | None = Field(None, ge=0)
    max: float | None = Field(None, ge=0)
    period: PayPeriod | None = None
    currency: str | None = None


class PostingExtraction(BaseModel):
    posting_id: str
    relevant: bool = Field(description="False if the posting is not actually this role (wrong discipline, unrelated).")
    normalized_title: str = Field(description="Title without company noise, e.g. 'Senior Data Analyst'.")
    seniority: Seniority = "any"
    skills: list[str] = Field(
        default_factory=list,
        max_length=25,
        description="Concrete skills/tools/certifications explicitly required or preferred. Canonical names.",
    )
    stated_pay: StatedPay | None = Field(None, description="Pay written in the posting text, only if explicit.")


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


class BatchResult(BaseModel):
    batch_id: int
    posting_ids: list[str]
    extractions: list[PostingExtraction] = Field(default_factory=list)
    error: str | None = None
    dropped_pay: int = 0  # stated pay not found in the posting's own text, or implausible
    dropped_skills: int = 0  # skills not named in the posting's own text


class QuarantinedPosting(BaseModel):
    """A posting whose text addresses an AI model; excluded from every figure."""

    id: str
    title: str
    reason: str


# --------------------------------------------------------------------------- #
# Facts, narrative and brief
# --------------------------------------------------------------------------- #
class Fact(BaseModel):
    """A deterministic, computed finding the narrative is allowed to cite."""

    id: str
    category: Literal["demand", "compensation", "skills", "employers", "data_quality"]
    text: str
    numbers: list[float] = Field(default_factory=list)
    posting_count: int
    confidence: Confidence
    confidence_reason: str
    evidence_posting_ids: list[str] = Field(default_factory=list)


class NarrativeInsight(BaseModel):
    fact_ids: list[str] = Field(min_length=1, description="IDs of the facts this insight rests on.")
    statement: str = Field(description="One sentence. Use only numbers that appear in the cited facts.")


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on this role's market in this location.")
    insights: list[NarrativeInsight] = Field(min_length=1, max_length=8)
    title_rationale: str = Field(description="One sentence on why the suggested job title fits the market.")


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: float
    median: float
    high: float
    basis: str


class Recommendations(BaseModel):
    job_title: str
    title_rationale: str
    salary_band: SalaryBand | None
    salary_note: str
    lead_skills: list[SkillCount]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str
    signals: dict[str, float | int | None]


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    posting_count: int
    category: str
    fact_ids: list[str]
    evidence_posting_ids: list[str]


class EvidencePosting(BaseModel):
    id: str
    title: str
    company: str | None
    location: str | None
    created: datetime | None
    url: str | None


class RunNotes(BaseModel):
    questions_and_answers: list[QAPair]
    search_plan: SearchPlan | None
    plan_review: str
    searches: list[FetchRecord]
    fetch_attempts: int
    postings_fetched: int
    postings_after_dedupe: int
    postings_passing_title_filter: int
    postings_analyzed: int
    postings_relevant: int
    assumptions: list[str]
    warnings: list[str]
    model: str
    postings_quarantined: list[QuarantinedPosting] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    country_code: str
    currency: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_stats: dict
    run_notes: RunNotes
    evidence: list[EvidencePosting]
