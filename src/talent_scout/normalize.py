"""Deterministic normalization: titles, dedupe, skills and pay."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .schemas import Posting, StatedPay

# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
_NON_ALNUM = re.compile(r"[^a-z0-9+#.]+")
_SENIORITY_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "chief", "associate",
    "intern", "trainee", "entry", "level", "mid", "i", "ii", "iii", "iv", "graduate", "experienced",
}
_STOPWORDS = {"and", "or", "of", "the", "for", "a", "an", "in", "at", "to", "with", "-", "/"}
_COMPANY_SUFFIXES = re.compile(
    r"\b(inc|llc|ltd|limited|pvt|private|corp|corporation|co|company|plc|gmbh|llp|group|technologies|technology)\b\.?"
)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(_NON_ALNUM.sub(" ", text.lower()).split())


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def title_tokens(title: str) -> set[str]:
    return {_stem(t) for t in fold(title).split() if t not in _STOPWORDS}


def core_title_tokens(title: str) -> set[str]:
    return {t for t in title_tokens(title) if t not in _SENIORITY_WORDS}


def title_matches(posting_title: str, variants: list[str]) -> bool:
    """True if every core token of at least one variant appears in the posting title."""
    tokens = title_tokens(posting_title)
    for variant in variants:
        core = core_title_tokens(variant)
        if core and core <= tokens:
            return True
    return False


def exclusion_phrases(keywords: list[str], targets: list[str]) -> list[frozenset[str]]:
    """Exclusion keywords as token sets, without any that would exclude the role being searched for.

    "Data Engineer" stays an exclusion when searching for "Data Analyst"; "Engineer" is dropped when
    searching for "Software Engineer", because every target posting would match it.
    """
    target_sets = [title_tokens(t) for t in targets if t]
    phrases: list[frozenset[str]] = []
    for keyword in keywords:
        tokens = frozenset(title_tokens(keyword))
        if not tokens or any(tokens <= target for target in target_sets) or tokens in phrases:
            continue
        phrases.append(tokens)
    return phrases


def title_excluded(posting_title: str, phrases: list[frozenset[str]]) -> bool:
    """True if the title contains every word of any exclusion phrase."""
    tokens = title_tokens(posting_title)
    return any(phrase <= tokens for phrase in phrases)


def company_key(company: str | None) -> str:
    if not company:
        return ""
    return " ".join(_COMPANY_SUFFIXES.sub(" ", fold(company)).split())


def dedupe(postings: list[Posting]) -> tuple[list[Posting], int]:
    """Drop reposts of the same job: same title, company, location and description opening. Keeps the newest.

    The description fingerprint keeps genuinely separate openings that share a title at one employer.
    """
    ordered = sorted(postings, key=lambda p: (p.created is None, -(p.created.timestamp() if p.created else 0)))
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str, str]] = set()
    kept: list[Posting] = []
    for posting in ordered:
        if posting.id in seen_ids:
            continue
        seen_ids.add(posting.id)
        key = (
            " ".join(sorted(title_tokens(posting.title))),
            company_key(posting.company),
            fold(posting.location or ""),
            fold(posting.description)[:160],
        )
        if key[1] and key in seen_keys:
            continue
        seen_keys.add(key)
        kept.append(posting)
    return kept, len(postings) - len(kept)


# --------------------------------------------------------------------------- #
# Skills
# --------------------------------------------------------------------------- #
_SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "microsoft sql server": "SQL Server", "t sql": "T-SQL", "tsql": "T-SQL", "sql": "SQL", "nosql": "NoSQL",
    "mongo": "MongoDB", "mongodb": "MongoDB",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js", "node js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React", "react js": "React",
    "angular": "Angular", "angularjs": "Angular", "vue": "Vue.js", "vuejs": "Vue.js", "vue.js": "Vue.js",
    "python": "Python", "python3": "Python", "py": "Python",
    "c#": "C#", "csharp": "C#", "c sharp": "C#", ".net": ".NET", "dotnet": ".NET", "net core": ".NET",
    "asp.net": "ASP.NET", "asp net": "ASP.NET", "c++": "C++", "cpp": "C++", "golang": "Go", "go": "Go",
    "java": "Java", "kotlin": "Kotlin", "scala": "Scala", "rust": "Rust", "ruby": "Ruby", "php": "PHP",
    "r": "R", "r programming": "R", "matlab": "MATLAB",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker", "terraform": "Terraform",
    "aws": "AWS", "amazon web services": "AWS", "azure": "Azure", "microsoft azure": "Azure",
    "gcp": "Google Cloud", "google cloud": "Google Cloud", "google cloud platform": "Google Cloud",
    "ci cd": "CI/CD", "ci/cd": "CI/CD", "cicd": "CI/CD", "git": "Git", "github": "GitHub",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "ms power bi": "Power BI", "tableau": "Tableau",
    "looker": "Looker", "qlik": "Qlik", "qlikview": "Qlik", "qlik sense": "Qlik",
    "ml": "Machine Learning", "machine learning": "Machine Learning", "dl": "Deep Learning",
    "deep learning": "Deep Learning", "ai": "AI", "artificial intelligence": "AI", "nlp": "NLP",
    "natural language processing": "NLP", "llm": "LLMs", "llms": "LLMs", "genai": "Generative AI",
    "generative ai": "Generative AI", "pytorch": "PyTorch", "tensorflow": "TensorFlow",
    "scikit learn": "scikit-learn", "sklearn": "scikit-learn", "scikit-learn": "scikit-learn",
    "pandas": "pandas", "numpy": "NumPy", "spark": "Apache Spark", "apache spark": "Apache Spark",
    "pyspark": "PySpark", "hadoop": "Hadoop", "kafka": "Apache Kafka", "apache kafka": "Apache Kafka",
    "airflow": "Apache Airflow", "apache airflow": "Apache Airflow", "dbt": "dbt", "snowflake": "Snowflake",
    "databricks": "Databricks", "bigquery": "BigQuery", "redshift": "Redshift",
    "etl": "ETL", "data warehousing": "Data Warehousing", "statistics": "Statistics",
    "autocad": "AutoCAD", "auto cad": "AutoCAD", "solidworks": "SolidWorks", "solid works": "SolidWorks",
    "revit": "Revit", "civil 3d": "Civil 3D", "ansys": "ANSYS", "catia": "CATIA", "plc": "PLC",
    "gd&t": "GD&T", "gd t": "GD&T", "pe": "PE License", "pe license": "PE License",
    "professional engineer": "PE License", "eit": "EIT/FE", "fe": "EIT/FE", "eit fe": "EIT/FE",
    "salesforce": "Salesforce", "sap": "SAP", "jira": "Jira", "agile": "Agile", "scrum": "Scrum",
    "rest": "REST APIs", "rest api": "REST APIs", "rest apis": "REST APIs", "restful": "REST APIs",
    "restful apis": "REST APIs", "graphql": "GraphQL", "microservices": "Microservices",
    "linux": "Linux", "unix": "Unix", "bash": "Bash", "shell scripting": "Shell Scripting",
    "communication": "Communication", "communication skills": "Communication",
    "stakeholder management": "Stakeholder Management", "problem solving": "Problem Solving",
}
_GENERIC_SKILLS = {"teamwork", "team player", "hard working", "self motivated", "detail oriented", "english"}


def canonical_skill(raw: str) -> str | None:
    """Map a raw skill string to one canonical spelling; None for empty or generic filler."""
    key = fold(raw).strip(" .")
    if not key or key in _GENERIC_SKILLS or len(key) > 60:
        return None
    if key in _SKILL_ALIASES:
        return _SKILL_ALIASES[key]
    compact = key.replace(" ", "")
    if compact in _SKILL_ALIASES:
        return _SKILL_ALIASES[compact]
    cleaned = " ".join(raw.split()).strip(" .,;:")
    if not cleaned:
        return None
    # Keep the model's casing for acronyms/brands; title-case plain lowercase words.
    return cleaned if any(ch.isupper() for ch in cleaned) else cleaned.title()


def skills_for_posting(raw_skills: list[str]) -> set[str]:
    """Canonical, de-duplicated skills for one posting (counted once per posting)."""
    result: set[str] = set()
    for raw in raw_skills:
        skill = canonical_skill(raw)
        if skill:
            result.add(skill)
    return result


# --------------------------------------------------------------------------- #
# Pay
# --------------------------------------------------------------------------- #
# value <= hourly_max -> hourly; value <= monthly_max -> monthly; else annual.
_PERIOD_THRESHOLDS: dict[str, tuple[float, float]] = {
    "USD": (200, 15_000), "CAD": (200, 15_000), "AUD": (250, 20_000), "NZD": (200, 15_000),
    "SGD": (200, 15_000), "CHF": (250, 20_000), "GBP": (150, 12_000), "EUR": (150, 12_000),
    "INR": (2_000, 150_000), "BRL": (300, 40_000), "MXN": (1_500, 120_000), "PLN": (400, 40_000),
    "ZAR": (1_000, 120_000),
}
_ANNUAL_FACTOR = {"hour": 2080.0, "day": 260.0, "week": 52.0, "month": 12.0, "year": 1.0}


@dataclass(frozen=True)
class AnnualPay:
    value: float
    currency: str
    source: str  # "stated_in_text" | "adzuna_disclosed"
    period_inferred: bool
    original_period: str


def period_thresholds(currency: str) -> tuple[float, float]:
    """(hourly_max, monthly_max) magnitudes used to tell hourly, monthly and annual pay apart."""
    return _PERIOD_THRESHOLDS.get(currency.upper(), (200, 15_000))


def infer_period(value: float, currency: str) -> str:
    hourly_max, monthly_max = period_thresholds(currency)
    if value <= hourly_max:
        return "hour"
    if value <= monthly_max:
        return "month"
    return "year"


def _midpoint(low: float | None, high: float | None) -> float | None:
    values = [v for v in (low, high) if v is not None and v > 0]
    if not values:
        return None
    if len(values) == 2 and values[1] < values[0]:
        values.sort()
    return sum(values) / len(values)


def annual_pay(
    posting: Posting,
    stated: StatedPay | None,
    *,
    market_currency: str,
    target_currency: str,
    fx_rates: dict[str, float],
) -> AnnualPay | None:
    """Annualized midpoint pay in the target currency, or None if not disclosed or not convertible.

    Adzuna 'predicted' salaries are estimates, not disclosures, and are never used.
    """
    source: str | None = None
    period: str | None = None
    period_inferred = False
    currency = market_currency
    mid: float | None = None

    if stated and (stated.min or stated.max):
        mid = _midpoint(stated.min, stated.max)
        currency = (stated.currency or market_currency).upper()
        if mid:
            source = "stated_in_text"
            if stated.period:
                period = stated.period
            else:
                period = infer_period(mid, currency)
                period_inferred = True
    if mid is None and not posting.salary_is_predicted:
        mid = _midpoint(posting.salary_min, posting.salary_max)
        if mid:
            source = "adzuna_disclosed"
            period = infer_period(mid, currency)
            period_inferred = period != "year"
    if mid is None or source is None or period is None:
        return None

    annual = mid * _ANNUAL_FACTOR[period]
    if currency != target_currency:
        rate = fx_rates.get(f"{currency}_{target_currency}")
        if rate is None:
            return None
        annual *= rate
    return AnnualPay(
        value=annual, currency=target_currency, source=source, period_inferred=period_inferred, original_period=period
    )
