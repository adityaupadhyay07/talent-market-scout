"""Deterministic market statistics, confidence tags, hiring outlook and fact list.

Every number in the brief is computed here from posting records; the LLM only
phrases findings around these facts.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .normalize import AnnualPay, annual_pay, company_key, skills_for_posting
from .schemas import (
    Confidence,
    Fact,
    HiringOutlook,
    Outlook,
    Posting,
    PostingExtraction,
    SalaryBand,
    SkillCount,
)

# --- Confidence thresholds -------------------------------------------------- #
# High: enough postings that one or two odd records cannot move the finding.
# Medium: a real signal but small enough that a handful of postings could shift it.
# Low: fewer than ten observations; directional only.
HIGH_N = 30
MEDIUM_N = 10
# Pay is "consistent" when the middle-50% spread is at most 60% of the median.
PAY_SPREAD_MAX = 0.60
# If more than this share of pay values needed period inference, drop one level.
INFERRED_PERIOD_MAX_SHARE = 0.30
# A skill needs this many mentions (and HIGH_N / MEDIUM_N postings overall) for High / Medium.
SKILL_HIGH_MENTIONS = 10
SKILL_MEDIUM_MENTIONS = 5

# --- Hiring outlook (demand-side proxy; see README "Known limitations") ----- #
HARD_TOTAL_AVAILABLE = 500
HARD_RECENT_SHARE = 0.50
HARD_DISTINCT_EMPLOYERS = 25
COMPETITIVE_TOTAL_AVAILABLE = 100
COMPETITIVE_DISTINCT_EMPLOYERS = 15
RECENT_DAYS = 14

_LEVELS: list[Confidence] = ["Low", "Medium", "High"]


def _by_n(n: int) -> Confidence:
    if n >= HIGH_N:
        return "High"
    if n >= MEDIUM_N:
        return "Medium"
    return "Low"


def _downgrade(level: Confidence) -> Confidence:
    return _LEVELS[max(0, _LEVELS.index(level) - 1)]


def _round_money(value: float, currency: str) -> float:
    step = 10_000 if currency in {"INR", "MXN", "ZAR", "BRL"} else 1_000
    return float(round(value / step) * step)


def fmt_money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def _pct(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


@dataclass
class Aggregation:
    stats: dict
    facts: list[Fact]
    outlook: HiringOutlook
    salary_band: SalaryBand | None
    salary_note: str
    lead_skills: list[SkillCount]
    suggested_title: str
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


def aggregate(
    *,
    postings: list[Posting],
    extractions: dict[str, PostingExtraction],
    role: str,
    market_currency: str,
    target_currency: str,
    fx_rates: dict[str, float],
    fx_as_of: str | None,
    total_available: int | None,
    now: datetime | None = None,
) -> Aggregation:
    now = now or datetime.now(timezone.utc)
    warnings: list[str] = []
    assumptions: list[str] = []

    # Relevance: the LLM's per-posting verdict wins; unanalyzed postings keep the title-filter verdict.
    relevant = [p for p in postings if extractions.get(p.id) is None or extractions[p.id].relevant]
    unanalyzed = [p for p in postings if p.id not in extractions]
    if unanalyzed:
        warnings.append(
            f"{len(unanalyzed)} postings could not be analyzed by the model; they count toward volume "
            "but contribute no skills."
        )
    n = len(relevant)
    facts: list[Fact] = []
    ids = [p.id for p in relevant]

    # ---------------- Demand & volume ---------------- #
    ages = [
        max(0, (now - (p.created if p.created.tzinfo else p.created.replace(tzinfo=timezone.utc))).days)
        for p in relevant
        if p.created
    ]
    recent = sum(1 for a in ages if a <= RECENT_DAYS)
    recent_share = recent / len(ages) if ages else 0.0
    median_age = statistics.median(ages) if ages else None
    facts.append(
        Fact(
            id="F-demand-volume",
            category="demand",
            text=(
                f"{n} relevant postings were analyzed"
                + (f"; the jobs API reported {total_available:,} matching listings in total" if total_available else "")
                + "."
            ),
            numbers=[n] + ([float(total_available)] if total_available else []),
            posting_count=n,
            confidence=_by_n(n),
            confidence_reason=f"based on {n} deduplicated, relevant postings",
            evidence_posting_ids=ids[:5],
        )
    )
    if ages:
        facts.append(
            Fact(
                id="F-demand-recency",
                category="demand",
                text=(
                    f"{recent} of {len(ages)} postings ({_pct(recent, len(ages))}%) were posted in the last "
                    f"{RECENT_DAYS} days; median posting age is {median_age:g} days."
                ),
                numbers=[recent, len(ages), _pct(recent, len(ages)), RECENT_DAYS, float(median_age)],
                posting_count=len(ages),
                confidence=_by_n(len(ages)),
                confidence_reason=f"{len(ages)} postings carry a posting date",
                evidence_posting_ids=[p.id for p in relevant if p.created][:5],
            )
        )

    # ---------------- Employers ---------------- #
    employer_display: dict[str, str] = {}
    employer_counts: Counter[str] = Counter()
    employer_ids: dict[str, list[str]] = {}
    for p in relevant:
        key = company_key(p.company)
        if not key:
            continue
        employer_display.setdefault(key, p.company or key)
        employer_counts[key] += 1
        employer_ids.setdefault(key, []).append(p.id)
    distinct_employers = len(employer_counts)
    top_employers = [
        {"employer": employer_display[k], "postings": c} for k, c in employer_counts.most_common(10)
    ]
    top5_share = _pct(sum(c for _, c in employer_counts.most_common(5)), n) if n else 0.0
    if top_employers:
        leaders = ", ".join(f"{e['employer']} ({e['postings']})" for e in top_employers[:5])
        facts.append(
            Fact(
                id="F-employers-top",
                category="employers",
                text=(
                    f"{distinct_employers} distinct employers are hiring; the top five account for {top5_share}% "
                    f"of postings: {leaders}."
                ),
                numbers=[distinct_employers, top5_share] + [float(e["postings"]) for e in top_employers[:5]],
                posting_count=n,
                confidence=_by_n(n),
                confidence_reason=f"employer named on {sum(employer_counts.values())} of {n} postings",
                evidence_posting_ids=[i for k, _ in employer_counts.most_common(5) for i in employer_ids[k][:1]],
            )
        )

    # ---------------- Compensation ---------------- #
    pay: list[tuple[str, AnnualPay]] = []
    unconvertible = 0
    for p in relevant:
        ext = extractions.get(p.id)
        value = annual_pay(
            p,
            ext.stated_pay if ext else None,
            market_currency=market_currency,
            target_currency=target_currency,
            fx_rates=fx_rates,
        )
        if value:
            pay.append((p.id, value))
        elif (ext and ext.stated_pay and (ext.stated_pay.min or ext.stated_pay.max)) or (
            not p.salary_is_predicted and (p.salary_min or p.salary_max)
        ):
            unconvertible += 1
    disclosed = len(pay) + unconvertible
    predicted_only = sum(1 for p in relevant if p.salary_is_predicted and p.id not in {i for i, _ in pay})
    facts.append(
        Fact(
            id="F-pay-disclosure",
            category="compensation",
            text=(
                f"{disclosed} of {n} postings ({_pct(disclosed, n)}%) disclose pay. "
                f"{predicted_only} more show only an estimated salary from the jobs API, which is excluded."
            ),
            numbers=[disclosed, n, _pct(disclosed, n), predicted_only],
            posting_count=n,
            confidence=_by_n(n),
            confidence_reason=f"share computed over {n} postings",
            evidence_posting_ids=[i for i, _ in pay][:5],
        )
    )
    if unconvertible:
        warnings.append(
            f"{unconvertible} postings state pay in a currency other than {target_currency} with no FX rate "
            "configured; they are excluded from the salary range."
        )
    if target_currency != market_currency and fx_rates:
        assumptions.append(
            f"Pay converted from {market_currency} to {target_currency} using a static rate"
            + (f" as of {fx_as_of}" if fx_as_of else "")
            + "."
        )

    salary_band: SalaryBand | None = None
    salary_note: str
    values = sorted(v.value for _, v in pay)
    inferred = sum(1 for _, v in pay if v.period_inferred)
    if inferred:
        assumptions.append(
            f"{inferred} pay values had no stated period; hourly/monthly/annual was inferred from magnitude "
            f"and annualized (2,080 hours, 12 months)."
        )
    if len(values) >= 3:
        if len(values) >= 4:
            p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
        else:
            p25, p75 = values[0], values[-1]
        median = statistics.median(values)
        spread = (p75 - p25) / median if median else 0.0
        level = _by_n(len(values))
        reason = f"{len(values)} postings with disclosed pay; middle-50% spread is {spread:.0%} of the median"
        if spread > PAY_SPREAD_MAX:
            level = _downgrade(level)
            reason += " (wide, so downgraded)"
        if inferred / len(values) > INFERRED_PERIOD_MAX_SHARE:
            level = _downgrade(level)
            reason += f"; {inferred} values needed period inference (downgraded)"
        low_r, med_r, high_r = (_round_money(x, target_currency) for x in (p25, median, p75))
        salary_band = SalaryBand(
            currency=target_currency,
            low=low_r,
            median=med_r,
            high=high_r,
            basis=f"middle 50% of {len(values)} postings with disclosed pay, annualized",
        )
        facts.append(
            Fact(
                id="F-pay-band",
                category="compensation",
                text=(
                    f"Disclosed annual pay has a median of {fmt_money(med_r, target_currency)}; the middle 50% "
                    f"runs {fmt_money(low_r, target_currency)} to {fmt_money(high_r, target_currency)} "
                    f"({len(values)} postings)."
                ),
                numbers=[med_r, low_r, high_r, float(len(values))],
                posting_count=len(values),
                confidence=level,
                confidence_reason=reason,
                evidence_posting_ids=[i for i, _ in pay][:5],
            )
        )
        salary_note = salary_band.basis
    else:
        salary_note = (
            f"Only {len(values)} postings disclose usable pay, too few for a reliable band; "
            "benchmark pay with a dedicated salary survey before setting the offer."
        )
        warnings.append(salary_note)

    # ---------------- Skills ---------------- #
    skill_counts: Counter[str] = Counter()
    skill_ids: dict[str, list[str]] = {}
    analyzed_relevant = [p for p in relevant if p.id in extractions]
    for p in analyzed_relevant:
        for skill in skills_for_posting(extractions[p.id].skills):
            skill_counts[skill] += 1
            skill_ids.setdefault(skill, []).append(p.id)
    base = len(analyzed_relevant)
    lead_skills = [
        SkillCount(skill=s, postings=c, share=round(c / base, 3)) for s, c in skill_counts.most_common(15)
    ] if base else []
    for rank, sc in enumerate(lead_skills[:8], start=1):
        if base >= HIGH_N and sc.postings >= SKILL_HIGH_MENTIONS:
            level: Confidence = "High"
        elif base >= MEDIUM_N and sc.postings >= SKILL_MEDIUM_MENTIONS:
            level = "Medium"
        else:
            level = "Low"
        facts.append(
            Fact(
                id=f"F-skill-{rank}",
                category="skills",
                text=f"{sc.skill} is requested in {sc.postings} of {base} postings ({_pct(sc.postings, base)}%).",
                numbers=[sc.postings, base, _pct(sc.postings, base), rank],
                posting_count=base,
                confidence=level,
                confidence_reason=f"{sc.postings} mentions across {base} analyzed postings",
                evidence_posting_ids=skill_ids[sc.skill][:5],
            )
        )
    if base and not lead_skills:
        warnings.append("Posting descriptions named no concrete skills; skill recommendations are unavailable.")

    # ---------------- Suggested title ---------------- #
    title_counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for p in analyzed_relevant:
        t = " ".join(extractions[p.id].normalized_title.split())
        if t:
            k = t.lower()
            display.setdefault(k, t)
            title_counts[k] += 1
    suggested_title = display[title_counts.most_common(1)[0][0]] if title_counts else role

    # ---------------- Outlook ---------------- #
    outlook = _outlook(
        n=n,
        total_available=total_available,
        recent_share=recent_share,
        distinct_employers=distinct_employers,
        top5_share=top5_share,
    )

    stats = {
        "demand": {
            "relevant_postings": n,
            "total_available_reported_by_api": total_available,
            "posted_last_14_days": recent,
            "recent_share_pct": round(recent_share * 100, 1),
            "median_posting_age_days": median_age,
            "distinct_employers": distinct_employers,
            "top_employers": top_employers,
            "top5_employer_share_pct": top5_share,
        },
        "compensation": {
            "currency": target_currency,
            "period": "year",
            "postings_with_usable_pay": len(values),
            "postings_disclosing_pay": disclosed,
            "disclosure_share_pct": _pct(disclosed, n),
            "estimated_only_excluded": predicted_only,
            "values_with_inferred_period": inferred,
            "p25": salary_band.low if salary_band else None,
            "median": salary_band.median if salary_band else None,
            "p75": salary_band.high if salary_band else None,
            "min": round(values[0]) if values else None,
            "max": round(values[-1]) if values else None,
        },
        "skills": {
            "postings_analyzed": base,
            "top": [s.model_dump() for s in lead_skills],
        },
        "titles": [{"title": display[k], "postings": c} for k, c in title_counts.most_common(5)],
    }
    return Aggregation(
        stats=stats,
        facts=facts,
        outlook=outlook,
        salary_band=salary_band,
        salary_note=salary_note,
        lead_skills=lead_skills[:5],
        suggested_title=suggested_title,
        warnings=warnings,
        assumptions=assumptions,
    )


def _outlook(
    *, n: int, total_available: int | None, recent_share: float, distinct_employers: int, top5_share: float
) -> HiringOutlook:
    total = total_available or n
    signals = {
        "total_available": total_available,
        "relevant_postings": n,
        "recent_share_pct": round(recent_share * 100, 1),
        "distinct_employers": distinct_employers,
        "top5_employer_share_pct": top5_share,
    }
    rating: Outlook
    if n == 0:
        return HiringOutlook(
            rating="Not enough data",
            reason="No relevant postings were found, so demand can't be rated. Try a broader job title, a larger "
            "area or a longer date window.",
            signals=signals,
        )
    if total >= HARD_TOTAL_AVAILABLE and recent_share >= HARD_RECENT_SHARE and distinct_employers >= HARD_DISTINCT_EMPLOYERS:
        rating = "Hard to fill"
        reason = (
            f"{total:,} open listings, {signals['recent_share_pct']}% posted in the last {RECENT_DAYS} days and "
            f"{distinct_employers} employers competing point to heavy, fresh demand."
        )
    elif total >= COMPETITIVE_TOTAL_AVAILABLE or distinct_employers >= COMPETITIVE_DISTINCT_EMPLOYERS:
        rating = "Competitive"
        reason = (
            f"{distinct_employers} employers are hiring across {total:,} listings, so pay and ad quality will "
            "decide who gets applicants."
        )
    else:
        rating = "Favourable"
        reason = (
            f"Only {total:,} listings from {distinct_employers} employers, so few rivals are bidding for this profile"
            + ("; evidence is thin, treat as directional." if n < MEDIUM_N else ".")
        )
    return HiringOutlook(rating=rating, reason=reason, signals=signals)


# --------------------------------------------------------------------------- #
# Narrative number check
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(k|m|lakh|lakhs|l|cr|crore)?\b", re.I)
_MULT = {"k": 1e3, "m": 1e6, "lakh": 1e5, "lakhs": 1e5, "l": 1e5, "cr": 1e7, "crore": 1e7}


def numbers_in(text: str) -> list[float]:
    found: list[float] = []
    for whole, frac, unit in _NUM.findall(text):
        value = float(whole.replace(",", "") + (f".{frac}" if frac else ""))
        if unit:
            value *= _MULT[unit.lower()]
        found.append(value)
    return found


def statement_is_grounded(statement: str, cited: list[Fact], *, tolerance: float = 0.02) -> bool:
    """True if every number in the statement matches a number in the cited facts (small list counts allowed)."""
    allowed = [x for f in cited for x in f.numbers]
    for value in numbers_in(statement):
        if value <= 12 and value == int(value):
            continue
        if not any(abs(value - a) <= max(tolerance * abs(a), 0.051) for a in allowed):
            return False
    return True
