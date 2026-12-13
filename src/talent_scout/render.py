"""Markdown rendering of a MarketBrief.

Every value that came from a posting, the user or the model passes through `md_escape`, so text in a job
ad cannot add links, images, HTML or table cells to the brief.
"""

from __future__ import annotations

from .guards import md_escape as _t
from .schemas import MarketBrief

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
_OUTLOOK = {
    "Favourable": "🟢 Favourable",
    "Competitive": "🟠 Competitive",
    "Hard to fill": "🔴 Hard to fill",
    "Not enough data": "⚪ Not enough data",
}


def _money(value: float, currency: str) -> str:
    return f"{_t(currency)} {value:,.0f}"


def _cell(value: object) -> str:
    return _t(value if value is not None else "n/a")


def render_markdown(brief: MarketBrief) -> str:
    rec = brief.recommendations
    notes = brief.run_notes
    demand = brief.market_stats.get("demand", {})
    comp = brief.market_stats.get("compensation", {})
    lines: list[str] = [
        f"# Talent Market Brief: {_t(brief.role)}, {_t(brief.location)}",
        "",
        f"_Generated {brief.generated_at:%Y-%m-%d %H:%M} UTC · market {_t(brief.country_code.upper())} · "
        f"pay in {_t(brief.currency)}/year · {notes.postings_relevant} relevant postings_",
        "",
        "## Summary",
        "",
        _t(brief.summary),
        "",
        "## Hiring outlook",
        "",
        f"**{_OUTLOOK[brief.hiring_outlook.rating]}** — {_t(brief.hiring_outlook.reason)}",
        "",
        "## Insights",
        "",
        "| # | Insight | Confidence | Postings |",
        "|---|---|---|---|",
    ]
    for i, ins in enumerate(brief.insights, start=1):
        lines.append(f"| {i} | {_cell(ins.statement)} | {_BADGE[ins.confidence]} | {ins.posting_count} |")
    lines += [
        "",
        "Confidence: **High** = 30+ supporting postings and consistent values; **Medium** = 10-29 postings or "
        "mixed values; **Low** = under 10 postings, directional only.",
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {_t(rec.job_title)} — {_t(rec.title_rationale)}",
    ]
    if rec.salary_band:
        band = rec.salary_band
        lines.append(
            f"- **Salary band:** {_money(band.low, band.currency)} – {_money(band.high, band.currency)} per year "
            f"(median {_money(band.median, band.currency)}; {_t(band.basis)})"
        )
    else:
        lines.append(f"- **Salary band:** not stated. {_t(rec.salary_note)}")
    if rec.lead_skills:
        skills = ", ".join(f"{_t(s.skill)} ({s.share:.0%})" for s in rec.lead_skills)
        lines.append(f"- **Lead the job description with:** {skills}")
    else:
        lines.append("- **Lead the job description with:** no skills could be extracted reliably.")

    lines += ["", "## Market data", "", "### Demand", ""]
    lines.append(f"- Relevant postings analyzed: {demand.get('relevant_postings', 0)}")
    if demand.get("total_available_reported_by_api"):
        lines.append(f"- Listings reported by the jobs API for the main query: {demand['total_available_reported_by_api']:,}")
    lines.append(
        f"- Posted in the last 14 days: {demand.get('posted_last_14_days', 0)} ({demand.get('recent_share_pct', 0)}%); "
        f"median age {_cell(demand.get('median_posting_age_days'))} days"
    )
    lines.append(f"- Distinct employers: {demand.get('distinct_employers', 0)}")
    if demand.get("top_employers"):
        lines += ["", "| Employer | Postings |", "|---|---|"]
        lines += [f"| {_cell(e['employer'])} | {e['postings']} |" for e in demand["top_employers"][:10]]

    lines += ["", "### Compensation", ""]
    lines.append(
        f"- Postings disclosing pay: {comp.get('postings_disclosing_pay', 0)} ({comp.get('disclosure_share_pct', 0)}%); "
        f"estimated-only salaries excluded: {comp.get('estimated_only_excluded', 0)}"
    )
    if comp.get("median") is not None:
        cur = comp["currency"]
        lines.append(
            f"- Annual pay: 25th pct {_money(comp['p25'], cur)} · median {_money(comp['median'], cur)} · "
            f"75th pct {_money(comp['p75'], cur)} (n={comp['postings_with_usable_pay']})"
        )

    skills_top = brief.market_stats.get("skills", {}).get("top", [])
    if skills_top:
        lines += ["", "### Skills", "", "| Skill | Postings | Share |", "|---|---|---|"]
        lines += [f"| {_cell(s['skill'])} | {s['postings']} | {s['share']:.0%} |" for s in skills_top[:15]]

    lines += ["", "## Run notes", ""]
    if notes.questions_and_answers:
        lines.append("**Clarifying questions**")
        lines.append("")
        lines += [f"- Round {q.round}: {_t(q.question)} → *{_t(q.answer)}*" for q in notes.questions_and_answers]
        lines.append("")
    else:
        lines += ["**Clarifying questions:** none needed.", ""]
    if notes.search_plan:
        plan = notes.search_plan
        lines += [
            f"**Search plan** — {_t(notes.plan_review)}. Titles {_t(', '.join(plan.title_variants))}; "
            f"where '{_t(plan.where or plan.country_code.upper())}'; last {plan.max_days_old} days.",
            "",
        ]
    quarantined = len(notes.postings_quarantined)
    lines += [
        f"**Funnel:** {notes.postings_fetched} fetched → {notes.postings_after_dedupe} after dedupe → "
        f"{notes.postings_passing_title_filter} title-matched → {quarantined} quarantined → "
        f"{notes.postings_analyzed} analyzed → {notes.postings_relevant} relevant · "
        f"{notes.fetch_attempts} search attempt(s) · model {_t(notes.model)}",
        "",
        "| Attempt | Query | Where | Days | Returned | New | Error |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {s.attempt + 1} | {_cell(s.query)} | {_cell(s.where or '(country)')} | {s.max_days_old} | {s.returned} | "
        f"{s.new_unique} | {_cell(s.error or '')} |"
        for s in notes.searches
    ]
    if notes.postings_quarantined:
        lines += ["", "**Quarantined postings** (text addressed to an AI model; excluded from every figure)", ""]
        lines += [f"- {_t(q.title)} ({_t(q.id)}): {_t(q.reason)}" for q in notes.postings_quarantined]
    if notes.assumptions:
        lines += ["", "**Assumptions**", ""] + [f"- {_t(a)}" for a in notes.assumptions]
    if notes.warnings:
        lines += ["", "**Warnings**", ""] + [f"- {_t(w)}" for w in notes.warnings]
    lines += [
        "",
        f"_Evidence: {len(brief.evidence)} postings with IDs and links are listed in the JSON brief (`evidence`)._",
        "",
    ]
    return "\n".join(lines)
