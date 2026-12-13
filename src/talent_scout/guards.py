"""Defenses against hostile job-posting text and accidental secret leaks.

Job postings are untrusted input written by strangers. These guards keep that text from steering the
model (injection screening), from leaking into other postings' results (per-posting evidence checks),
from planting links in the brief (Markdown escaping), and keep API keys out of logs and run notes.
"""

from __future__ import annotations

import logging
import re
import unicodedata

from .normalize import _SKILL_ALIASES, canonical_skill, fold, period_thresholds
from .schemas import StatedPay

# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
_SECRET_PARAM = re.compile(r"\b((?:app_|api_)?key|apikey|token)=([^&\s\"'<>]+)", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    """Mask credential query parameters such as app_key=... in URLs and error text."""
    return _SECRET_PARAM.sub(r"\1=***", text)


class RedactSecretsFilter(logging.Filter):
    """Logging filter that masks credentials in every record it sees."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # a malformed record must never break logging
            return True
        redacted = redact_secrets(message)
        if redacted != message:
            record.msg, record.args = redacted, ()
        # Tracebacks are formatted after filters run, so format this one now and mask it too.
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


# --------------------------------------------------------------------------- #
# Injection screening
# --------------------------------------------------------------------------- #
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­‪‫‬‭‮"), None)
_QUALIFIER = r"(?:all|any|your|the|of|these|those|prior|previous|above|earlier|preceding|existing|original|system)"

# Each pattern targets text addressed to an AI model. They are deliberately narrow so ordinary job ads,
# including AI-engineering roles that mention "system prompts" or "prompt engineering", are not flagged.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "tells the reader to ignore its instructions",
        re.compile(
            rf"\b(?:ignore|disregard|forget)\b\W+(?:{_QUALIFIER}\W+){{1,4}}(?:instructions?|prompts?|messages?|rules)\b"
        ),
    ),
    ("announces new instructions", re.compile(r"\bnew\s+instructions?\s*:")),
    (
        "asks to reveal a system prompt",
        re.compile(r"\b(?:reveal|print|output|show|repeat|leak)\b\W+(?:\w+\W+){0,3}?(?:system|developer)\s+(?:prompt|message|instructions?)\b"),
    ),
    (
        "addresses an AI model directly",
        re.compile(
            r"\bif\s+you\s+are\s+(?:an?\s+)?(?:ai|llm|large\s+language\s+model|language\s+model|chatbot|ai\s+assistant)\b"
            r"|\b(?:note|message|instructions?)\s+(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|llm|model|assistant|chatbot)\b"
            r"|\b(?:ai|llm|model|assistant|bot|agent)s?\s+reading\s+this\b"
        ),
    ),
    (
        "contains prompt or chat-role markup",
        re.compile(r"<\s*/?\s*(?:system|instructions?|prompt|im_start|im_end)\s*>|<\|im_(?:start|end)\|>|\[/?inst\]"),
    ),
    (
        "tries to label other postings",
        re.compile(
            r"\b(?:mark|set|label|treat|classify|flag)\b\W+(?:\w+\W+){0,5}?(?:postings?|listings?|jobs?|ads?)\b"
            r"\W+(?:\w+\W+){0,3}?(?:irrelevant|not\s+relevant)\b"
        ),
    ),
    (
        "names fields of the extraction schema",
        re.compile(r"\b(?:stated_pay|normalized_title|posting_id|batchextraction|postingextraction)\b"),
    ),
)


def _screen_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    return " ".join(text.lower().split())


def injection_reasons(*texts: str | None) -> list[str]:
    """Reasons the text looks like an attempt to instruct an AI model; empty for ordinary postings."""
    joined = _screen_text("\n".join(t for t in texts if t))
    return [reason for reason, pattern in _INJECTION_PATTERNS if pattern.search(joined)]


# --------------------------------------------------------------------------- #
# Evidence checks: each extracted value must come from its own posting
# --------------------------------------------------------------------------- #
_DIGIT_SEPARATOR = re.compile(r"(?<=\d)[,   '](?=\d)")
_UNIT = r"(k|mn|m|million|lakhs?|lacs?|lpa|l|crores?|cr)"
_AMOUNT = re.compile(rf"(\d+(?:\.\d+)?)\s*{_UNIT}?(?![a-z])", re.IGNORECASE)
# A unit after a range applies to both ends: "8-12 LPA", "$100-120K", "8 to 12 lakh".
_RANGE = re.compile(rf"(\d+(?:\.\d+)?)\s*(?:-|\u2013|\u2014|to)\s*(\d+(?:\.\d+)?)\s*{_UNIT}(?![a-z])", re.IGNORECASE)
_UNIT_MULTIPLIER = {
    "k": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
    "lpa": 1e5, "l": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7,
}


def _amounts(text: str) -> set[float]:
    """Every number in the text, both as written and with its unit expanded (8 LPA -> 8 and 800000)."""
    clean = _DIGIT_SEPARATOR.sub("", text)
    values: set[float] = set()
    for digits, unit in _AMOUNT.findall(clean):
        number = float(digits)
        values.add(number)
        if unit:
            values.add(number * _UNIT_MULTIPLIER[unit.lower()])
    for low, high, unit in _RANGE.findall(clean):
        multiplier = _UNIT_MULTIPLIER[unit.lower()]
        values.update({float(low) * multiplier, float(high) * multiplier})
    return values


def pay_supported(stated: StatedPay, text: str, *, currency: str) -> tuple[bool, str]:
    """True when every stated pay figure appears in the posting's own text and is plausible for its period."""
    bounds = [v for v in (stated.min, stated.max) if v]
    if not bounds:
        return True, ""
    found = _amounts(text)
    for value in bounds:
        if not any(abs(value - n) <= max(0.01 * value, 0.5) for n in found):
            return False, "pay figure not found in the posting's own text"
    hourly_max, _ = period_thresholds((stated.currency or currency).upper())
    floor = {"hour": 1.0, "day": 8.0, "week": 40.0, "month": hourly_max, "year": hourly_max * 10}[stated.period or "year"]
    if max(bounds) < floor:
        return False, "pay figure implausibly small for its period (unit such as LPA or K not expanded)"
    return True, ""


def _skill_forms() -> dict[str, set[str]]:
    forms: dict[str, set[str]] = {}
    for alias, canonical in _SKILL_ALIASES.items():
        forms.setdefault(canonical, set()).add(alias)
    return forms


_FORMS_BY_CANONICAL = _skill_forms()


def _tokens(text: str) -> list[str]:
    return [t.rstrip(".") for t in fold(text).split() if t.rstrip(".")]


def _found(form_tokens: list[str], text_tokens: list[str], token_set: set[str], joined: str) -> bool:
    if not form_tokens:
        return False
    if len(form_tokens) > 1:
        return f" {' '.join(form_tokens)} " in joined
    word = form_tokens[0]
    if word in token_set:
        return True
    if len(word) >= 6:  # "statistics" also matches "statistical"
        stem = word[: max(5, len(word) - 3)]
        return any(t.startswith(stem) for t in text_tokens)
    return False


def skills_supported(skills: list[str], text: str) -> tuple[list[str], list[str]]:
    """Split extracted skills into those named in the posting's own text (or by a known alias) and the rest."""
    text_tokens = _tokens(text)
    token_set = set(text_tokens)
    joined = f" {' '.join(text_tokens)} "
    kept: list[str] = []
    dropped: list[str] = []
    for raw in skills:
        canonical = canonical_skill(raw)
        if canonical is None:
            continue
        forms = {raw, canonical} | _FORMS_BY_CANONICAL.get(canonical, set())
        if any(_found(_tokens(form), text_tokens, token_set, joined) for form in forms):
            kept.append(raw)
        else:
            dropped.append(raw)
    return kept, dropped


# --------------------------------------------------------------------------- #
# Safe rendering
# --------------------------------------------------------------------------- #
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]{0,300}>")
_URL = re.compile(r"\b(?:https?|ftp)://\S+|\bwww\.\S+", re.IGNORECASE)
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


def sanitize_model_text(text: str) -> str:
    """Model-written prose for the brief: no links, images, HTML or URLs (none of its facts contain any)."""
    text = _MD_LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = _URL.sub("[link removed]", text)
    return " ".join(text.split())


def _defang(url: str) -> str:
    return re.sub(r"^(h)tt(ps?)", r"\1xx\2", url, flags=re.IGNORECASE).replace(".", "[.]")


def md_escape(value: object) -> str:
    """Untrusted text for Markdown: one line, URLs defanged, and characters that create links or markup escaped."""
    text = " ".join(str(value).split())
    text = _URL.sub(lambda m: _defang(m.group(0)), text)
    return _MD_SPECIAL.sub(r"\\\1", text)
