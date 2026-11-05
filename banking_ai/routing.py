"""Cheap, deterministic intent routing (no LLM). Ambiguous messages return None -> LLM router."""
from __future__ import annotations

import re

_TXN = re.compile(
    r"(?i)\b(transactions?|txns?|(?:bank|account|my|mini|e-?)\s*statements?|statements? of account|spen[dt]|spending|paid|payments?|received|credited|debited|debit|credit|"
    r"withdr\w+|deposits?|balance|highest|lowest|maximum|minimum|max|min|largest|biggest|smallest|total|average|"
    r"how many|upi|neft|imps|rtgs|salary|last month|this month|last year|merchants?|payees?|expenses?|income|"
    r"compan(y|ies)|profile)\b")
_POLICY = re.compile(
    r"(?i)\b(charges?|fees?|policy|policies|privacy|circular|notice|waiver|safe ?custody|title deeds?|bsbd|kcc|"
    r"business correspondent|annexure|penalt(y|ies)|w\.e\.f|revision|schedule of charges|terms|compliance|rules?)\b")
_PERSONAL = re.compile(r"(?i)\b(my|mine|i|me|i've|ive)\b")
_DOC = re.compile(r"(?i)\b(uploaded|attached|attachment|this (document|file|pdf|doc)|the (document|file|pdf|doc)\b|my (document|file|pdf|doc))")
_GREET = re.compile(r"(?i)^\s*(hi|hello|hey|namaste|good (morning|afternoon|evening)|thanks?|thank you|bye|ok(ay)?)\b[\s!.?]*$")
_STATUS = re.compile(r"(?i)\b(what|which)\b.*\b(data|files?|documents?|pdfs?)\b.*\b(loaded|available|have|indexed|use)\b")

INTENTS = ("TRANSACTION", "POLICY", "DOCUMENT", "HYBRID", "SMALLTALK", "OFFTOPIC", "STATUS")

SMALLTALK_REPLY = ("Hello! 👋 I'm your SBI banking assistant. Ask me about **your transactions** (highest/lowest payment, "
                   "spend by company, monthly totals, balances) or **SBI charges and policies** - or attach a document and ask about it.")
OFFTOPIC_REPLY = ("I can only help with your bank transactions, SBI charges/policies, and documents you attach. "
                  "Could you rephrase your question along those lines?")


def keyword_hits(text: str) -> tuple[int, int]:
    """(transaction keyword hits incl. personal pronouns, policy keyword hits)."""
    t = len(_TXN.findall(text)) + (1 if _PERSONAL.search(text) else 0)
    return t, len(_POLICY.findall(text))


_FOLLOWUP_INHERIT = ("TRANSACTION", "POLICY", "DOCUMENT", "HYBRID")


def inherit_intent(text: str, last_intent: str | None, has_history: bool) -> str | None:
    """A follow-up such as "why did they say that?" / "explain more" has no topic keywords of its own:
    keep the previous turn's intent instead of asking an LLM to guess (which used to drift to DOCUMENT)."""
    if has_history and last_intent in _FOLLOWUP_INHERIT and keyword_hits(text) == (0, 0) \
            and not _GREET.match(text) and not _STATUS.search(text):
        return last_intent
    return None


def heuristic_intent(text: str, has_uploads: bool, has_history: bool = False) -> str | None:
    if _GREET.match(text):
        return "SMALLTALK"
    if _STATUS.search(text):
        return "STATUS"
    if has_uploads and _DOC.search(text):
        return "DOCUMENT"
    if has_history and len(text.split()) <= 5:
        return None  # short follow-up ("and the minimum?") -> needs conversation context -> LLM router
    t = len(_TXN.findall(text)) + (1 if _PERSONAL.search(text) else 0)
    p = len(_POLICY.findall(text))
    if t and not p:
        return "TRANSACTION"
    if p and not t:
        # With an attachment in the chat the answer may live in THAT file (e.g. "summarise the privacy statement"),
        # so use the Document Analyst, which searches the attachment first and the official SBI index second.
        return "DOCUMENT" if has_uploads else "POLICY"
    return None  # ambiguous or follow-up -> LLM router


