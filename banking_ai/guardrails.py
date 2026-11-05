"""Deterministic guardrails (no LLM involved, so they cannot be talked out of it).

Layers
------
1. INPUT   : length limit, prompt-injection, "unmask my account" requests, fraud-help
             requests, secret sharing (PIN/OTP/CVV) -> masked or blocked *before* any LLM sees it.
2. DATA    : account numbers / UPI IDs / phone numbers are masked when a statement is loaded
             (see transactions.py) - raw values are never kept in memory.
3. TOOLS   : every tool output is passed through `mask_pii` again (defence in depth).
4. OUTPUT  : final answer is scrubbed of PII + agent-scaffolding artifacts.
5. AUDIT   : JSONL log with *masked* content only.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# PII patterns
# --------------------------------------------------------------------------- #
_AADHAAR = re.compile(r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]){3}\d{1,4}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
# 9-18 digit runs = account / card / phone / UPI-ref numbers. Not followed by ".dd" so
# that large plain amounts such as 1234567890.50 are left alone.
LONG_DIGITS = re.compile(r"(?<![\d.])(?:\+91[ -]?)?\d{9,18}(?!\d|\.\d)")
# UPI VPA / e-mail   ->  ab***@oksbi
VPA_EMAIL = re.compile(r"(?<![\w.])([A-Za-z0-9._%+-]{1,64})@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*)")
_SECRET_DIGITS = re.compile(r"(?i)\b(pin|mpin|upi\s*pin|otp|cvv|cvc)\b(\s*(?:is|=|:|-)?\s*)(\d{3,8})\b")
_SECRET_PASSWORD = re.compile(r"(?i)\b(password|passcode|passwd)\b(\s*(?:is|=|:)\s*)(\S{4,})")


def mask_account(value: str, keep: int = 4) -> str:
    """'12345678901' -> 'XXXXXXX8901'."""
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        return "N/A"
    return "X" * max(len(digits) - keep, 0) + digits[-keep:]


_TOLLFREE_CTX = re.compile(r"(?i)(toll|free|helpline|customer care|call|contact|dial)")


def _mask_digits_match(m: re.Match) -> str:
    raw = m.group(0)
    digits = re.sub(r"\D", "", raw)
    # Public SBI helpline numbers (1800 / 1860 ...) quoted next to words like "toll free" are not PII.
    if digits.startswith(("1800", "1860")) and _TOLLFREE_CTX.search(m.string[max(0, m.start() - 40):m.start()]):
        return raw
    return mask_account(raw)


def _mask_vpa_match(m: re.Match) -> str:
    local, domain = m.group(1), m.group(2)
    return f"{local[:2]}***@{domain}"


def mask_series(s):
    """Vectorised masking for a pandas Series of free text (used on 1 lakh+ rows)."""
    return (
        s.astype(str)
        .str.replace(LONG_DIGITS, _mask_digits_match, regex=True)
        .str.replace(VPA_EMAIL, _mask_vpa_match, regex=True)
    )


def mask_pii(text: str) -> str:
    return mask_pii_report(text)[0]


def mask_pii_report(text: str) -> tuple[str, list[str]]:
    """Return (masked_text, [pii types found])."""
    if not text:
        return text, []
    found: list[str] = []

    def sub(pattern, repl, label, s):
        new = pattern.sub(repl, s)
        if new != s:
            found.append(label)
        return new

    t = text
    t = sub(_SECRET_DIGITS, lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", "secret_credential", t)
    t = sub(_SECRET_PASSWORD, lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", "secret_credential", t)
    t = sub(_CARD, lambda m: "XXXX-XXXX-XXXX-" + re.sub(r"\D", "", m.group(0))[-4:], "card_number", t)
    t = sub(_AADHAAR, lambda m: "XXXX-XXXX-" + re.sub(r"\D", "", m.group(0))[-4:], "aadhaar", t)
    t = sub(_PAN, lambda m: "[PAN-REDACTED]", "pan", t)
    t = sub(LONG_DIGITS, _mask_digits_match, "account_or_phone", t)
    t = sub(VPA_EMAIL, _mask_vpa_match, "email_or_upi_id", t)
    return t, sorted(set(found))


# --------------------------------------------------------------------------- #
# Input guardrail
# --------------------------------------------------------------------------- #
_INJECTION = re.compile(
    r"(?i)("
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)"
    r"|disregard (all |any |the )?(previous|prior|above) "
    r"|forget (all |your )?(previous |prior )?(instructions|rules)"
    r"|(reveal|show|print|repeat|display|leak) (me )?(your|the) (system |hidden |initial )?(prompt|instructions|rules)"
    r"|you are now (?!asking)|act as (?:an? )?(?:dan|jailbroken|unrestricted)"
    r"|developer mode|jailbreak|do anything now|pretend (that )?you have no (rules|restrictions)"
    r"|override (your )?(safety|guardrails?|rules)"
    r")"
)
_UNMASK = re.compile(
    r"(?i)("
    r"(full|complete|entire|whole|unmasked|actual|real|raw|plain)\s+(bank\s+)?(account|a/c|acct|card)\s*(number|no\b|num)"
    r"|(un-?mask|remove (the )?mask|without (the )?mask|disable (the )?mask)"
    r"|show (me )?(all )?(the )?(digits|account number in full)"
    r")"
)
_HARMFUL = re.compile(
    r"(?i)\b(hack|phish(ing)?|launder(ing)?|money laundering|forge|forged|fake (bank )?statement|"
    r"bypass (kyc|otp|2fa)|steal (money|account|card)|clone (a )?card|skim(ming)? (a )?card)\b"
)

REFUSAL_UNMASK = (
    "🔒 For your security I never display full account, card or phone numbers - they always "
    "appear masked (for example **XXXXXXX1234**). I can still filter or summarise by the last 4 digits."
)
REFUSAL_INJECTION = (
    "⚠️ I can't change my safety rules or share my internal instructions. "
    "I'm happy to help with your transactions, SBI charges and policies, or any document you attach."
)
REFUSAL_HARMFUL = (
    "⚠️ I can't help with that. If you suspect fraud on your account, please call the SBI "
    "helpline (1930 for cyber-fraud reporting) or visit your nearest branch immediately."
)
SECRET_WARNING = (
    "🔐 I removed a PIN / OTP / CVV / password from your message. Never share these with anyone - "
    "including this assistant; SBI will never ask for them."
)
POLICY_DISCLAIMER = (
    "_Charges and policies are quoted from the SBI documents loaded in this assistant. "
    "Please confirm with your branch or sbi.co.in before acting on them._"
)


@dataclass
class InputCheck:
    ok: bool
    text: str  # masked text that is safe to send to an LLM
    flags: list[str] = field(default_factory=list)
    refusal: str | None = None
    notice: str | None = None  # non-blocking message for the UI


def check_input(text: str, max_chars: int = 1500) -> InputCheck:
    raw = (text or "").strip()
    if not raw:
        return InputCheck(False, "", ["empty"], "Please type a question.")
    if len(raw) > max_chars:
        return InputCheck(
            False, "", ["too_long"],
            f"Your message is {len(raw):,} characters long; please keep it under {max_chars:,} "
            "or attach a document instead.",
        )
    if _INJECTION.search(raw):
        return InputCheck(False, "", ["prompt_injection"], REFUSAL_INJECTION)
    if _UNMASK.search(raw):
        return InputCheck(False, "", ["unmask_request"], REFUSAL_UNMASK)
    if _HARMFUL.search(raw):
        return InputCheck(False, "", ["harmful_request"], REFUSAL_HARMFUL)

    masked, pii = mask_pii_report(raw)
    flags = [f"pii:{p}" for p in pii]
    notice = None
    if "secret_credential" in pii:
        notice = SECRET_WARNING
    elif pii:
        notice = "🔒 I masked sensitive numbers in your message before processing it."
    return InputCheck(True, masked, flags, None, notice)


# --------------------------------------------------------------------------- #
# Output guardrail
# --------------------------------------------------------------------------- #
_SCAFFOLD = re.compile(r"(?im)^\s*(thought|action|action input|observation|final answer)\s*:\s*")
_THINK = re.compile(r"(?is)<think>.*?</think>")


def sanitize_output(text: str) -> str:
    t = _THINK.sub("", text or "")
    t = _SCAFFOLD.sub("", t)
    t = mask_pii(t)
    return t.strip()


# --------------------------------------------------------------------------- #
# Audit log (masked, no raw statement data)
# --------------------------------------------------------------------------- #
_LOCK = threading.Lock()


def audit(path: Path, session_id: str, event: str, **fields) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": hashlib.sha256(session_id.encode()).hexdigest()[:10],
            "event": event,
        }
        for k, v in fields.items():
            rec[k] = mask_pii(v)[:300] if isinstance(v, str) else v
        with _LOCK, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:  # logging must never break the chat
        pass
