"""CrewAI tools. Agents never touch raw data: they call these deterministic tools.

Every tool result is (1) PII-masked again and (2) length-capped before it reaches an LLM.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, field_validator

from config import settings

from .guardrails import mask_pii
from .session import SessionContext
from .transactions import TxnQuery

_NULLISH = {"", "null", "none", "n/a", "nan", "undefined"}


def _finish(ctx: SessionContext, tool: str, text: str) -> str:
    ctx.tool_log.append(tool)
    text = mask_pii(text)
    if len(text) > settings.max_tool_chars:
        text = text[: settings.max_tool_chars] + "\n[output truncated - narrow the filters]"
    return text


class _NullTolerant(BaseModel):
    """LLMs often send "null"/"" for unused arguments; treat those as None."""

    @field_validator("*", mode="before")
    @classmethod
    def _nullish(cls, v):
        if isinstance(v, str) and v.strip().lower() in _NULLISH:
            return None
        return v


# --------------------------------------------------------------------------- #
# 1. Transactions
# --------------------------------------------------------------------------- #
class TxnArgs(_NullTolerant):
    operation: Optional[Literal["profile", "max", "min", "sum", "count", "average", "list", "group_by", "balance"]] = Field(
        "profile",
        description=("profile=account overview | max/min=highest/lowest transaction(s) | sum/count/average=aggregate stats "
                     "| list=show transactions | group_by=breakdown (needs group_by) | balance=opening/closing/high/low balance"))
    direction: Optional[Literal["debit", "credit", "any"]] = Field(
        "any", description="debit=money out (spent, paid, withdrawn); credit=money in (received, deposited, salary)")
    period: Optional[str] = Field(
        None, description=("Relative/preset period: last_7_days, last_30_days, last_90_days, last_365_days, this_month, last_month, "
                           "this_year, last_year, this_fy, last_fy, fy2023-24, 2024-03 (a month) or 2024 (a year). "
                           "'Last' is relative to the LAST transaction date in the data."))
    date_from: Optional[str] = Field(None, description="Start date YYYY-MM-DD (or YYYY-MM / YYYY)")
    date_to: Optional[str] = Field(None, description="End date YYYY-MM-DD (or YYYY-MM / YYYY)")
    counterparty: Optional[str] = Field(
        None, description="Company / merchant / person name (partial, case-insensitive). Use 'A|B' for several names.")
    text_contains: Optional[str] = Field(None, description="Free text to look for inside the transaction narration")
    channel: Optional[str] = Field(None, description="UPI, NEFT, RTGS, IMPS, ATM, POS_CARD, CHEQUE, CASH_DEPOSIT, AUTO_DEBIT, CHARGES, INTEREST")
    category: Optional[str] = Field(None, description="Spend category, e.g. 'Food & Dining', 'Shopping', 'Bank Charges'")
    min_amount: Optional[float] = Field(None, description="Only transactions >= this amount (INR)")
    max_amount: Optional[float] = Field(None, description="Only transactions <= this amount (INR)")
    account_last4: Optional[str] = Field(None, description="Last 4 digits of the account when several accounts exist")
    group_by: Optional[Literal["counterparty", "category", "channel", "month", "year", "weekday", "account"]] = Field(
        None, description="Required when operation=group_by")
    top_n: Optional[int] = Field(None, description="Rows to return (1-25). max/min default 1, list default 10")
    sort_by: Optional[Literal["latest", "oldest", "largest", "smallest"]] = Field(None, description="Only for operation=list")


class TransactionAnalyticsTool(BaseTool):
    name: str = "transaction_analytics"
    description: str = "Exact analytics over the user's bank statement (max/min amount, totals, counts, company-wise spend, balances...)."
    args_schema: Type[BaseModel] = TxnArgs
    ctx: Any = None

    def _run(self, **kwargs) -> str:
        store = self.ctx.store
        if store is None:
            return "NO_TRANSACTION_DATA: no bank statement is loaded. Ask the user to attach a CSV/XLSX statement."
        try:
            q = TxnQuery.from_dict({k: v for k, v in kwargs.items() if v is not None})
            result = store.run(q)
        except Exception as e:  # return the error so the agent can self-correct
            return f"QUERY_ERROR: {e}"
        return _finish(self.ctx, f"transaction_analytics:{q.operation}", result)


def make_transaction_tool(ctx: SessionContext) -> TransactionAnalyticsTool:
    desc = TransactionAnalyticsTool.model_fields["description"].default
    if ctx.store is not None:
        desc += (f" Data loaded: {ctx.store.describe()} Channels: {', '.join(ctx.store.channels())}. "
                 f"Categories: {', '.join(ctx.store.categories())}. Amounts are in INR. Account numbers are masked.")
    return TransactionAnalyticsTool(ctx=ctx, description=desc)


# --------------------------------------------------------------------------- #
# 2. Policy / charges (official SBI documents)  and 3. user-uploaded documents
# --------------------------------------------------------------------------- #
class SearchArgs(_NullTolerant):
    query: str = Field(..., description="Self-contained, keyword-rich search query (include product names, years, units)")
    document: Optional[str] = Field(None, description="Optional: restrict to one document (part of its file name)")


def _format_hits(ctx: SessionContext, hits) -> str:
    if not hits:
        return "NO_RELEVANT_CONTEXT: nothing relevant was found in the indexed documents."
    blocks = []
    for i, h in enumerate(hits, 1):
        ref = f"{h.source}, p.{h.page}" if h.page else h.source
        if ref not in ctx.sources_used:
            ctx.sources_used.append(ref)
        blocks.append(f"[{i}] Source: {h.source} | Page: {h.page} | Type: {h.kind}\n{h.text}")
    return "\n\n".join(blocks)


class PolicySearchTool(BaseTool):
    name: str = "policy_knowledge_search"
    description: str = ("Search the official SBI documents (service charges, ATM/ADWM charges, safe custody, advances charges, "
                        "business-correspondent charges, privacy policy, public notices, annexures). Returns passages with source and page.")
    args_schema: Type[BaseModel] = SearchArgs
    ctx: Any = None

    def _run(self, query: str, document: Optional[str] = None) -> str:
        source = None
        if document:
            source, scope = self.ctx.kb.resolve_name(document, self.ctx.session_id)
            if scope != "global":
                source = None
        hits = self.ctx.kb.search(query, scope="global", source=source)
        return _finish(self.ctx, "policy_knowledge_search", _format_hits(self.ctx, hits))


class UploadedDocSearchTool(BaseTool):
    name: str = "uploaded_document_search"
    description: str = "Search the documents the user attached in this chat. Returns passages with file name and page."
    args_schema: Type[BaseModel] = SearchArgs
    ctx: Any = None

    def _run(self, query: str, document: Optional[str] = None) -> str:
        if not self.ctx.uploaded_docs:
            return "NO_UPLOADED_DOCUMENTS: the user has not attached any document in this chat."
        source = None
        if document:
            source, scope = self.ctx.kb.resolve_name(document, self.ctx.session_id)
            if scope != "session":
                source = None
        hits = self.ctx.kb.search(query, sid=self.ctx.session_id, scope="session", source=source)
        return _finish(self.ctx, "uploaded_document_search", _format_hits(self.ctx, hits))


class ReadDocArgs(_NullTolerant):
    document: Optional[str] = Field(None, description="Document file name (or part of it). Leave empty to list available documents.")
    page_from: Optional[int] = Field(1, description="First page to read")
    page_to: Optional[int] = Field(None, description="Last page to read (default: to the end, capped ~12k characters)")


class ReadDocumentTool(BaseTool):
    name: str = "read_document"
    description: str = ("Read the full text of one document (official SBI or user-uploaded) page by page - use it to summarise a "
                        "whole circular/notice/policy. Call with no document name to list all available documents.")
    args_schema: Type[BaseModel] = ReadDocArgs
    ctx: Any = None

    def _run(self, document: Optional[str] = None, page_from: Optional[int] = 1, page_to: Optional[int] = None) -> str:
        docs = self.ctx.kb.list_documents(self.ctx.session_id)
        listing = ("Official: " + "; ".join(docs["official"]) + "\nUploaded: " + ("; ".join(docs["uploaded"]) or "none"))
        if not document:
            return _finish(self.ctx, "read_document:list", listing)
        name, scope = self.ctx.kb.resolve_name(document, self.ctx.session_id)
        if not name:
            return _finish(self.ctx, "read_document:miss", f"Document '{document}' not found.\n{listing}")
        text, total = self.ctx.kb.read_document(name, scope, self.ctx.session_id, page_from or 1, page_to)
        ref = f"{name}"
        if ref not in self.ctx.sources_used:
            self.ctx.sources_used.append(ref)
        return _finish(self.ctx, "read_document", f"Document: {name} ({total} pages)\n{text}")
