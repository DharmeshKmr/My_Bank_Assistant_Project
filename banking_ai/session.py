"""Per-chat session state (one instance per browser tab / conversation)."""
from __future__ import annotations

import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from config import settings

from .guardrails import mask_pii
from .rag import DOC_EXT, TABULAR_EXT, KnowledgeBase
from .transactions import NotAStatementError, TransactionStore, inr


@dataclass
class Resources:
    """Process-wide, read-only-ish resources shared by every chat session."""
    kb: KnowledgeBase
    store: TransactionStore | None


@dataclass
class SessionContext:
    resources: Resources
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    store: TransactionStore | None = None          # may be replaced by an uploaded statement
    uploaded_docs: list[str] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)   # (role, masked text)
    last_intent: str | None = None                 # intent of the previous answered turn
    last_sources: list[str] = field(default_factory=list)  # documents used by the previous answer
    tool_log: list[str] = field(default_factory=list)
    sources_used: list[str] = field(default_factory=list)
    show_steps: bool = True

    def __post_init__(self):
        if self.store is None:
            self.store = self.resources.store

    @property
    def kb(self) -> KnowledgeBase:
        return self.resources.kb

    # ---- history (always masked) ----
    def remember(self, role: str, text: str, intent: str | None = None, sources: list[str] | None = None) -> None:
        limit = 600 if role == "user" else 2000   # answers must stay long enough to be asked about
        self.history.append((role, mask_pii(text)[:limit]))
        self.history = self.history[-2 * settings.max_history_turns:]
        if role == "assistant":
            if intent in ("TRANSACTION", "POLICY", "DOCUMENT", "HYBRID"):
                self.last_intent = intent
            self.last_sources = list(sources or [])

    def history_text(self, budget: int = 7000) -> str:
        if not self.history:
            return "(no earlier messages)"
        lines = [f"{'User' if r == 'user' else 'Assistant'}: {t}" for r, t in self.history]
        out, used = [], 0
        for line in reversed(lines):          # newest first, stop when the budget is spent
            if used + len(line) > budget and out:
                break
            out.append(line)
            used += len(line)
        return "\n".join(reversed(out))

    # ---- uploads ----
    def ingest_upload(self, path: str, name: str) -> str:
        """Handle a file attached in chat. Returns a short human-readable status line."""
        p = Path(path)
        ext = Path(name).suffix.lower()
        size_mb = p.stat().st_size / 1e6
        if size_mb > settings.max_upload_mb:
            return f"❌ **{name}** is {size_mb:.1f} MB; the limit is {settings.max_upload_mb} MB."

        # work on a copy that carries the user's original file name
        tmp = Path(tempfile.mkdtemp(prefix="upl_")) / Path(name).name
        shutil.copyfile(p, tmp)
        try:
            if ext in TABULAR_EXT:
                try:
                    store = TransactionStore.from_paths([tmp], settings.cache_dir)
                    self.store = store
                    return (f"✅ **{name}** looks like a bank statement - now using it for transaction questions in "
                            f"this chat. {store.describe()}")
                except NotAStatementError:
                    pass  # fall through: treat as an ordinary document table
            if ext in DOC_EXT | TABULAR_EXT:
                n = self.kb.add_session_file(self.session_id, tmp, name)
                if name not in self.uploaded_docs:
                    self.uploaded_docs.append(name)
                return f"✅ **{name}** read and indexed ({n} passages). Ask me anything about it."
            return f"❌ **{name}**: unsupported file type `{ext}`. Supported: PDF, DOCX, TXT, MD, CSV, XLSX."
        except Exception as e:
            return f"❌ Could not read **{name}**: {mask_pii(str(e))[:200]}"
        finally:
            shutil.rmtree(tmp.parent, ignore_errors=True)

    def status_markdown(self) -> str:
        docs = self.kb.list_documents(self.session_id)
        lines = ["**📊 Transactions**"]
        lines.append(f"- {self.store.describe()}" if self.store else "- none loaded (attach a CSV/XLSX statement)")
        lines.append("\n**📚 SBI documents**")
        lines += [f"- {n}" for n in docs["official"]] or ["- none indexed yet (put PDFs in `data/pdfs/`)"]
        if docs["uploaded"]:
            lines.append("\n**📎 Your uploads (this chat only)**")
            lines += [f"- {n}" for n in docs["uploaded"]]
        return "\n".join(lines)
