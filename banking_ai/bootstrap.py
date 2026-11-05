"""One-time start-up work shared by the UI, the CLI chat and the ingest script."""
from __future__ import annotations

import time
from typing import Callable

from config import settings

from .session import Resources


def load_resources(progress: Callable[[str], None] = print, force_reindex: bool = False) -> Resources:
    from .rag import KnowledgeBase
    from .transactions import TransactionStore

    t0 = time.time()
    progress("⏳ Loading knowledge base (first run downloads the embedding model and indexes your PDFs)...")
    kb = KnowledgeBase(settings)
    stats = kb.sync_folder(settings.pdf_dir, progress, force=force_reindex)
    n_docs = len(kb.global_index.sources())
    progress(f"📚 {n_docs} document(s) indexed, {kb.global_index.count():,} passages "
             f"(new: {len(stats['added'])}, unchanged: {len(stats['unchanged'])}, failed: {len(stats['failed'])})")

    progress("⏳ Loading transactions (first parse of a large Excel file can take ~30-60 s; cached afterwards)...")
    store = TransactionStore.from_folder(settings.transactions_dir, settings.cache_dir)
    progress(f"📊 {store.describe()}" if store else "📊 No statement found in data/transactions/ (users can attach one in chat).")
    progress(f"✅ Ready in {time.time() - t0:.1f}s")
    return Resources(kb=kb, store=store)
