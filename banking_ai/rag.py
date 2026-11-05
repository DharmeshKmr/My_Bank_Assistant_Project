"""RAG layer.

* Extraction : PyMuPDF text + *table-aware* extraction (charge schedules are tables),
               python-docx, txt/md, and generic spreadsheets (non-statement).
* Chunking   : page-aware, paragraph-friendly; table chunks repeat the header row so a
               single row such as "ATM | Other bank | Rs 21" is still self-explanatory.
* Retrieval  : HYBRID = dense vectors (Chroma, local bge-small embeddings) + BM25, merged
               with Reciprocal Rank Fusion. Hybrid matters for numeric/tabular questions.
* Scopes     : a persistent GLOBAL index (SBI PDFs) and an ephemeral per-chat SESSION index
               (files the user attaches in the chat UI).
* Incremental: SHA-256 manifest -> only new / changed files are (re)embedded.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

DOC_EXT = {".pdf", ".docx", ".txt", ".md"}
TABULAR_EXT = {".csv", ".tsv", ".xlsx", ".xlsm", ".xls"}


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int
    kind: str  # "text" | "table"


@dataclass
class Hit:
    text: str
    source: str
    page: int
    kind: str
    score: float
    similarity: float | None



# --------------------------------------------------------------------------- #
# OCR for scanned / "printed-to-PDF" pages (image-only, no text layer)
# --------------------------------------------------------------------------- #
_RAPID = None
_RAPID_FAILED = False
OCR_HINT = ("This looks like a scanned/image-only file and no OCR engine is available. "
            "Run `pip install rapidocr-onnxruntime` (no other software needed) and try again.")


def _rapid_engine():
    global _RAPID, _RAPID_FAILED
    if _RAPID is None and not _RAPID_FAILED:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID = RapidOCR()
        except Exception:
            _RAPID_FAILED = True
    return _RAPID


def ocr_available() -> bool:
    return _rapid_engine() is not None


def rows_from_ocr(result) -> str:
    """RapidOCR output [[box, text, score], ...] -> text in reading order (words on one visual row are joined)."""
    items = []
    for box, text, *_ in result or []:
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        items.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), str(text).strip()))
    items = [i for i in items if i[3]]
    items.sort(key=lambda i: (i[0], i[2]))
    rows: list[list[tuple]] = []
    for it in items:
        if rows and abs(it[0] - rows[-1][0][0]) <= 0.6 * max(it[1], rows[-1][0][1], 1):
            rows[-1].append(it)
        else:
            rows.append([it])
    return "\n".join(" ".join(i[3] for i in sorted(r, key=lambda i: i[2])) for r in rows)


def ocr_page(page) -> str:
    """Try PyMuPDF+Tesseract first (if installed), then the bundled RapidOCR engine."""
    try:
        tp = page.get_textpage_ocr(language="eng", dpi=200, full=True)
        t = page.get_text("text", textpage=tp).strip()
        if len(t) >= 20:
            return t
    except Exception:
        pass
    eng = _rapid_engine()
    if eng is None:
        return ""
    try:
        pix = page.get_pixmap(dpi=200, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        result, _ = eng(img)
        return rows_from_ocr(result)
    except Exception:
        return ""

# --------------------------------------------------------------------------- #
# Extraction -> list of (page, kind, payload)   payload: str for text, list[list[str]] for table
# --------------------------------------------------------------------------- #
def _clean_cell(c) -> str:
    return re.sub(r"\s+", " ", str(c or "")).strip()


def extract_pdf(path: Path) -> list[tuple[int, str, object]]:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24.3
    except ImportError:  # pragma: no cover
        import fitz

    out: list[tuple[int, str, object]] = []
    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            tables: list[list[list[str]]] = []
            boxes = []
            try:
                for t in page.find_tables().tables:
                    rows = [[_clean_cell(c) for c in r] for r in t.extract()]
                    rows = [r for r in rows if any(r)]
                    if len(rows) >= 1 and max(len(r) for r in rows) >= 2:
                        tables.append(rows)
                        boxes.append(fitz.Rect(t.bbox))
            except Exception:
                pass  # find_tables unavailable / failed -> plain text only

            parts = []
            for b in page.get_text("blocks", sort=True):
                if b[6] != 0:  # skip image blocks
                    continue
                r = fitz.Rect(b[:4])
                inside_table = False
                for bb in boxes:
                    if r.intersects(bb):
                        ir = r & bb
                        if ir.get_area() > 0.5 * max(r.get_area(), 1e-6):
                            inside_table = True
                            break
                if not inside_table:
                    parts.append(b[4].strip())
            text = "\n".join(p for p in parts if p)

            if len(text) < 20 and not tables:  # image-only page -> OCR
                text = ocr_page(page)
            if text:
                out.append((pno, "text", text))
            for rows in tables:
                out.append((pno, "table", rows))
    return out


def extract_docx(path: Path) -> list[tuple[int, str, object]]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = Document(str(path))
    out: list[tuple[int, str, object]] = []
    buf: list[str] = []
    for child in d.element.body.iterchildren():
        if child.tag.endswith("}p"):
            t = Paragraph(child, d).text.strip()
            if t:
                buf.append(t)
        elif child.tag.endswith("}tbl"):
            if buf:
                out.append((1, "text", "\n".join(buf)))
                buf = []
            rows = [[_clean_cell(c.text) for c in r.cells] for r in Table(child, d).rows]
            rows = [r for r in rows if any(r)]
            if rows:
                out.append((1, "table", rows))
    if buf:
        out.append((1, "text", "\n".join(buf)))
    return out


def extract_text_file(path: Path) -> list[tuple[int, str, object]]:
    t = path.read_text(encoding="utf-8", errors="replace").strip()
    return [(1, "text", t)] if t else []


def extract_tabular(path: Path, max_rows: int = 20000) -> list[tuple[int, str, object]]:
    import pandas as pd

    if path.suffix.lower() in {".csv", ".tsv"}:
        sheets = {"data": pd.read_csv(path, dtype=str, sep="\t" if path.suffix.lower() == ".tsv" else ",",
                                      keep_default_na=False, on_bad_lines="skip", nrows=max_rows)}
    else:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str, nrows=max_rows)
    out: list[tuple[int, str, object]] = []
    for i, (_, df) in enumerate(sheets.items(), start=1):
        df = df.fillna("")
        rows = [[_clean_cell(c) for c in df.columns]] + [[_clean_cell(c) for c in r] for r in df.values.tolist()]
        out.append((i, "table", rows))
    return out


def extract_any(path: Path) -> list[tuple[int, str, object]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    if ext in {".txt", ".md"}:
        return extract_text_file(path)
    if ext in TABULAR_EXT:
        return extract_tabular(path)
    raise ValueError(f"Unsupported file type: {ext}")


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        while len(line) > size:  # hard-split monster lines
            units.append(line[:size])
            line = line[size - overlap:]
        if line:
            units.append(line)
    chunks, cur, n = [], [], 0
    for u in units:
        if n + len(u) + 1 > size and cur:
            chunks.append("\n".join(cur))
            keep, k = [], 0
            for x in reversed(cur):
                if k >= overlap:
                    break
                keep.insert(0, x)
                k += len(x) + 1
            cur, n = keep, k
        cur.append(u)
        n += len(u) + 1
    if cur:
        tail = "\n".join(cur)
        if not chunks or tail != chunks[-1]:
            chunks.append(tail)
    return chunks


def _row_md(row: list[str]) -> str:
    return "| " + " | ".join(row) + " |"


def chunk_table(rows: list[list[str]], max_rows: int = 12, max_chars: int = 1800) -> list[str]:
    header, body = rows[0], rows[1:]
    if not body:
        return [_row_md(header)]
    chunks, cur, n = [], [], 0
    for r in body:
        line = _row_md(r)
        if cur and (len(cur) >= max_rows or n + len(line) > max_chars):
            chunks.append(_row_md(header) + "\n" + "\n".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += len(line)
    if cur:
        chunks.append(_row_md(header) + "\n" + "\n".join(cur))
    return chunks


def doc_title(name: str) -> str:
    return re.sub(r"[_\-]+", " ", Path(name).stem).strip()


def build_chunks(source: str, pages: list[tuple[int, str, object]], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pno, kind, payload in pages:
        pieces = split_text(payload, size, overlap) if kind == "text" else chunk_table(payload)
        for j, piece in enumerate(pieces):
            cid = hashlib.md5(f"{source}|{pno}|{kind}|{j}|{piece[:60]}".encode()).hexdigest()[:20]
            chunks.append(Chunk(cid, piece, source, pno, kind))
    return chunks


# --------------------------------------------------------------------------- #
# Embeddings (local = private)
# --------------------------------------------------------------------------- #
class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                                show_progress_bar=False))

    def encode_query(self, q: str) -> np.ndarray:
        if "bge" in self.model_name.lower() and "en" in self.model_name.lower():
            q = "Represent this sentence for searching relevant passages: " + q
        with self._lock:
            return np.asarray(self.model.encode([q], normalize_embeddings=True, show_progress_bar=False))[0]


# --------------------------------------------------------------------------- #
# One searchable index = Chroma collection + in-memory BM25
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _tok(s: str) -> list[str]:
    return _TOKEN.findall(s.lower())


class VectorIndex:
    def __init__(self, client, name: str, embedder: Embedder):
        self.col = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        self.embedder = embedder
        self._bm25 = None
        self._snapshot: dict | None = None
        self._lock = threading.Lock()

    def count(self) -> int:
        return self.col.count()

    def add(self, chunks: list[Chunk], progress: Callable[[str], None] | None = None, batch: int = 48) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            embs = self.embedder.encode_docs([f"{doc_title(c.source)}\n{c.text}" for c in part])
            self.col.upsert(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                embeddings=embs.tolist(),
                metadatas=[{"source": c.source, "page": c.page, "kind": c.kind} for c in part],
            )
            if progress:
                progress(f"   embedded {min(i + batch, len(chunks))}/{len(chunks)} chunks")
        self._bm25 = None

    def delete_source(self, source: str) -> None:
        self.col.delete(where={"source": source})
        self._bm25 = None

    def sources(self) -> dict[str, int]:
        if self.count() == 0:
            return {}
        metas = self.col.get(include=["metadatas"])["metadatas"]
        out: dict[str, int] = {}
        for m in metas:
            out[m["source"]] = out.get(m["source"], 0) + 1
        return out

    def _ensure_bm25(self):
        with self._lock:
            if self._bm25 is not None:
                return
            from rank_bm25 import BM25Okapi

            data = self.col.get(include=["documents", "metadatas"])
            docs = data["documents"] or []
            self._snapshot = {"ids": data["ids"], "docs": docs, "metas": data["metadatas"]}
            self._bm25 = BM25Okapi([_tok(d) for d in docs]) if docs else None

    def search(self, query: str, k: int = 6, source: str | None = None, min_similarity: float = 0.35,
               pool: int = 20) -> list[Hit]:
        n = self.count()
        if n == 0:
            return []
        # ---- dense ----
        qe = self.embedder.encode_query(query)
        res = self.col.query(query_embeddings=[qe.tolist()], n_results=min(pool, n),
                             where={"source": source} if source else None,
                             include=["documents", "metadatas", "distances"])
        dense = {cid: (doc, meta, 1.0 - dist) for cid, doc, meta, dist in
                 zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])}
        # ---- sparse ----
        self._ensure_bm25()
        sparse: dict[str, tuple[str, dict, float]] = {}
        if self._bm25 is not None:
            scores = self._bm25.get_scores(_tok(query))
            order = np.argsort(-scores)[: pool * 3]
            for idx in order:
                if scores[idx] <= 0:
                    break
                meta = self._snapshot["metas"][idx]
                if source and meta["source"] != source:
                    continue
                sparse[self._snapshot["ids"][idx]] = (self._snapshot["docs"][idx], meta, float(scores[idx]))
                if len(sparse) >= pool:
                    break
        # ---- reciprocal rank fusion ----
        rrf: dict[str, float] = {}
        for rank, cid in enumerate(dense):
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + rank)
        for rank, cid in enumerate(sparse):
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + rank)
        hits: list[Hit] = []
        for cid, sc in sorted(rrf.items(), key=lambda kv: -kv[1])[:k]:
            doc, meta, _ = dense.get(cid) or sparse[cid]
            sim = dense[cid][2] if cid in dense else None
            hits.append(Hit(doc, meta["source"], int(meta.get("page", 0)), meta.get("kind", "text"), sc, sim))
        # relevance gate: if nothing is even loosely similar, say so rather than guess
        if not any((h.similarity or 0) >= min_similarity for h in hits):
            return []
        return hits


# --------------------------------------------------------------------------- #
# Knowledge base (global + per-session)
# --------------------------------------------------------------------------- #
class KnowledgeBase:
    def __init__(self, cfg):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.cfg = cfg
        cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
        cfg.texts_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(cfg.chroma_dir),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        self.embedder = Embedder(cfg.embed_model)
        self.global_index = VectorIndex(self.client, "sbi_documents", self.embedder)
        self._sync_lock = threading.RLock()
        self._sig = None
        self._session_idx: dict[str, VectorIndex] = {}
        self._session_pages: dict[str, dict[str, list[tuple[int, str]]]] = {}

    # ---------- helpers ----------
    @staticmethod
    def _sha(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    def _page_texts(self, pages) -> list[tuple[int, str]]:
        out = []
        for pno, kind, payload in pages:
            out.append((pno, payload if kind == "text" else "\n".join(_row_md(r) for r in payload)))
        return out

    def _text_file(self, name: str) -> Path:
        return self.cfg.texts_dir / (re.sub(r"[^\w.\-]", "_", name) + ".json")

    # ---------- global (persistent) ----------
    @staticmethod
    def folder_signature(folder: Path) -> tuple:
        if not folder.exists():
            return ()
        return tuple(sorted((p.name, p.stat().st_size, int(p.stat().st_mtime))
                            for p in folder.iterdir() if p.suffix.lower() in DOC_EXT and not p.name.startswith("~")))

    def refresh_if_changed(self, folder: Path, progress: Callable[[str], None] = print) -> bool:
        """Cheap check (file names/sizes/mtimes). Re-indexes only if PDFs were added/changed/removed."""
        with self._sync_lock:
            sig = self.folder_signature(folder)
            if sig == getattr(self, "_sig", None):
                return False
            self.sync_folder(folder, progress)
            return True

    def sync_folder(self, folder: Path, progress: Callable[[str], None] = print, force: bool = False) -> dict:
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path = self.cfg.manifest_path
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() and not force else {}
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in DOC_EXT and not p.name.startswith("~"))
        present = {p.name for p in files}
        stats = {"added": [], "unchanged": [], "removed": [], "failed": []}

        for gone in set(manifest) - present:
            self.global_index.delete_source(gone)
            self._text_file(gone).unlink(missing_ok=True)
            manifest.pop(gone)
            stats["removed"].append(gone)

        for p in files:
            sha = self._sha(p)
            if manifest.get(p.name, {}).get("sha") == sha:
                stats["unchanged"].append(p.name)
                continue
            progress(f"📄 Indexing {p.name} ...")
            try:
                pages = extract_any(p)
                chunks = build_chunks(p.name, pages, self.cfg.chunk_size, self.cfg.chunk_overlap)
                if not chunks:
                    progress(f"   ⚠️  no extractable text in {p.name}. " + OCR_HINT)
                    stats["failed"].append(p.name)
                    continue
                self.global_index.delete_source(p.name)
                self.global_index.add(chunks, progress)
                self._text_file(p.name).write_text(json.dumps(self._page_texts(pages)), encoding="utf-8")
                manifest[p.name] = {"sha": sha, "chunks": len(chunks), "pages": len({c.page for c in chunks})}
                stats["added"].append(p.name)
            except Exception as e:  # keep going with the other files
                progress(f"   ❌ {p.name}: {e}")
                stats["failed"].append(p.name)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        self._sig = self.folder_signature(folder)
        return stats

    # ---------- session (ephemeral) ----------
    def _session(self, sid: str) -> VectorIndex:
        if sid not in self._session_idx:
            self._session_idx[sid] = VectorIndex(self.client, f"session_{re.sub(r'[^A-Za-z0-9]', '', sid)[:40]}",
                                                 self.embedder)
            self._session_pages[sid] = {}
        return self._session_idx[sid]

    def add_session_file(self, sid: str, path: Path, display_name: str) -> int:
        pages = extract_any(path)
        chunks = build_chunks(display_name, pages, self.cfg.chunk_size, self.cfg.chunk_overlap)
        if not chunks:
            raise ValueError("no readable text found. " + (OCR_HINT if not ocr_available() else
                                                           "OCR ran but found no text on the pages."))
        idx = self._session(sid)
        idx.delete_source(display_name)
        idx.add(chunks)
        self._session_pages[sid][display_name] = self._page_texts(pages)
        return len(chunks)

    def drop_session(self, sid: str) -> None:
        idx = self._session_idx.pop(sid, None)
        self._session_pages.pop(sid, None)
        if idx is not None:
            try:
                self.client.delete_collection(idx.col.name)
            except Exception:
                pass

    def session_docs(self, sid: str) -> list[str]:
        return list(self._session_pages.get(sid, {}))

    # ---------- search / read ----------
    def search(self, query: str, sid: str | None = None, scope: str = "global", source: str | None = None,
               k: int | None = None) -> list[Hit]:
        k = k or self.cfg.top_k
        idx = self.global_index if scope == "global" else (self._session_idx.get(sid or ""))
        if idx is None:
            return []
        return idx.search(query, k=k, source=source, min_similarity=self.cfg.min_similarity)

    def list_documents(self, sid: str | None = None) -> dict[str, list[str]]:
        return {"official": sorted(self.global_index.sources()), "uploaded": self.session_docs(sid or "")}

    def resolve_name(self, hint: str, sid: str | None = None) -> tuple[str | None, str]:
        """Fuzzy-match a document name. Returns (name, scope)."""
        names = [(n, "global") for n in self.global_index.sources()] + [(n, "session") for n in self.session_docs(sid or "")]
        h = hint.lower().strip()
        for n, sc in names:
            if h == n.lower() or h == Path(n).stem.lower():
                return n, sc
        toks = set(_tok(h))
        best, best_score = None, 0.0
        for n, sc in names:
            nt = set(_tok(n))
            score = len(toks & nt) / max(len(toks), 1)
            if h in n.lower():
                score += 1
            if score > best_score:
                best, best_score = (n, sc), score
        return (best[0], best[1]) if best and best_score >= 0.5 else (None, "")

    def read_document(self, name: str, scope: str, sid: str | None = None, page_from: int = 1,
                      page_to: int | None = None, max_chars: int = 12000) -> tuple[str, int]:
        if scope == "global":
            f = self._text_file(name)
            pages = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        else:
            pages = self._session_pages.get(sid or "", {}).get(name, [])
        total_pages = max((p for p, _ in pages), default=0)
        page_to = page_to or total_pages
        out, n = [], 0
        for pno, txt in pages:
            if pno < page_from or pno > page_to:
                continue
            block = f"--- page {pno} ---\n{txt}\n"
            if n + len(block) > max_chars:
                out.append(f"[truncated at page {pno}; request a later page range to continue]")
                break
            out.append(block)
            n += len(block)
        return "\n".join(out), total_pages
