"""Multi-agent orchestration with CrewAI.

Process choice (see README for the full reasoning)
--------------------------------------------------
* A *cheap router* decides the intent first (regex fast-path, LLM router only when ambiguous).
* Then a **small, intent-specific SEQUENTIAL crew** is assembled:
      TRANSACTION -> [Transaction Analyst]
      POLICY      -> [Policy & Charges Expert]
      DOCUMENT    -> [Document Analyst]
      HYBRID      -> [Transaction Analyst || Policy Expert (parallel async tasks)] -> [Response Composer]
  A *hierarchical* crew makes a manager LLM plan + delegate + review on EVERY question
  (2-4 extra LLM calls, higher variance). It is available via CREW_PROCESS=hierarchical
  but is not the default.
* All safety work (PII masking, injection checks, disclaimers) is deterministic code in
  guardrails.py and wraps the crew - it does not depend on an agent behaving.
"""
from __future__ import annotations

import datetime as dt
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from config import settings

from .guardrails import POLICY_DISCLAIMER, audit, mask_pii, sanitize_output
from .routing import OFFTOPIC_REPLY, SMALLTALK_REPLY, heuristic_intent, inherit_intent
from .session import SessionContext
from .tools import (PolicySearchTool, ReadDocumentTool, UploadedDocSearchTool, make_transaction_tool)

Emit = Callable[[str], None]

def _safe(text: str) -> str:
    """CrewAI interpolates {placeholders}; neutralise any braces coming from users/documents."""
    return text.replace("{", "(").replace("}", ")")


@dataclass
class AnswerResult:
    text: str
    intent: str
    sources: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    elapsed: float = 0.0


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class BankingOrchestrator:
    def __init__(self, ctx: SessionContext):
        self.ctx = ctx
        self._llm = None

    # ---- LLM ----
    @property
    def llm(self):
        if self._llm is None:
            from crewai import LLM

            kw = dict(model=settings.llm_model, temperature=settings.llm_temperature, max_tokens=settings.llm_max_tokens)
            if settings.llm_base_url:
                kw["base_url"] = settings.llm_base_url
            self._llm = LLM(**kw)
        return self._llm

    # ---- agents ----
    def _agent(self, role: str, goal: str, backstory: str, tools=None, delegation: bool = False):
        from crewai import Agent

        return Agent(role=role, goal=goal, backstory=backstory, tools=tools or [], llm=self.llm,
                     allow_delegation=delegation, verbose=False, max_iter=settings.agent_max_iter)

    def _txn_agent(self):
        return self._agent(
            "Senior Transaction Analyst",
            "Give exact, verifiable answers about the customer's bank transactions using only the analytics tool.",
            "You are a meticulous retail-banking analyst. You never guess numbers: every figure comes from the "
            "transaction_analytics tool. You always state the period and filters you used, and you never reveal "
            "or reconstruct masked account numbers.",
            [make_transaction_tool(self.ctx)])

    def _policy_agent(self):
        return self._agent(
            "SBI Policy & Charges Expert",
            "Explain SBI service charges, ATM charges, policies and notices accurately, with citations.",
            "You are an SBI product-and-compliance specialist. You answer strictly from retrieved SBI documents, "
            "prefer the most recent effective date when documents differ, and say so plainly when the documents "
            "do not contain the answer.",
            [PolicySearchTool(ctx=self.ctx), ReadDocumentTool(ctx=self.ctx)])

    def _doc_agent(self):
        return self._agent(
            "Document Analyst",
            "Answer questions about documents the customer attached, accurately and with page references.",
            "You read the customer's own documents carefully, quote figures exactly and never add facts that are not "
            "in the document. You may consult official SBI documents when the user asks to compare.",
            [UploadedDocSearchTool(ctx=self.ctx), ReadDocumentTool(ctx=self.ctx), PolicySearchTool(ctx=self.ctx)])

    # ---- task text ----
    def _header(self, question: str) -> str:
        prev = ", ".join(self.ctx.last_sources) or "none"
        return (f"Today's date: {dt.date.today():%d %b %Y}\n"
                f"Conversation so far (sensitive data already masked):\n{_safe(self.ctx.history_text())}\n"
                f"Documents used for the previous answer: {_safe(prev)}\n\n"
                f"CURRENT USER QUESTION: {_safe(question)}\n"
                "FOLLOW-UPS: the question may refer to the conversation ('they', 'it', 'that', 'why did it say...', "
                "'and the minimum?'). First work out what it refers to from the conversation above and keep the same "
                "topic, document and filters unless the user changes them. Make any search query self-contained "
                "(replace pronouns with the real subject).\n")

    def _txn_task_text(self, q: str) -> str:
        return (
            "Answer the user's question about THEIR OWN bank transactions.\n" + self._header(q) + """
RULES
1. Call the `transaction_analytics` tool for every number you report. Never estimate or compute from memory.
2. Map the question to arguments: direction=debit for spent/paid/withdrawn, credit for received/deposited/salary;
   'highest/lowest' -> operation max/min; totals/counts/averages -> sum/count/average;
   'top companies/merchants/payees' -> operation group_by with group_by=counterparty;
   'monthly/yearly trend' -> group_by month/year; overall overview -> profile; balances -> balance.
   Relative periods ('last month', 'this year') go in `period`; explicit dates in date_from/date_to as YYYY-MM-DD.
3. If the tool reports no match and suggests names, retry once with the closest name before answering.
4. Several calls are fine when needed (e.g. debits and credits separately).
5. State the period/filters you applied. Keep the ₹ formatting exactly as the tool returns it.
6. Account numbers are masked - never try to reveal them. Give facts only: no investment, tax or legal advice.
7. Follow-ups ('and the minimum?', 'what about Amazon?'): reuse the period, direction and company from the previous
   answer unless the user changes them.
8. Be concise: one-sentence answer first, then a compact table if it helps.""")

    def _policy_task_text(self, q: str) -> str:
        docs = ", ".join(self.ctx.kb.list_documents(self.ctx.session_id)["official"]) or "(none)"
        return (
            "Answer the user's question about SBI charges, policies, circulars or notices.\n" + self._header(q) + f"""
Official documents available: {docs}

RULES
1. First call `policy_knowledge_search` with a keyword-rich, self-contained query (up to 3 calls with different wording,
   or set `document`). For a follow-up about the previous answer, set `document` to the document it used.
   To summarise a whole circular/notice/policy use `read_document`.
2. Answer ONLY from the retrieved text. If the tool returns NO_RELEVANT_CONTEXT, say the loaded SBI documents do not
   cover it and suggest the branch or sbi.co.in - do not guess.
3. If documents differ (e.g. 'Service Charges as on 30.09.2024' vs an ATM revision effective 1 Dec 2025), prefer the
   most recent effective date and mention it.
4. Quote numbers, slabs and percentages exactly; show charge schedules as a markdown table; mention GST if stated.
5. End with sources like (Source: <document>, p.<page>) - only documents that were actually retrieved. Never cite
   "the list of documents" or a source you did not retrieve.""")

    def _doc_task_text(self, q: str) -> str:
        docs = ", ".join(self.ctx.uploaded_docs) or "(none)"
        return (
            "Answer the user's question about the document(s) they attached in this chat.\n" + self._header(q) + f"""
Attached documents: {docs}

RULES
1. FIRST search the attached documents with `uploaded_document_search` (use `read_document` with the file name for summaries,
   "what is in this file" or whole-document questions - read page 1 up to the last page, in several calls if truncated).
2. If the attached documents do not answer it, ALSO try `policy_knowledge_search` (official SBI documents) and say clearly
   which source the answer came from.
3. Answer only from retrieved text; if neither has it, say so. Quote figures exactly.
4. Cite only real retrieved sources, like (Source: <file name>, p.<page>). Never cite a list of documents.
5. Do not reveal full account/card/phone numbers if present - show them masked.""")

    # ---- routing ----
    def route(self, question: str, emit: Emit) -> str:
        has_up = bool(self.ctx.uploaded_docs)
        intent = heuristic_intent(question, has_up, bool(self.ctx.history))
        if intent:
            emit(f"🧭 Router: {intent}")
            return intent
        intent = inherit_intent(question, self.ctx.last_intent, bool(self.ctx.history))
        if intent:
            emit(f"🧭 Router: follow-up -> {intent}")
            return intent
        from crewai import Crew, Process, Task

        router = self._agent(
            "Banking Query Router",
            "Classify each customer message into exactly one intent.",
            "You are a precise dispatcher for a banking assistant. You answer with a single word.")
        task = Task(
            description=(
                "Classify the CURRENT message into ONE intent word:\n"
                "TRANSACTION = about the user's own transactions/balances/spending\n"
                "POLICY = about SBI charges, fees, rules, policies, notices\n"
                "DOCUMENT = about a document the user attached\n"
                "HYBRID = needs BOTH the user's transactions AND SBI charge/policy information\n"
                "SMALLTALK = greeting/thanks\nOFFTOPIC = unrelated to banking\n\n"
                "Use DOCUMENT only if the user has attached documents; questions about the official SBI documents are POLICY.\n"
                f"Attached documents: {', '.join(self.ctx.uploaded_docs) or 'none'}\n"
                f"Official SBI documents: {', '.join(self.ctx.kb.list_documents(self.ctx.session_id)['official']) or 'none'}\n"
                f"Transaction data loaded: {'yes' if self.ctx.store else 'no'}\n"
                f"Intent of the previous turn: {self.ctx.last_intent or 'none'} "
                "(a follow-up message normally keeps the same intent)\n"
                f"Conversation:\n{_safe(self.ctx.history_text())}\n\nCURRENT message: {_safe(question)}"),
            expected_output="One word: TRANSACTION, POLICY, DOCUMENT, HYBRID, SMALLTALK or OFFTOPIC",
            agent=router)
        crew = Crew(agents=[router], tasks=[task], process=Process.sequential, verbose=False)
        out = str(getattr(crew.kickoff(), "raw", "")).upper()
        intent = next((i for i in ("HYBRID", "TRANSACTION", "POLICY", "DOCUMENT", "SMALLTALK", "OFFTOPIC") if i in out), "HYBRID")
        emit(f"🧭 Router (LLM): {intent}")
        return intent

    # ---- execution ----
    def _callbacks(self, emit: Emit):
        def on_step(step):
            tool = getattr(step, "tool", None)
            if tool:
                arg = mask_pii(str(getattr(step, "tool_input", "")))[:160]
                emit(f"🔧 {tool}  {arg}")

        def on_task(out):
            who = getattr(out, "agent", None)
            if who:
                emit(f"✅ {who} finished")

        return on_step, on_task

    def _run_crew(self, intent: str, question: str, emit: Emit) -> str:
        from crewai import Crew, Process, Task

        on_step, on_task = self._callbacks(emit)
        common = dict(verbose=False, memory=False, step_callback=on_step, task_callback=on_task)

        if settings.crew_process == "hierarchical":
            agents = [self._txn_agent(), self._policy_agent()] + ([self._doc_agent()] if self.ctx.uploaded_docs else [])
            task = Task(description="Answer the user's banking question completely and accurately. Delegate to the right "
                                    "specialist(s) and merge their findings.\n" + self._header(question),
                        expected_output="A concise, accurate, well-formatted answer with sources where relevant.")
            crew = Crew(agents=agents, tasks=[task], process=Process.hierarchical, manager_llm=self.llm, **common)
            emit("🧑‍💼 Hierarchical crew: manager agent delegating")
        elif intent == "TRANSACTION":
            a = self._txn_agent()
            t = Task(description=self._txn_task_text(question), agent=a,
                     expected_output="Exact answer grounded in tool output, naming the filters/period used.")
            crew = Crew(agents=[a], tasks=[t], process=Process.sequential, **common)
            emit("📊 Transaction Analyst working...")
        elif intent == "POLICY":
            a = self._policy_agent()
            t = Task(description=self._policy_task_text(question), agent=a,
                     expected_output="Accurate answer from the SBI documents with a source line.")
            crew = Crew(agents=[a], tasks=[t], process=Process.sequential, **common)
            emit("📚 Policy Expert searching SBI documents...")
        elif intent == "DOCUMENT":
            a = self._doc_agent()
            t = Task(description=self._doc_task_text(question), agent=a,
                     expected_output="Accurate answer from the attached document with page references.")
            crew = Crew(agents=[a], tasks=[t], process=Process.sequential, **common)
            emit("📎 Document Analyst reading your attachment...")
        else:  # HYBRID: two specialists in parallel, then a composer
            ta, pa = self._txn_agent(), self._policy_agent()
            composer = self._agent(
                "Banking Response Composer",
                "Merge specialist findings into one clear, correct customer answer.",
                "You are a careful editor. You only use facts present in the specialists' outputs, keep every number "
                "and source citation intact, and keep the reply short and friendly.")
            t1 = Task(description=self._txn_task_text(question), agent=ta, async_execution=True,
                      expected_output="Exact answer grounded in tool output, naming the filters/period used.")
            t2 = Task(description=self._policy_task_text(question), agent=pa, async_execution=True,
                      expected_output="Accurate answer from the SBI documents with a source line.")
            t3 = Task(description="Combine the two specialist answers into ONE reply to the user's question:\n" + self._header(question)
                                  + "\nKeep numbers and (Source: ...) citations exactly. Do not add new facts.",
                      agent=composer, context=[t1, t2],
                      expected_output="One coherent final answer; transaction facts first, then policy facts, then a one-line takeaway.")
            crew = Crew(agents=[ta, pa, composer], tasks=[t1, t2, t3], process=Process.sequential, **common)
            emit("🔀 Transaction Analyst + Policy Expert working in parallel, then Composer...")

        out = crew.kickoff()
        return str(getattr(out, "raw", None) or out)

    # ---- public entry point (blocking; run it in a worker thread from the UI) ----
    def answer(self, question: str, emit: Emit = lambda s: None) -> AnswerResult:
        """`question` must already have passed guardrails.check_input (i.e. be masked)."""
        t0 = time.time()
        self.ctx.tool_log.clear()
        self.ctx.sources_used.clear()
        intent = "UNKNOWN"
        try:
            if self.ctx.kb.refresh_if_changed(settings.pdf_dir, emit):
                emit("📚 New/changed PDFs in data/pdfs were indexed")
            intent = self.route(question, emit)
            if intent == "SMALLTALK":
                text = SMALLTALK_REPLY
            elif intent == "OFFTOPIC":
                text = OFFTOPIC_REPLY
            elif intent == "STATUS":
                text = self.ctx.status_markdown()
            elif intent in ("TRANSACTION", "HYBRID") and self.ctx.store is None:
                text = ("I don't have a bank statement yet. Please **attach your CSV/XLSX statement** with the 📎 button "
                        "(or place it in `data/transactions/` and restart) and ask again.")
            elif intent == "DOCUMENT" and not self.ctx.uploaded_docs and not self.ctx.kb.list_documents()["official"]:
                text = "I don't see an attached document yet - please attach a PDF/DOCX/TXT/XLSX with the 📎 button."
            else:
                if intent == "DOCUMENT" and not self.ctx.uploaded_docs:
                    intent = "POLICY"   # nothing attached -> the question is about the official documents
                    emit("🧭 No attachment in this chat -> searching the official SBI documents")
                text = sanitize_output(self._run_crew(intent, question, emit))
                if intent in ("POLICY", "HYBRID"):
                    text += "\n\n" + POLICY_DISCLAIMER
        except Exception as e:
            msg = str(e)
            if any(k in msg.lower() for k in ("api key", "api_key", "authentication", "unauthorized", "401")):
                text = "⚠️ The AI model credentials look missing or invalid. Please check `LLM_MODEL` and the API key in your `.env` file."
            elif any(k in msg.lower() for k in ("connection", "timeout", "timed out", "unreachable")):
                text = "⚠️ I couldn't reach the AI model just now. Please try again in a moment."
            else:
                text = "⚠️ Something went wrong while preparing your answer. Please rephrase and try again."
            audit(settings.audit_log, self.ctx.session_id, "error", intent=intent, error=msg[:200])
        elapsed = time.time() - t0
        audit(settings.audit_log, self.ctx.session_id, "answer", intent=intent, question=question,
              tools=list(self.ctx.tool_log), sources=list(self.ctx.sources_used), seconds=round(elapsed, 2))
        sources = list(dict.fromkeys(self.ctx.sources_used))
        return AnswerResult(text, intent, sources, list(self.ctx.tool_log), elapsed)
