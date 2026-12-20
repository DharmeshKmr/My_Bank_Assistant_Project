"""Chainlit chat UI for the banking assistant.

Run from a conda prompt:   chainlit run app.py -w
Then open                  http://localhost:8000

Look & feel lives in public/ (theme.json = colours, custom.css = shapes/animations, logo_*.png).
"""
from __future__ import annotations

import asyncio
import re

import chainlit as cl
from chainlit.config import config as cl_config
from chainlit.input_widget import Slider, Switch

from banking_ai.bootstrap import load_resources
from banking_ai.crew import BankingOrchestrator
from banking_ai.guardrails import audit, check_input
from banking_ai.session import SessionContext
from config import settings

# --------------------------------------------------------------------------- #
# Look & feel (set in code so no hand-edited config.toml is needed)
# --------------------------------------------------------------------------- #
try:
    cl_config.ui.name = "Smart Bank AI Assistant"
    cl_config.ui.description = "Ask about your transactions, SBI charges and your own documents."
    cl_config.ui.default_theme = "dark"
    cl_config.ui.custom_css = "/public/custom.css"
except Exception as exc:  # never let cosmetics stop the app
    print(f"[ui] could not apply UI settings: {exc}")

# Heavy, shared start-up work happens ONCE when the server starts (not on the first user's click).
RESOURCES = load_resources(print)

DEFAULT_WORDS_PER_SEC = 55      # typing speed; users can change it in the settings panel
MAX_STREAM_SECONDS = 6.0        # long answers speed up so they never take longer than this


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _ctx() -> SessionContext:
    return cl.user_session.get("ctx")


async def _stream(text: str) -> None:
    """Show the answer word by word. (CrewAI returns the finished text at once, so this is a presentation effect.)"""
    wps = cl.user_session.get("wps") or DEFAULT_WORDS_PER_SEC
    words = re.findall(r"\S+\s*", text) or [text]
    delay = min(1.0 / wps, MAX_STREAM_SECONDS / len(words))
    msg = cl.Message(content="")
    for w in words:
        await msg.stream_token(w)
        await asyncio.sleep(delay)
    await msg.send()


async def _wait_with_progress(fut, q: asyncio.Queue, step: cl.Step | None):
    while not (fut.done() and q.empty()):
        try:
            line = await asyncio.wait_for(q.get(), timeout=0.2)
        except asyncio.TimeoutError:
            continue
        if step is not None:
            await step.stream_token(line + "\n")
    return await fut


def _chips(intent: str, has_store: bool) -> list[cl.Action]:
    """Quick-action buttons shown under an answer."""
    acts: list[cl.Action] = []
    if intent in ("TRANSACTION", "HYBRID") and has_store:
        acts += [
            cl.Action(name="chart", payload={"kind": "monthly"}, label="📈 Monthly trend"),
            cl.Action(name="chart", payload={"kind": "payees"}, label="🏢 Top payees"),
            cl.Action(name="ask", payload={"q": "What is the largest credit I received and from whom?"},
                      label="💰 Largest credit"),
        ]
    elif intent in ("POLICY", "DOCUMENT"):
        acts += [
            cl.Action(name="ask", payload={"q": "Summarize your previous answer in 3 short bullet points."},
                      label="📝 3-point summary"),
            cl.Action(name="ask", payload={"q": "Show the key figures from your previous answer as a table."},
                      label="📋 As a table"),
        ]
    acts.append(cl.Action(name="download", payload={"go": True}, label="⬇️ Save chat"))
    return acts


# --------------------------------------------------------------------------- #
# Chat lifecycle
# --------------------------------------------------------------------------- #
@cl.set_starters
async def set_starters():
    return [
        cl.Starter(label="📊 Account overview", message="Give me an overview of my account: period, totals, balance and top payees."),
        cl.Starter(label="💸 Highest payment", message="What is the maximum amount I paid and to which company?"),
        cl.Starter(label="🏢 Top 5 companies", message="Which 5 companies did I spend the most money on?"),
        cl.Starter(label="🏧 New ATM charges", message="What are the new ATM transaction charges effective 1 Dec 2025?"),
        cl.Starter(label="🔐 Safe custody fees", message="Summarize the safe custody charges on title deeds for personal segment."),
        cl.Starter(label="📎 What is loaded?", message="What data and documents do you have loaded right now?"),
    ]


@cl.on_chat_start
async def on_chat_start():
    ctx = SessionContext(RESOURCES)
    cl.user_session.set("ctx", ctx)
    cl.user_session.set("bot", BankingOrchestrator(ctx))
    cl.user_session.set("wps", DEFAULT_WORDS_PER_SEC)
    await cl.ChatSettings([
        Switch(id="show_steps", label="Show agent activity while answering", initial=True),
        Slider(id="wps", label="Typing speed (words per second)", initial=DEFAULT_WORDS_PER_SEC,
               min=15, max=150, step=5),
    ]).send()
    audit(settings.audit_log, ctx.session_id, "session_start")


@cl.on_settings_update
async def on_settings_update(s):
    _ctx().show_steps = bool(s.get("show_steps", True))
    cl.user_session.set("wps", float(s.get("wps", DEFAULT_WORDS_PER_SEC)))


@cl.on_chat_end
async def on_chat_end():
    ctx: SessionContext | None = cl.user_session.get("ctx")
    if ctx:
        ctx.kb.drop_session(ctx.session_id)  # uploaded documents never outlive the chat
        audit(settings.audit_log, ctx.session_id, "session_end")


# --------------------------------------------------------------------------- #
# One full turn: guardrails -> crew (in a worker thread) -> streamed answer -> chips
# --------------------------------------------------------------------------- #
async def run_turn(text: str, message: cl.Message | None = None) -> None:
    ctx = _ctx()
    bot: BankingOrchestrator = cl.user_session.get("bot")

    old = cl.user_session.get("chips")            # remove the previous quick-action buttons
    if old is not None:
        try:
            await old.remove()
        except Exception:
            pass
        cl.user_session.set("chips", None)

    # ---- input guardrails ----
    chk = check_input(text, settings.max_question_chars)
    if not chk.ok:
        audit(settings.audit_log, ctx.session_id, "blocked", flags=chk.flags)
        await cl.Message(content=chk.refusal, author="Security").send()
        return
    if message is not None and chk.text != text:  # keep raw sensitive numbers out of the stored conversation
        message.content = chk.text
        await message.update()
    if chk.notice:
        await cl.Message(content=chk.notice, author="Privacy Guard").send()

    # ---- run the crew in a worker thread, stream its progress ----
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[str] = asyncio.Queue()
    emit = lambda s: loop.call_soon_threadsafe(q.put_nowait, s)  # noqa: E731
    fut = loop.run_in_executor(None, bot.answer, chk.text, emit)

    if ctx.show_steps:
        async with cl.Step(name="Agents at work", type="run") as step:
            result = await _wait_with_progress(fut, q, step)
            step.name = f"Agents at work · {result.intent.title()} · {result.elapsed:.1f}s"
    else:
        result = await _wait_with_progress(fut, q, None)

    # ---- deliver ----
    out = result.text
    if result.sources:
        out += "\n\n📚 **Sources:** " + " · ".join(result.sources)
    if result.intent in ("TRANSACTION", "POLICY", "DOCUMENT", "HYBRID"):
        out += f"\n\n*🧭 {result.intent.title()} · ⏱ {result.elapsed:.1f}s*"
    await _stream(out)

    ctx.remember("user", chk.text)
    ctx.remember("assistant", result.text, intent=result.intent, sources=result.sources)

    chips = cl.Message(content="💡 **Quick next steps**", actions=_chips(result.intent, ctx.store is not None))
    await chips.send()
    cl.user_session.set("chips", chips)


@cl.on_message
async def on_message(message: cl.Message):
    ctx = _ctx()

    # ---- attachments (PDF / DOCX / TXT / MD / CSV / XLSX) ----
    files = [e for e in (message.elements or []) if getattr(e, "path", None)]
    for el in files:
        note = cl.Message(content=f"⏳ Reading **{el.name}** ...")
        await note.send()
        note.content = await cl.make_async(ctx.ingest_upload)(el.path, el.name)
        await note.update()
        audit(settings.audit_log, ctx.session_id, "upload", file=el.name)

    text = (message.content or "").strip()
    if not text:
        if files:
            await cl.Message(content="Your file is ready - what would you like to know about it?").send()
        return
    await run_turn(text, message)


# --------------------------------------------------------------------------- #
# Quick-action buttons
# --------------------------------------------------------------------------- #
@cl.action_callback("ask")
async def on_ask(action: cl.Action):
    await action.remove()
    q = (action.payload or {}).get("q", "")
    if q:
        await cl.Message(content=q, author="You", type="user_message").send()
        await run_turn(q)


@cl.action_callback("chart")
async def on_chart(action: cl.Action):
    ctx = _ctx()
    if ctx.store is None:
        await cl.Message(content="I need a bank statement first - attach a CSV/XLSX with the 📎 button.").send()
        return
    kind = (action.payload or {}).get("kind", "monthly")
    try:
        from banking_ai.charts import build_figure

        fig = await cl.make_async(build_figure)(kind, ctx.store)
    except ImportError:
        await cl.Message(content="Charts need plotly: run `pip install plotly` and restart the app.").send()
        return
    await cl.Message(
        content="Built straight from your statement - exact numbers, no AI guessing.",
        elements=[cl.Plotly(name=f"{kind}_chart", figure=fig, display="inline", size="large")],
    ).send()


@cl.action_callback("download")
async def on_download(action: cl.Action):
    ctx = _ctx()
    if not ctx.history:
        await cl.Message(content="There is nothing to save yet - ask me something first.").send()
        return
    body = "# Chat export\n\n" + "\n\n".join(
        f"**{'You' if r == 'user' else 'Assistant'}:** {t}" for r, t in ctx.history)
    await cl.Message(
        content="Here is your chat (sensitive numbers are masked):",
        elements=[cl.File(name="chat.md", content=body.encode("utf-8"), display="inline")],
    ).send()
