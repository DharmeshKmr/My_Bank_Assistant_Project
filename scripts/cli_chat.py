"""Terminal chat - same pipeline as the web UI, handy for quick checks in the conda prompt.

    python scripts/cli_chat.py
    commands:  /attach <path-to-file>   /status   /quit
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from banking_ai.bootstrap import load_resources  # noqa: E402
from banking_ai.crew import BankingOrchestrator  # noqa: E402
from banking_ai.guardrails import check_input  # noqa: E402
from banking_ai.session import SessionContext  # noqa: E402

if __name__ == "__main__":
    ctx = SessionContext(load_resources())
    bot = BankingOrchestrator(ctx)
    print("\nSBI Banking Assistant (terminal). Type /quit to exit.\n")
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in {"/quit", "/exit"}:
            break
        if q == "/status":
            print(ctx.status_markdown()); continue
        if q.startswith("/attach "):
            p = Path(q[8:].strip().strip('"'))
            print(ctx.ingest_upload(str(p), p.name)); continue
        chk = check_input(q)
        if not chk.ok:
            print("bot >", chk.refusal); continue
        if chk.notice:
            print("note>", chk.notice)
        res = bot.answer(chk.text, emit=lambda s: print("   ", s))
        ctx.remember("user", chk.text); ctx.remember("assistant", res.text, intent=res.intent, sources=res.sources)
        print(f"\nbot > {res.text}\n      [{res.intent} | {res.elapsed:.1f}s | sources: {', '.join(res.sources) or '-'}]\n")
