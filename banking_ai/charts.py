"""Charts for the chat UI. The numbers come straight from the statement (no LLM), so they are instant and exact.

`monthly_summary` / `top_payees` return plain DataFrames (easy to test); `build_figure` turns them into Plotly figures.
"""
from __future__ import annotations

import pandas as pd

DEBIT_COLOR = "#E5484D"
CREDIT_COLOR = "#2E9E6A"
ACCENT = "#2F7DE1"
_NOT_PAYEES = {"UNKNOWN", "ATM CASH WITHDRAWAL", "BANK CHARGES", "INTEREST CREDIT", "CASH DEPOSIT"}


def monthly_summary(store, last_n: int = 24) -> pd.DataFrame:
    """One row per month with total debit and credit."""
    g = store.df.groupby(["ym", "direction"])["amount"].sum().unstack(fill_value=0.0)
    for col in ("debit", "credit"):
        if col not in g.columns:
            g[col] = 0.0
    g = g[["debit", "credit"]].sort_index().tail(last_n)
    return g.reset_index().rename(columns={"ym": "month"})


def top_payees(store, n: int = 10) -> pd.DataFrame:
    """The n companies / people that received the most money."""
    d = store.df[(store.df["direction"] == "debit") & (~store.df["counterparty"].isin(_NOT_PAYEES))]
    g = d.groupby("counterparty")["amount"].agg(total="sum", count="count").nlargest(n, "total")
    return g.reset_index()


def build_figure(kind: str, store):
    """kind: 'monthly' | 'payees'. Transparent background so it suits both light and dark themes."""
    import plotly.graph_objects as go

    fig = go.Figure()
    if kind == "monthly":
        m = monthly_summary(store)
        fig.add_bar(x=m["month"], y=m["debit"], name="Money out", marker_color=DEBIT_COLOR)
        fig.add_bar(x=m["month"], y=m["credit"], name="Money in", marker_color=CREDIT_COLOR)
        fig.update_layout(title="Monthly money in vs out (₹)", barmode="group")
    else:
        p = top_payees(store).iloc[::-1]
        fig.add_bar(x=p["total"], y=p["counterparty"], orientation="h", marker_color=ACCENT,
                    text=[f"₹{v:,.0f}" for v in p["total"]], textposition="outside")
        fig.update_layout(title="Top payees by amount paid (₹)")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8a94a6"), margin=dict(l=10, r=10, t=50, b=10), height=420,
        legend=dict(orientation="h", y=1.1, x=0),
    )
    fig.update_xaxes(gridcolor="rgba(128,128,128,.18)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)")
    return fig
