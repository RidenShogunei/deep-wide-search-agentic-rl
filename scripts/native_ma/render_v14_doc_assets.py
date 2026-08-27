#!/usr/bin/env python3
"""Render v14 documentation assets: Sub DSH trajectory + Python SPAWN scheduler."""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_SESSION = (
    ROOT
    / "trajectories/native_ma/train_full_v14_dsh/sessions"
    / "ea1df6b6-cc08-47bb-b9e3-f91712b626b9"
    / "--home-jinxu-deep-wide-search-agentic-rl-trajectories-native_ma-train_full_v14_dsh-sessions-ea1df6b6-cc08-47bb-b9e3-f91712b626b9-ws-sub--"
    / "sub-1deb2ab493d7/session.jsonl.zstd"
)


def _strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<think>.*", "", text, flags=re.S)
    return text.strip()


def _short_json(text: str, limit: int = 120) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs/assets")
    return ap.parse_args()


def _extract_trajectory_cards(session_path: Path) -> list[dict[str, str]]:
    from native_ma.dsh_session_parse import parse_session_zstd

    trace = parse_session_zstd(session_path)
    if trace is None:
        raise SystemExit(f"failed to parse {session_path}")

    cards: list[dict[str, str]] = [
        {
            "role": "meta",
            "title": "DSH Sub session",
            "body": (
                f"episode ea1df6b6… · qid=602 · {trace.session_id}\n"
                f"EM=1 · n_search={trace.n_search} · submit_report accepted"
            ),
        }
    ]

    for msg in trace.messages:
        role = msg.get("role")
        if role == "user":
            body = _strip_think(str(msg.get("content") or ""))
            if not body:
                continue
            cards.append(
                {
                    "role": "user",
                    "title": "User / subgoal",
                    "body": textwrap.fill(body, width=92),
                }
            )
        elif role == "assistant":
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if block.get("type") == "tool-call":
                    name = str(block.get("name") or "tool")
                    args = _short_json(str(block.get("arguments") or ""), 140)
                    cards.append(
                        {
                            "role": "assistant",
                            "title": f"Assistant → {name}",
                            "body": args,
                        }
                    )
        elif role == "tool":
            raw = str(msg.get("content") or "")
            name = str(msg.get("name") or "tool")
            if name == "search" or '"tool": "search"' in raw:
                try:
                    payload = json.loads(raw)
                    hits = payload.get("hits") or []
                    lines = [f'query: {payload.get("query", "")}', f"hits: {len(hits)}"]
                    for h in hits[:2]:
                        snip = str(h.get("snippet") or "")[:90].replace("\n", " ")
                        lines.append(f'  · docid={h.get("docid")} … {snip}')
                    body = "\n".join(lines)
                except json.JSONDecodeError:
                    body = _short_json(raw, 180)
                cards.append({"role": "tool", "title": "Tool result · search", "body": body})
            elif "report accepted" in raw.lower() or '"ok": true' in raw:
                try:
                    payload = json.loads(raw)
                    report = payload.get("report") or {}
                    finding = str(report.get("answer_or_finding") or "")[:120]
                    body = f"ok: true\nanswer_or_finding: {finding}"
                except json.JSONDecodeError:
                    body = _short_json(raw, 160)
                cards.append(
                    {"role": "tool", "title": "Tool result · submit_report", "body": body}
                )
            elif "invalid arguments" in raw.lower():
                cards.append(
                    {
                        "role": "tool",
                        "title": "Tool result · submit_report (retry)",
                        "body": _short_json(raw, 160),
                    }
                )

    # Keep a readable slice: first user + search loop + final accepted report
    picked: list[dict[str, str]] = [cards[0]]
    for card in cards[1:]:
        picked.append(card)
        if card["title"].startswith("Tool result · submit_report") and "retry" not in card["title"]:
            break
    return picked[:9]


def render_trajectory(cards: list[dict[str, str]], out_path: Path) -> None:
    role_style = {
        "meta": ("#1f2937", "#f3f4f6", 0.95),
        "user": ("#1d4ed8", "#eff6ff", 0.98),
        "assistant": ("#047857", "#ecfdf5", 0.98),
        "tool": ("#7c2d12", "#fff7ed", 0.98),
    }

    fig = plt.figure(figsize=(11.5, 14), facecolor="#0b1220")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.05,
        0.985,
        "DeepSeek Harness · Sub trajectory (session.jsonl.zstd)",
        color="#e5e7eb",
        fontsize=15,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.05,
        0.965,
        "search → tool result → search → submit_report  (real v14 episode, qid=602)",
        color="#9ca3af",
        fontsize=10,
        va="top",
    )

    y = 0.93
    card_h = 0.085
    gap = 0.018
    for card in cards:
        role = card["role"]
        border, fill, alpha = role_style.get(role, role_style["tool"])
        box = FancyBboxPatch(
            (0.05, y - card_h),
            0.9,
            card_h,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            linewidth=1.2,
            edgecolor=border,
            facecolor=fill,
            alpha=alpha,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(
            0.06,
            y - 0.012,
            card["title"],
            color=border,
            fontsize=10.5,
            fontweight="bold",
            va="top",
        )
        ax.text(
            0.06,
            y - 0.03,
            card["body"],
            color="#111827",
            fontsize=8.8,
            va="top",
            family="monospace",
            linespacing=1.25,
        )
        y -= card_h + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def render_scheduler(out_path: Path) -> None:
    fig = plt.figure(figsize=(12.5, 7.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.5,
            edgecolor=color,
            facecolor="#f8fafc",
        )
        ax.add_patch(patch)
        ax.text(x + 0.15, y + h - 0.25, title, fontsize=11, fontweight="bold", color=color)
        ax.text(x + 0.15, y + 0.18, body, fontsize=8.6, va="bottom", color="#111827")

    def arrow(x1, y1, x2, y2, label: str = ""):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.4,
            color="#334155",
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, label, ha="center", fontsize=8, color="#475569")

    ax.text(
        0.4,
        7.05,
        "v14 native Main/Sub scheduling (Python-owned SPAWN; DSH sessions are siblings, not nested in UI)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )

    box(
        0.4,
        4.8,
        3.2,
        1.5,
        "Python runner.py",
        "Episode loop · parse Main JSON\nSPAWN / ANSWER · budget · metrics",
        "#1d4ed8",
    )
    box(
        4.3,
        5.7,
        3.5,
        1.35,
        "Main DSH session",
        "Cordis: planner (no tools)\nPersistent per episode\nsession.jsonl.zstd",
        "#0f766e",
    )
    box(
        4.3,
        3.5,
        3.5,
        1.35,
        "Sub DSH session (per SPAWN)",
        "Cordis: sub + search tool\nFresh session each hop\nHarness tool loop",
        "#b45309",
    )
    box(
        8.7,
        3.5,
        3.2,
        1.35,
        "BM25 HTTP sidecar",
        "Cordis plugin index.js\n→ bm25_http_server.py\n→ BM25Bridge (k=5, snip512)",
        "#7c3aed",
    )
    box(
        8.7,
        1.2,
        3.2,
        1.2,
        "Structured report",
        "submit_report JSON\nPython feeds report back\ninto Main user turn",
        "#be123c",
    )

    arrow(3.6, 5.55, 4.3, 6.2, "planner turn")
    arrow(2.0, 4.8, 2.0, 4.2)
    arrow(2.0, 4.2, 4.3, 4.2, "SPAWN JSON")
    arrow(7.8, 4.2, 8.7, 4.2, "search tool")
    arrow(10.3, 3.5, 10.3, 2.4, "hits")
    arrow(7.8, 1.8, 3.6, 1.8)
    arrow(3.6, 1.8, 3.6, 4.8, "report → Main")

    ax.text(
        0.4,
        0.45,
        "Note: DSH UI shows Main and Sub as separate sessions; nesting is enforced by Python, not Harness subagent.",
        fontsize=9,
        color="#64748b",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = _parse_args()
    cards = _extract_trajectory_cards(args.session)
    render_trajectory(cards, args.out_dir / "v14_sub_dsh_trajectory.png")
    render_scheduler(args.out_dir / "v14_python_spawn_scheduler.png")
    print("WROTE", args.out_dir / "v14_sub_dsh_trajectory.png")
    print("WROTE", args.out_dir / "v14_python_spawn_scheduler.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
