"""Render per-molecule paired SCC figures after independent raw-row audit."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from .initial_state_report import write_report


def _figure(rows: list[dict], group: str) -> str:
    selected = [row for row in rows if row["group_id"] == group]
    if not selected:
        raise ValueError("unknown plot group")
    maximum = max((row["learned_median_ms"] or 0 for row in selected), default=0) * 1.18
    maximum = max(maximum, 1.0)

    def label(x: float, y: float, size: int, value: str, color: str = "#222") -> str:
        return (f'<text x="{x}" y="{y}" font-size="{size}" '
                f'font-family="sans-serif" fill="{color}">{escape(value)}</text>')

    def rectangle(x: float, y: float, width: float, height: int, color: str) -> str:
        return (f'<rect x="{x}" y="{y}" width="{width:.2f}" '
                f'height="{height}" fill="{color}"/>')

    parts = [
        ('<svg xmlns="http://www.w3.org/2000/svg" width="920" '
         'height="430" viewBox="0 0 920 430">'),
        '<rect width="920" height="430" fill="white"/>',
        label(32, 35, 20, f"{group}: paired SCC outcomes"),
        label(32, 58, 13, "Median over up to 30 same-state pairs per frame"),
        '<line x1="55" y1="350" x2="450" y2="350" stroke="#333"/>',
        '<line x1="525" y1="350" x2="890" y2="350" stroke="#333"/>',
        '<line x1="250" y1="110" x2="250" y2="350" stroke="#666"/>',
        label(60, 90, 15, "SCC iteration delta (learned - default)"),
        label(530, 90, 15, "End-to-end time (ms)"),
        label(530, 405, 12, "Default", "#2364aa"),
        label(620, 405, 12, "Learned", "#c15c21"),
    ]
    for index, row in enumerate(selected):
        y = 135 + index * 57
        delta = row["median_iteration_delta"]
        length = abs(delta or 0) * 115
        bar_x = 250 - length if delta is not None and delta < 0 else 250
        label_x = bar_x - 25 if delta is not None and delta < 0 else 260 + length
        parts.extend((label(55, y + 16, 12, row["frame_id"]),
                      rectangle(bar_x, y, length, 20, "#397c71"),
                      label(label_x, y + 16, 12,
                            f"{delta:+g}" if delta is not None else "UNAVAILABLE")))
        for route, offset, color in (
            ("default", 0, "#2364aa"), ("learned", 22, "#c15c21")
        ):
            value = row[f"{route}_median_ms"]
            if value is None:
                parts.append(label(590, y + offset + 13, 11, "UNAVAILABLE"))
                continue
            width = 290 * value / maximum
            parts.extend((rectangle(590, y + offset, width, 17, color),
                          label(596 + width, y + offset + 13, 11, f"{value:.3f}")))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_figures(raw_directory: Path, output: Path) -> dict:
    """Audit raw data, then write summary, error table, and SVGs together."""
    summary = write_report(raw_directory, output)
    filenames = {"cco": "ethanol-pairs.svg", "cc#n": "acetonitrile-pairs.svg"}
    if set(summary["groups"]) != set(filenames):
        raise ValueError("figures require the frozen ethanol/acetonitrile cohort")
    for group, filename in filenames.items():
        (output / filename).write_text(
            _figure(summary["frames"], group), encoding="utf-8"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = write_figures(args.raw_directory, args.output)
    print(json.dumps({
        "same_final_state_pairs": result["same_final_state_pairs"],
        "slower_or_equal_time_pairs": result["slower_or_equal_time_pairs"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
