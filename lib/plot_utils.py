#!/usr/bin/env python3
"""Small shared plotting helpers (dependency-free SVG line plots)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

DATASET_DISPLAY = {"coco": "COCO", "flickr": "Flickr30k", "wit": "WIT-EN"}


def svg_line_plot(
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[dict[str, Any]],
    x_ticks: list[float],
    y_min: float,
    y_max: float,
    path: Path,
) -> str:
    width = 900
    height = 560
    left = 90
    right = 30
    top = 60
    bottom = 90
    plot_w = width - left - right
    plot_h = height - top - bottom

    def sx(x: float) -> float:
        return left + plot_w * float(x)

    def sy(y: float) -> float:
        if y_max <= y_min:
            return top + plot_h
        ratio = (float(y) - y_min) / (y_max - y_min)
        return top + plot_h * (1.0 - ratio)

    y_ticks = np.linspace(y_min, y_max, 5).tolist()
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="22" font-family="sans-serif">{title}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222" stroke-width="2"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222" stroke-width="2"/>',
    ]

    for x_tick in x_ticks:
        x_pos = sx(x_tick)
        lines.append(f'<line x1="{x_pos:.2f}" y1="{top}" x2="{x_pos:.2f}" y2="{top + plot_h}" stroke="#ddd" stroke-width="1"/>')
        lines.append(
            f'<text x="{x_pos:.2f}" y="{top + plot_h + 28}" text-anchor="middle" font-size="14" font-family="sans-serif">{x_tick:g}</text>'
        )
    for y_tick in y_ticks:
        y_pos = sy(y_tick)
        lines.append(f'<line x1="{left}" y1="{y_pos:.2f}" x2="{left + plot_w}" y2="{y_pos:.2f}" stroke="#ddd" stroke-width="1"/>')
        lines.append(
            f'<text x="{left - 12}" y="{y_pos + 5:.2f}" text-anchor="end" font-size="14" font-family="sans-serif">{y_tick:.2f}</text>'
        )

    for item in series:
        clean_points = [(float(x), float(y)) for x, y in zip(item["x"], item["y"]) if y is not None]
        if not clean_points:
            continue
        points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in clean_points)
        lines.append(
            f'<polyline fill="none" stroke="{item["color"]}" stroke-width="3" points="{points}"/>'
        )
        for x, y in clean_points:
            lines.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="4" fill="{item["color"]}"/>')

    legend_x = left + plot_w - 180
    legend_y = top + 10
    for idx, item in enumerate(series):
        y = legend_y + idx * 26
        lines.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 24}" y2="{y}" stroke="{item["color"]}" stroke-width="3"/>')
        lines.append(
            f'<text x="{legend_x + 32}" y="{y + 5}" font-size="15" font-family="sans-serif">{item["label"]}</text>'
        )

    lines.append(
        f'<text x="{width / 2:.1f}" y="{height - 18}" text-anchor="middle" font-size="18" font-family="sans-serif">{xlabel}</text>'
    )
    lines.append(
        f'<text x="22" y="{height / 2:.1f}" text-anchor="middle" font-size="18" font-family="sans-serif" transform="rotate(-90 22 {height / 2:.1f})">{ylabel}</text>'
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
