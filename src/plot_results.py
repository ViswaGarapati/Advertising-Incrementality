"""Render the README's targeting comparison from the held-out report, without plotting dependencies."""

from math import ceil

from .results import BUDGETS, PRIMARY, REPORTS, parse_experiment


def comparison_svg(experiment):
    rows = [experiment.policies[b] for b in BUDGETS]
    colors = ("#078378", "#6460c9", "#8998b2")
    ink, muted = "#152c43", "#4a6075"
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 424" role="img" aria-labelledby="title desc">',
        '<title id="title">Held-out targeting results by audience size</title>',
        (
            '<desc id="desc">Bars compare three policies. Each dot shows conversion minus uplift, '
            "with a paired 95% interval. Figures are extra conversions per 100,000 eligible users.</desc>"
        ),
        '<rect fill="#ffffff" x="1" y="1" width="1118" height="422" rx="20" stroke="#d5dfe7" stroke-width="2"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def label(x, y, text, size=16, color=ink, weight=400, anchor="start"):
        elements.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>'
        )

    label(30, 41, "Estimated extra conversions", 23, weight=700)
    label(585, 41, "Conversion minus uplift", 23, weight=700)
    for x, color, name in zip(
        (36, 188, 355),
        colors,
        ("Conversion", "Regression uplift", "Random (expected)"),
        strict=True,
    ):
        elements.append(f'<circle cx="{x}" cy="72" r="6" fill="{color}"/>')
        label(x + 13, 78, name, color=muted)
    label(585, 78, "Difference and paired 95% confidence interval", color=muted)

    limit = max(1, ceil(max(max(abs(row.low), abs(row.high)) for row in rows)))
    zero = 731
    scale = 140 / limit
    values = [v for row in rows for v in row.values.values()]
    smallest = min(0, *values)
    unit = 326 / (max(0, *values) - smallest or 1)
    origin = 142 - smallest * unit
    for index, row in enumerate(rows):
        y = 143 + 96 * index
        if row.budget == PRIMARY:
            elements.append(
                f'<rect x="14" y="{y - 46}" width="1092" height="92" fill="#eef6f6" rx="12"/>'
            )
        label(30, y + 4, f"{row.budget}% reach", 18, weight=700)
        if row.budget == PRIMARY:
            label(30, y + 25, "Primary", 14, "#076d63", 700)
        for j, (color, v) in enumerate(zip(colors, row.values.values(), strict=True)):
            top = y - 29 + j * 23
            x = origin + min(0, v) * unit
            width = abs(v) * unit
            elements.append(
                f'<rect x="{x:.1f}" y="{top}" width="{width:.1f}" height="12" fill="{color}" rx="3"/>'
            )
            label(max(x + width, origin) + 8, top + 12, f"{v:.2f}", 15, weight=600)
        left, right, dot = [zero + scale * v for v in (row.low, row.high, row.gap)]
        elements.extend(
            [
                f'<path d="M585 {y}H877" stroke="#c8d3df" stroke-width="2"/>',
                f'<path d="M{left:.1f} {y}H{right:.1f}" stroke="#6460c9" stroke-width="6" stroke-linecap="round"/>',
                f'<circle cx="{dot:.1f}" cy="{y}" r="8" fill="#35318b" stroke="white" stroke-width="2"/>',
            ]
        )
        label(899, y + 6, f"{row.gap:+.2f}", 18, weight=700)
        label(961, y + 6, f"[{row.low:+.2f}, {row.high:+.2f}]", 16, muted)

    elements.append(
        f'<path d="M{zero} 100V375" stroke="{muted}" stroke-width="1.5" stroke-dasharray="5 6"/>'
    )
    label(30, 403, "All estimates per 100,000 eligible users", 16, muted)
    for x, text in [(zero - 140, f"−{limit}"), (zero, "0"), (zero + 140, f"+{limit}")]:
        label(x, 403, text, 16, muted, anchor="middle")
    elements.append("</g></svg>")
    return "\n".join(elements) + "\n"


if __name__ == "__main__":
    report = (REPORTS / "final_test_results.txt").read_text(encoding="utf-8")
    output = REPORTS / "targeting_comparison.svg"
    output.write_text(comparison_svg(parse_experiment(report)), encoding="utf-8")
    print(f"Saved {output}")
