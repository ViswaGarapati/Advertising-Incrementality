"""Small responsive charts with numeric labels for screen readers and small screens."""

from html import escape

from .results import PRIMARY

POLICIES = {
    "conversion": "Conversion targeting",
    "uplift": "Regression uplift",
    "random": "Random (expected)",
}


def bars(items, colors, *, ceiling=None, reference=None, suffix=""):
    """Keep a common zero baseline, including when an estimate is negative."""
    values = list(items.values())
    low = min(0, *values)
    high = max(0, *values, ceiling or 0, reference or 0)

    def position(value):
        return 100 * (value - low) / (high - low or 1)

    guide = ""
    if reference is not None or low < 0:
        guide = f'<div class="guide" style="left:{position(reference or 0)}%"></div>'

    rows = []
    for (label, value), color in zip(items.items(), colors, strict=True):
        left = position(min(value, 0))
        width = abs(position(value) - position(0))
        rows.append(f"""
            <div>
              <div class="row"><span class="label">{escape(label)}</span>
                <b>{value:,.2f}{suffix}</b></div>
              <div class="track" aria-hidden="true">
                <div class="bar" style="left:{left}%;width:{width}%;background:var(--{color})"></div>
                {guide}
              </div>
            </div>""")
    return '<div class="chart">' + "".join(rows) + "</div>"


def summary(result):
    def arm(name, group):
        return f"""
          <div class="card">
            <div class="label">{name} conversion rate</div>
            <div class="value">{group.rate:.4%}</div>
            <div class="sub">{group.events:,} conversions · {group.users:,} users</div>
          </div>"""

    return f"""
      <div class="grid">
        <div class="card hero">
          <div class="label">Extra conversions per 100,000 eligible users</div>
          <div class="value">{result.lift:+.2f}</div>
          <div class="sub">95% CI &nbsp; {result.low:+.2f} to {result.high:+.2f}</div>
        </div>
        {arm("Control", result.control)}
        {arm("Treatment", result.treatment)}
      </div>
      <div class="extra sub">
        Treatment assignment changed conversion by <b>{result.lift / 1000:+.4f} percentage points</b>
        ({result.relative_pct:+.2f}% relative to control). Two-sided p = {result.p_value:.3g}.
      </div>"""


def comparison(policy, ceiling):
    items = {POLICIES[name]: value for name, value in policy.values.items()}
    chart = bars(items, ["teal", "blue", "slate"], ceiling=ceiling)
    role = "Primary comparison" if policy.budget == PRIMARY else "Exploratory comparison"

    # Map the paired interval onto a symmetric axis, always showing zero.
    radius = max(abs(policy.low), abs(policy.high)) or 1
    left = 50 + 47 * policy.low / radius
    width = 47 * (policy.high - policy.low) / radius
    center = 50 + 47 * policy.gap / radius
    if policy.low <= 0 <= policy.high:
        conclusion = "The interval includes zero. Either strategy could perform better."
    elif policy.low > 0:
        conclusion = "The interval favours conversion targeting."
    else:
        conclusion = "The interval favours regression uplift."

    return f"""
      <div class="pair">
        <div class="card">
          <div class="section">Estimated extra conversions</div>
          <div class="sub">Per 100,000 eligible users · {policy.targeted:,} test users targeted</div>
          {chart}
        </div>
        <div class="card">
          <div class="section">Conversion minus uplift</div>
          <div class="sub">{role} · {policy.overlap:.2f}% audience overlap</div>
          <div class="value extra">{policy.gap:+.2f}</div>
          <div class="sub">Paired 95% CI &nbsp; {policy.low:+.2f} to {policy.high:+.2f} per 100,000</div>
          <div class="interval" aria-hidden="true">
            <div class="ci" style="left:{left}%;width:{width}%"></div>
            <div class="guide" style="left:50%"></div>
            <div class="dot" style="left:{center}%"></div>
            <span class="tick" style="left:{left}%">{policy.low:+.2f}</span>
            <span class="tick mid" style="left:50%">0</span>
            <span class="tick" style="left:{left + width}%">{policy.high:+.2f}</span>
          </div>
          <div class="note">{conclusion}</div>
        </div>
      </div>"""
