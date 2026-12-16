"""Streamlit view of the saved Criteo experiment and monitoring simulation."""

from itertools import pairwise
from pathlib import Path

import pandas as pd
import streamlit as st

from src.charts import POLICIES, bars, comparison, summary
from src.economic_scenarios import scenarios
from src.results import BUDGETS, PRIMARY, REPORTS, SCALE, parse_experiment


def panel(body):
    st.html(f'<div class="ab">{body}</div>')


def csv_download(title, data, filename):
    st.download_button(title, data.to_csv(index=False), filename, "text/csv", on_click="ignore")


def experiment_view(result, report):
    panel(summary(result))
    heading, control = st.columns([3, 2], vertical_alignment="center")
    with heading:
        panel('<div class="section">Who should receive the ads?</div>')
    with control:
        budget = st.segmented_control(
            "Share of eligible users targeted",
            BUDGETS,
            default=PRIMARY,
            required=True,
            format_func=lambda b: f"{b}% reach",
            key="reach",
            label_visibility="collapsed",
            width="stretch",
        )
    ceiling = max(max(p.values.values()) for p in result.policies.values())
    panel(comparison(result.policies[budget], ceiling))
    with st.expander("How the targeting strategies work"):
        st.write(
            "Conversion targeting ranks people by how likely they are to convert under "
            "treatment. Regression uplift ranks them by how much treatment is predicted "
            "to change that probability. Random targeting receives the overall effect "
            "multiplied by the share selected, in expectation."
        )
        st.write(
            "The two models select many of the same people. The paired interval accounts "
            "for that overlap. A positive difference favours conversion targeting. "
            "The 25% comparison was chosen before evaluating the test set. The other two "
            "budgets are exploratory."
        )
    with st.expander("View and download the held-out report"):
        st.text(report)
        st.download_button(
            "Download test report",
            report,
            "final_test_results.txt",
            "text/plain",
            on_click="ignore",
        )


def economics_view(result):
    st.subheader("When does a larger audience pay off?")
    st.caption(
        "Hypothetical amounts in Indian rupees per 100,000 eligible users. "
        "Each targeted user costs the same. Actual campaign costs and margins are unknown."
    )
    policy_col, margin_col, cost_col = st.columns(3)
    policy = policy_col.selectbox("Targeting strategy", list(POLICIES), format_func=POLICIES.get)
    margin = margin_col.number_input(
        "Margin per extra conversion (₹)", min_value=0.0, value=1000.0, step=100.0
    )
    cost = cost_col.number_input("Cost per targeted user (₹)", min_value=0.0, value=1.0, step=0.10)
    data = pd.DataFrame(scenarios(result, [margin], [cost])).sort_values("budget_pct")
    selected = data.loc[data.policy == policy].set_index("budget_pct")
    net = selected["net_contribution_per_100k_eligible_inr"]
    chart = bars(
        {f"{b}% reach": net[b] for b in BUDGETS}, ["teal" if x >= 0 else "blue" for x in net]
    )
    panel(f"""
        <div class="card">
          <div class="section">Estimated net contribution (₹)</div>
          <div class="sub">Extra conversions × margin &nbsp; − &nbsp; targeted users × cost</div>
          {chart}
        </div>""")

    outcomes = selected["extra_conversions_per_100k_eligible"]
    breakeven = selected["break_even_cost_per_target_inr"]
    table = pd.DataFrame(
        {
            "Reach": [f"{b}%" for b in BUDGETS],
            "Targets": [f"{b * SCALE // 100:,}" for b in BUDGETS],
            "Extra conversions": [f"{x:.2f}" for x in outcomes],
            "Spend": [f"₹{b * SCALE / 100 * cost:,.2f}" for b in BUDGETS],
            "Break-even cost / target": [f"₹{x:,.4f}" for x in breakeven],
            "Net contribution": [f"₹{x:,.2f}" for x in net],
        }
    )
    st.dataframe(table, hide_index=True)
    first, second = st.radio(
        "Compare an increase in reach",
        list(pairwise(BUDGETS)),
        format_func=lambda pair: f"{pair[0]}% to {pair[1]}%",
        horizontal=True,
    )
    extras = outcomes[second] - outcomes[first]
    added_targets = (second - first) * SCALE // 100
    threshold = extras * margin / added_targets
    change = net[second] - net[first]
    panel(f"""
        <div class="note">Reaching {added_targets:,} more people adds an estimated
        {extras:.2f} conversions. The additional targets break even at
        <b>₹{threshold:.4f} each</b>. At your cost, net contribution changes by
        <b>{change:+,.2f} INR</b>.</div>""")
    primary = result.policies[PRIMARY]
    with st.expander(f"How certain is the difference between models at {PRIMARY}% reach?"):
        st.write(
            "Both strategies target the same number of people, so the costs cancel. "
            f"At ₹{margin:,.2f} per extra conversion, the estimated difference in net "
            f"contribution (conversion targeting minus regression uplift) is "
            f"**{margin * primary.gap:+,.2f} INR** per 100,000 eligible users. "
            f"The paired 95% interval is {margin * primary.low:+,.2f} to "
            f"{margin * primary.high:+,.2f} INR, holding the margin fixed."
        )
    st.caption(
        "This sensitivity analysis uses rounded point estimates. The best observed scenario "
        "can change with sampling uncertainty or different cost assumptions."
    )
    csv_download("Download all 9 scenarios at these prices", data, "custom_scenarios.csv")


METHODS = ("Fixed horizon", "Repeated 5% checks", "Bonferroni 1% checks")


def read_monitoring(path):
    frame = pd.read_csv(path)
    columns = [
        "true_extra_per_100k",
        "method",
        "rejection_pct",
        "coverage_pct_at_stop",
        "average_users",
    ]
    if not set(columns).issubset(frame):
        raise ValueError("Missing monitoring columns.")
    frame = frame[columns].set_index(columns[:2])
    expected = pd.MultiIndex.from_product([[0, 40], METHODS], names=columns[:2])
    if not frame.index.is_unique or set(frame.index) != set(expected):
        raise ValueError("Expected two scenarios with three monitoring rules each.")
    frame = frame.reindex(expected).apply(pd.to_numeric)
    for column in columns[2:]:
        lower, upper = (200_000, 1_000_000) if column == "average_users" else (0, 100)
        if not frame[column].between(lower, upper).all():
            raise ValueError(f"Invalid values in {column}.")
    return frame


def monitoring_view(results):
    st.subheader("What happens when we check results early?")
    st.caption("20,000 simulations per effect · Up to five checks · 200,000 new users per check")
    effect = st.radio(
        "Simulated effect",
        [0, 40],
        horizontal=True,
        format_func=lambda n: f"+{n} conversions per 100,000" if n else "Zero lift",
    )
    case = results.loc[effect]
    metric = "Power" if effect else "False-positive rate"
    label = (
        "Share of runs detecting the simulated effect"
        if effect
        else "Share of runs flagging an effect when there was none · Dashed line at 5%"
    )
    rates = case.rejection_pct
    chart = bars(
        rates.to_dict(),
        ["slate", "blue", "teal"],
        ceiling=100 if effect else None,
        reference=None if effect else 5,
        suffix="%",
    )
    panel(
        f'<div class="card"><div class="section">{metric}</div>'
        f'<div class="sub">{label}</div>{chart}</div>'
    )
    change = rates[METHODS[1]] - rates[METHODS[0]]
    panel(
        f'<div class="note">With repeated 5% checks, the {metric.lower()} changes by '
        f"<b>{change:+.2f} percentage points</b> compared with one final check.</div>"
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Monitoring rule": METHODS,
                metric: [f"{x:.3f}%" for x in rates],
                "Coverage at stopping": [f"{x:.3f}%" for x in case.coverage_pct_at_stop],
                "Average users enrolled": [f"{x:,.0f}" for x in case.average_users],
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Coverage measures how often the interval at stopping contained the true lift. "
        "Bonferroni uses a stricter 1% threshold per check and wider 99% intervals. "
        "The other rules use 5% thresholds and 95% intervals."
    )
    csv_download(
        "Download all six simulation results", results.reset_index(), "sequential_monitoring.csv"
    )


st.set_page_config(page_title="Advertising incrementality", layout="wide")
st.html(Path(__file__).parent / "src/dashboard.css")
try:
    report = (REPORTS / "final_test_results.txt").read_text(encoding="utf-8")
    result = parse_experiment(report)
except (OSError, ValueError) as exc:
    st.error(f"Check reports/final_test_results.txt. {exc}")
    result = None

sample = f" · {result.users:,} held-out users" if result else ""
panel(f"""
    <div class="row">
      <div class="title" role="heading" aria-level="1">Advertising incrementality</div>
      <span class="tag">Criteo Uplift v2.1{sample}</span>
    </div>""")
experiment, economics, monitoring = st.tabs(["Experiment", "Economics", "Monitoring"])
if result is not None:
    with experiment:
        experiment_view(result, report)
    with economics:
        economics_view(result)
else:
    for tab in (experiment, economics):
        tab.warning("This view requires the held-out test report.")
with monitoring:
    try:
        results = read_monitoring(REPORTS / "sequential_monitoring.csv")
    except (OSError, ValueError) as exc:
        st.error(f"Check reports/sequential_monitoring.csv. {exc}")
    else:
        monitoring_view(results)
st.caption(
    "Source · Criteo Uplift Prediction Dataset v2.1. Privacy transformations limit "
    "how directly these figures apply to a live campaign."
)
