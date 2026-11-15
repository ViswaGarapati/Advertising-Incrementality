from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS = Path(__file__).resolve().parent / "reports"

st.set_page_config(page_title="Advertising incrementality", layout="wide")
st.title("Advertising incrementality")
st.caption("Source: Criteo Uplift Prediction Dataset v2.1")

experiment_tab, monitoring_tab = st.tabs(
    ["Held-out experiment", "Monitoring simulation"]
)

with experiment_tab:
    st.header("What happened on the held-out test?")
    st.write(
        "Treatment assignment increased conversions by an estimated "
        "116.50 per 100,000 eligible users. The 95% confidence interval "
        "ranged from 101.33 to 131.68."
    )
    st.write(
        "At the 25% targeting budget, conversion targeting and regression "
        "uplift targeting produced similar estimates. The paired difference "
        "was 0.72 extra conversions per 100,000 eligible users, with a "
        "95% confidence interval from −4.14 to +5.59."
    )
    with st.expander("View the full test report"):
        st.text((REPORTS / "final_test_results.txt").read_text(encoding="utf-8"))

with monitoring_tab:
    st.header("What happens when we check an experiment early?")
    st.write(
        "When true lift is zero, the rejection rate measures false positives. "
        "When true lift is 40 extra conversions per 100,000 users, the "
        "rejection rate measures power: how often the test detects an effect."
    )
    results = pd.read_csv(REPORTS / "sequential_monitoring.csv")
    st.subheader("How does the monitoring rule affect the result?")

    scenario = st.radio(
        "Choose the simulated effect",
        ["Zero lift", "40 extra conversions per 100,000 users"],
        horizontal=True,
    )

    if scenario == "Zero lift":
        true_lift = 0
        rate_label = "False positives (%)"
        st.caption("How often did the test flag an effect when the true lift was zero?")
    else:
        true_lift = 40
        rate_label = "Power (%)"
        st.caption("How often did the test detect the simulated increase in conversions?")

    scenario_rows = results.loc[results["true_extra_per_100k"] == true_lift]
    chart_data = scenario_rows.set_index("method")["rejection_pct"]
    st.bar_chart(chart_data, x_label="Monitoring method", y_label=rate_label)

    st.subheader("All six simulation results")
    st.dataframe(results, hide_index=True)
    st.caption(
        "Coverage is the percentage of simulated runs in which the reported "
        "confidence interval contained the true lift. Average users is the "
        "mean number enrolled before the monitoring rule stopped."
    )
