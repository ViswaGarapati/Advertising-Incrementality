# Advertising Incrementality & Experimentation Decision Engine

**Did assigning users to advertising lead to more conversions?** On 2,796,971 held-out users in the Criteo benchmark, the estimate was **116.50 extra conversions per 100,000 eligible users**. The 95% confidence interval was 101.33 to 131.68.

**Who should receive the ads?** At the planned 25% reach, conversion targeting and regression uplift both had much higher estimates than random targeting. The model-to-model difference was small enough that either strategy could plausibly be ahead.

![Extra conversions at 10%, 25% and 50% reach. The paired 95% interval for conversion minus uplift includes zero at all three budgets.](reports/targeting_comparison.svg)

[Run the dashboard](#run-the-dashboard) · [Read the test report](reports/final_test_results.txt) · [Reproduce the analysis](src/README.md)

## Run the dashboard

The app reads the two small experiment and simulation reports included here. You can explore it without downloading the 14 million records or training models. From the repository folder on Linux or macOS, use Python 3.12 with a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run dashboard.py
```

Open the local URL printed by Streamlit. If you already have an active project environment, start at the install command.

- **Experiment** shows the conversion rates and paired comparison. Switch among 10%, 25% and 50% reach to see how much the audiences overlap.
- **Economics** lets you set the contribution margin, cost per target and targeting rule. Compare net contributions, see the break-even price for expanding reach and download your nine scenarios.
- **Monitoring** compares false positives and power when an experiment allows up to five checks. Download the six simulation results for a closer look.

## Experiment design

The corrected Criteo Uplift Prediction Dataset v2.1 contains **13,979,592 records**. Each has 12 anonymized features plus treatment assignment, conversion, visit and exposure. The [analysis plan](reports/analysis_plan.md) defines conversion as the primary outcome. The intention-to-treat comparison includes everyone in their assigned group, even when a user assigned to advertising never saw an ad.

| Split | Users | Purpose |
| --- | ---: | --- |
| Training | 8,389,158 | Check balance, estimate exploratory effects and fit candidate models |
| Validation | 2,793,463 | Compare policies, diagnose tied scores and freeze the final ranking rules |
| Test | 2,796,971 | Estimate the overall effect and evaluate the frozen policies |

| Held-out group | Users | Conversions | Conversion rate |
| --- | ---: | ---: | ---: |
| Control | 419,385 | 825 | 0.1967% |
| Treatment | 2,377,586 | 7,447 | 0.3132% |

The absolute increase was **0.1165 percentage points**, or **59.22% relative to control**. A two-sided pooled two-proportion test gave p = 1.45 × 10⁻³⁷. The confidence interval uses separate variance estimates for the two arms.

## Targeting at equal reach

Conversion targeting ranks customers by their predicted chance of buying under treatment. Uplift targeting ranks them by how much treatment is predicted to change that chance. A customer likely to buy anyway can rank highly on the first measure and low on the second.

We compared regression, tree and doubly robust uplift models on validation data. The [selection record](reports/policy_freeze.md) explains the choice of regression and the rule for breaking ties. The saved coefficients [reproduced both validation audiences](reports/regression_freeze_check.txt) exactly.

The unit throughout is **extra conversions per 100,000 eligible users**, including people outside the selected audience. Random targeting is the expected result at the same reach. The last column compares conversion targeting with regression uplift.

| Reach | Conversion | Uplift | Random | Difference and paired 95% CI |
| --- | ---: | ---: | ---: | ---: |
| 10% | 86.58 | 81.92 | 11.65 | +4.67 [−0.48, +9.81] |
| **25%** | **99.59** | **98.87** | **29.13** | **+0.72 [−4.14, +5.59]** |
| 50% | 110.09 | 107.85 | 58.25 | +2.24 [−2.17, +6.65] |

At 25% reach the two models selected **699,243 users each**, with **88.69% overlap**. The paired interval accounts for shared users. Differences use unrounded policy values. The 10% and 50% comparisons are exploratory.

## What would a larger audience cost?

Suppose each extra conversion contributes ₹1,000 and each targeted user costs ₹1. Expanding conversion targeting from 10% to 25% reaches 15,000 more people per 100,000 eligible users. It adds an estimated 13.01 conversions, worth ₹13,010, for ₹15,000 in extra costs. **Estimated net contribution falls by ₹1,990.** The added reach breaks even at about **₹0.87 per additional target**.

These are hypothetical prices applied to rounded benchmark estimates. The [81 planned scenarios](reports/economic_scenarios.csv) combine three budgets, three targeting rules, three margins and three prices. The dashboard also supports custom assumptions.

## What happens when we check early?

The [simulation](reports/sequential_monitoring.csv) ran 20,000 experiments per scenario. Zero true lift measures the false-positive rate. A true lift of 40 extra conversions per 100,000 measures power.

| Monitoring rule | False positives | Power at +40 | Mean users at +40 |
| --- | ---: | ---: | ---: |
| One final check | 4.92% | 87.07% | 1,000,000 |
| Repeated checks at 5% | 14.25% | 90.34% | 535,520 |
| Bonferroni checks at 1% | 3.23% | 72.57% | 721,920 |

Repeated 5% checks nearly tripled the false-positive rate. The stricter Bonferroni rule reduced false positives and used fewer users on average than a single final check, at the cost of lower power.

## Reproduce and verify

The [analysis guide](src/README.md) lists the scripts in execution order and distinguishes the final validation reports from earlier diagnostics. The [tests](tests/) use saved summaries and small synthetic data. They run without the raw Criteo file.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The pipeline uses DuckDB and Parquet for data processing, scikit-learn for modelling, NumPy and SciPy for statistical analysis, and Streamlit for exploration. The [frozen model](models/) and [reports](reports/) are included in the repository.

## Limitations

This is a retrospective study of a privacy-transformed benchmark pooling multiple experiments. The released fields limit checks for dependence across advertisers, campaigns and users. The estimates describe this dataset. Real campaign decisions require live validation, actual margins and delivery costs.
