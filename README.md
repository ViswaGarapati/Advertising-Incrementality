# Advertising Incrementality & Experimentation Decision Engine

On 2.80 million held-out users in the Criteo uplift benchmark, assignment to advertising increased conversions by an estimated **116.50 per 100,000 eligible users**. At a 25% targeting budget, conversion-based and uplift-based targeting produced similar estimates. The held-out comparison was consistent with a small advantage for either policy.

## Business problem

An advertiser deciding whom to target faces two questions. Who is likely to buy after receiving an ad? And whose purchase decision is likely to change because of the ad? A customer can score highly on the first question even if they would buy without advertising.

This project measures how advertising assignment affects conversion and evaluates three ways to select an audience under the same targeting budget.

## Data and experiment design

The analysis uses the corrected Criteo Uplift Prediction Dataset, version 2.1. It contains **13,979,592 records**, with 12 anonymized features and indicators for treatment assignment, conversion, visit, and exposure. The pipeline converts the raw data to Parquet and checks the columns, missing values, and binary indicators.

| Split | Users | Purpose |
| --- | ---: | --- |
| Training | 8,389,158 | Estimate effects, check feature balance, and fit models |
| Validation | 2,793,463 | Compare targeting policies and select models for the final test |
| Test | 2,796,971 | Evaluate the frozen policies on held-out users |

The primary outcome is conversion. The primary estimand is the **intention-to-treat effect**. It compares conversion rates by assigned group, including treatment-assigned users who did not receive an ad.

## Did advertising assignment increase conversion?

| Held-out group | Users | Conversions | Conversion rate |
| --- | ---: | ---: | ---: |
| Control | 419,385 | 825 | 0.1967% |
| Treatment | 2,377,586 | 7,447 | 0.3132% |

The absolute increase was **0.1165 percentage points**, equivalent to **116.50 additional conversions per 100,000 eligible users**. The 95% confidence interval ranged from **101.33 to 131.68** additional conversions per 100,000. Relative to the control conversion rate, the increase was **59.22%**.

## Who should receive the ads?

Conversion targeting ranks users by their predicted probability of converting under treatment. Uplift targeting ranks users by the predicted increase in their conversion probability from treatment.

The validation analysis compared regression, tree-based, and doubly robust uplift models. The regression model was frozen before the final test, and its saved parameters reproduced both validation audiences exactly.

The table shows estimated extra conversions **per 100,000 eligible users**. A 25% budget means each policy can target 25,000 of those users.

| Share targeted | Conversion targeting | Regression uplift targeting | Random targeting, expected |
| --- | ---: | ---: | ---: |
| 10% | 86.58 | 81.92 | 11.65 |
| 25% | 99.59 | 98.87 | 29.13 |
| 50% | 110.09 | 107.85 | 58.25 |

At the primary 25% budget, **88.69% of the users selected by uplift targeting** were also selected by conversion targeting. Conversion targeting led by **0.72** extra conversions per 100,000 eligible users. The paired 95% confidence interval ranged from **−4.14 to +5.59**. Both policies had higher point estimates than random targeting, while the difference between the two model-based policies remained uncertain.

## What happens when an experiment is checked early?

A separate simulation compared a single end-of-test check with two rules that allowed up to five checks. Runs with zero true lift measured false positives. Runs with a true lift of 40 additional conversions per 100,000 users measured power, the probability of detecting the effect.

| Monitoring rule | False-positive rate | Power at +40 per 100,000 | Average users enrolled at +40 |
| --- | ---: | ---: | ---: |
| Single fixed-horizon check | 4.92% | 87.07% | 1,000,000 |
| Repeated checks at 5% | 14.25% | 90.34% | 535,520 |
| Bonferroni checks at 1% | 3.23% | 72.57% | 721,920 |

Repeated 5% checks nearly tripled the false-positive rate compared with a single final check. The Bonferroni rule kept false positives below 5% and used fewer users on average than the fixed-horizon test, but detected the simulated effect less often.

## Project structure

| Path | What you’ll find |
| --- | --- |
| [src/](src/) | Python scripts for preparing the data, training models, and evaluating targeting strategies. |
| [models/](models/) | The frozen regression model used for the final test. |
| [reports/](reports/) | The analysis plan, experiment results, and monitoring simulations. |
| [dashboard.py](dashboard.py) | The Streamlit app for exploring the experiment and simulation results. |
| [requirements.txt](requirements.txt) | Python packages and versions used by the project. |

For the main findings, open the [held-out test results](reports/final_test_results.txt).

## Run the dashboard

The Streamlit dashboard reads two saved reports from `reports/`:

- `final_test_results.txt` contains the held-out experiment and targeting results.
- `sequential_monitoring.csv` contains the six monitoring simulation results.

From the project folder, with the Python environment activated and Streamlit installed, run:

```bash
python -m streamlit run dashboard.py --server.fileWatcherType=none
```

Open the local URL printed in the terminal. The **Held-out experiment** tab displays the final report. The **Monitoring simulation** tab lets you switch between false-positive rates and power.

## Limitations

This retrospective analysis uses a released benchmark with anonymized features and privacy transformations. These limit how directly the estimated effects apply to a particular advertiser, audience, or campaign. The targeting results measure incremental conversions. Estimating campaign profit would also require actual advertising costs and margins per conversion.