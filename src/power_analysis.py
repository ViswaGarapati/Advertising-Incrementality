from math import ceil, sqrt
from statistics import NormalDist

# Planning inputs from the training set
control_rate = 2_423 / 1_257_772
treatment_share = 7_131_386 / 8_389_158
control_share = 1 - treatment_share

# Two-sided 5% significance level and 80% target power
normal = NormalDist()
z_alpha = normal.inv_cdf(0.975)
z_power = normal.inv_cdf(0.80)

print("Target lift per 100,000 | Required total users")

for extra_conversions in [10, 20, 50, 100]:
    lift = extra_conversions / 100_000
    treatment_rate = control_rate + lift
    pooled_rate = treatment_share * treatment_rate + control_share * control_rate

    # Variance terms for the planned two-proportion z-test
    null_variance = pooled_rate * (1 - pooled_rate) * (
        1 / treatment_share + 1 / control_share
    )
    alternative_variance = (
        treatment_rate * (1 - treatment_rate) / treatment_share
        + control_rate * (1 - control_rate) / control_share
    )

    required_total = ceil(
        ((z_alpha * sqrt(null_variance)
          + z_power * sqrt(alternative_variance)) / lift) ** 2
    )

    print(f"{extra_conversions:>23} | {required_total:>20,}")