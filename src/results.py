"""Read the published holdout report without refitting models or opening user data."""

import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
BUDGETS = (10, 25, 50)
PRIMARY = 25
SCALE = 100_000


@dataclass(frozen=True)
class Arm:
    events: int
    users: int

    @property
    def rate(self):
        return self.events / self.users


@dataclass(frozen=True)
class Policy:
    budget: int
    targeted: int
    conversion: float
    uplift: float
    random: float
    gap: float
    low: float
    high: float
    overlap: float

    @property
    def values(self):
        return {"conversion": self.conversion, "uplift": self.uplift, "random": self.random}


@dataclass(frozen=True)
class Experiment:
    control: Arm
    treatment: Arm
    lift: float
    low: float
    high: float
    relative_pct: float
    p_value: float
    policies: dict[int, Policy]

    @property
    def users(self):
        return self.control.users + self.treatment.users


def _read(block, label, pattern, *converters):
    matches = list(re.finditer(rf"^{re.escape(label)}: {pattern}$", block, re.MULTILINE))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one valid '{label}' entry.")
    values = tuple(fn(x) for fn, x in zip(converters, matches[0].groups(), strict=True))
    if not all(isfinite(value) for value in values):
        raise ValueError(f"Nonfinite value in '{label}'.")
    return values[0] if len(values) == 1 else values


def _count(value):
    return int(value.replace(",", ""))


def _arm(header, name):
    events, users, pct = _read(
        header,
        name,
        r"([\d,]+) conversions / ([\d,]+) users = (\S+)%",
        _count,
        _count,
        float,
    )
    if not users or events > users or abs(events / users * 100 - pct) > 0.000051:
        raise ValueError(f"Inconsistent {name} counts or rate.")
    return Arm(events, users)


def _interval(block, label, estimate):
    low, high = _read(block, label, r"\[(\S+), (\S+)\]", float, float)
    if not low <= estimate <= high:
        raise ValueError(f"Estimate outside '{label}'.")
    return low, high


def parse_experiment(text):
    header, *blocks = re.split(r"(?=^Budget: )", text.replace("\r\n", "\n"), flags=re.MULTILINE)
    n = _read(header, "Test users", r"([\d,]+)", _count)
    control = _arm(header, "Control")
    treatment = _arm(header, "Treatment")
    lift = _read(header, "Extra conversions per 100,000 eligible users", r"(\S+)", float)
    low, high = _interval(header, "95% CI per 100,000", lift)
    relative = _read(header, "Relative lift", r"(\S+)%", float)
    p_value = _read(header, "Two-sided p-value", r"(\S+)", float)
    difference = treatment.rate - control.rate
    if (
        n != control.users + treatment.users
        or abs(lift - difference * SCALE) > 0.0051
        or not 0 <= p_value <= 1
        or not control.events
        or abs(relative - 100 * difference / control.rate) > 0.0051
    ):
        raise ValueError("Experiment totals or lift disagree with the arm counts.")

    policies = {}
    for block in blocks:
        budget, k = _read(block, "Budget", r"(\d+)% \| Targeted per policy: ([\d,]+)", int, _count)
        if budget in policies or k != (n * budget + 99) // 100:
            raise ValueError(f"Duplicate budget or incorrect audience size at {budget}%.")
        conversion = _read(block, "Conversion targeting", r"(\S+)", float)
        uplift = _read(block, "Regression uplift targeting", r"(\S+)", float)
        random = _read(block, "Random targeting (expected)", r"(\S+)", float)
        # The original comparison uses unrounded estimates. Keep its reported gap.
        gap = _read(block, "Conversion minus uplift", r"(\S+)", float)
        lower, upper = _interval(block, "Paired 95% CI", gap)
        overlap = _read(block, "Target audience overlap", r"(\S+)%", float)
        if (
            abs(gap - (conversion - uplift)) > 0.0151
            or not 0 <= overlap <= 100
            or abs(random - difference * SCALE * k / n) > 0.0051
        ):
            raise ValueError(f"Inconsistent policy results at {budget}%.")
        policies[budget] = Policy(budget, k, conversion, uplift, random, gap, lower, upper, overlap)
    if set(policies) != set(BUDGETS):
        raise ValueError(f"Expected the planned budgets {BUDGETS}.")
    return Experiment(control, treatment, lift, low, high, relative, p_value, policies)
