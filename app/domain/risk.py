"""Rule-based remaining-life warning levels."""


def risk_level(rul, sigma=False):
    if rul <= 4:
        return "red"
    if rul <= 12:
        return "orange"
    if rul <= 24 or sigma:
        return "yellow"
    return "green"
