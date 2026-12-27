"""Check that every number in an answer can be traced to the evidence the model saw.

Evidence is the tool results, the program-computed facts in the prompt and the
user's own words, never the prompt's rules (their numbers would match anything).
Dates and clock times are compared as whole strings; other numbers count as
sourced when some evidence number matches after rounding to the same precision,
directly or through a common conversion (ratio → %, seconds → minutes/hours).
Differences, sums and percentages of already sourced numbers count as derived.
The rest is reported as unverified: not proof of an error, but what to check.
"""

import re

DATE = re.compile(
    r"(?<![A-Za-z0-9_.,])(?:(\d{4})\s*[-/年]\s*)?(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?(?![\d:,])"
)
YEAR = re.compile(r"(?<!\d)(20\d{2})(?:\s*年)?(?!\d)")
CLOCK = re.compile(r"(?<![\d.])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d.])")
DURATION = re.compile(r"(\d+)\s*(小时|分钟?|秒)\s*(\d+)\s*(分钟?|秒)")
NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
# Counts such as "3 个区间" or list numbering are too ambiguous to judge.
SMALL = 10
CONVERSIONS = (1, 100, 0.01, 1 / 60, 1 / 3600, 60, 3600)
UNIT_SECONDS = {"小时": 3600, "分": 60, "分钟": 60, "秒": 1}


def _dates(text):
    """Real calendar dates only: "53-55" is a range and "_1/2" an identifier."""
    for m in DATE.finditer(text):
        if 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31:
            yield m


def _strip_dates(text):
    for m in reversed(list(_dates(text))):
        text = text[: m.start()] + " " + text[m.end() :]
    return text


def _date_key(match):
    return f"{int(match.group(2)):02d}-{int(match.group(3)):02d}"


def _clock_key(match):
    return f"{int(match.group(1)):02d}:{match.group(2)}" + (
        f":{match.group(3)}" if match.group(3) else ""
    )


def _numbers(text):
    for match in NUMBER.finditer(text):
        raw = match.group().replace(",", "")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        yield match.group(), float(raw), decimals


class Evidence:
    def __init__(self, texts):
        text = "\n".join(texts)
        self.dates = {_date_key(m) for m in _dates(text)}
        self.years = {m.group(1) for m in _dates(text) if m.group(1)}
        self.clocks = set()
        for m in CLOCK.finditer(text):
            key = _clock_key(m)
            self.clocks.update({key, key[:5]})
        # Remove dates and times so their parts cannot vouch for unrelated numbers.
        stripped = CLOCK.sub(" ", _strip_dates(text))
        self.values = {value for _, value, _ in _numbers(stripped)}

    def sourced(self, value, decimals):
        if value in self.values:
            return True
        for source in self.values:
            for factor in CONVERSIONS:
                converted = source * factor
                if round(converted, decimals) == value:
                    return True
                # Models often truncate (5.66 → 5.6, 438.2 → 438) instead of rounding.
                if 0 <= converted - value < 10**-decimals and value >= 1:
                    return True
        return False


def _derived(value, decimals, known):
    tolerance = max(10**-decimals, abs(value) * 0.005)
    for a in known:
        for b in known:
            if a == b or not b:
                continue
            candidates = (a - b, a + b, a / b * 100, (a - b) / b * 100, a / b)
            if any(abs(abs(c) - value) <= tolerance for c in candidates):
                return True
    return False


def verify(answer, evidence_texts):
    """Return counts and the unverified figures for one answer."""
    evidence = Evidence(evidence_texts)
    checked, unverified, derived, known = 0, [], 0, []

    def miss(text):
        if text not in unverified:
            unverified.append(text)

    for m in _dates(answer):
        checked += 1
        if _date_key(m) not in evidence.dates:
            miss(m.group())
    for m in CLOCK.finditer(answer):
        checked += 1
        if _clock_key(m) not in evidence.clocks:
            miss(m.group())
    text = CLOCK.sub(" ", _strip_dates(answer))
    # A bare year ("2026 年") is fine when the evidence dates are in that year.
    text = YEAR.sub(lambda m: " " if m.group(1) in evidence.years else m.group(0), text)
    for m in DURATION.finditer(text):
        checked += 1
        seconds = (
            int(m.group(1)) * UNIT_SECONDS[m.group(2)] + int(m.group(3)) * UNIT_SECONDS[m.group(4)]
        )
        if not evidence.sourced(float(seconds), 0):
            miss(m.group())
    text = DURATION.sub(" ", text)
    pending = []
    for raw, value, decimals in _numbers(text):
        if decimals == 0 and value <= SMALL:
            continue
        checked += 1
        if evidence.sourced(value, decimals):
            known.append(value)
        else:
            pending.append((raw, value, decimals))
    for raw, value, decimals in pending:
        if _derived(value, decimals, known[:40]):
            derived += 1
        else:
            miss(raw)
    return dict(checked=checked, derived=derived, unverified=unverified[:12])
