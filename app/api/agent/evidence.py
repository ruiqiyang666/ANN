"""Conservative checks against this request's structured tool results only.

This is a numerical consistency check, not a proof of the prose's meaning.
No implicit arithmetic, unit conversion or prior assistant text is trusted.
"""

import json
import math
import re
from decimal import Decimal, ROUND_HALF_UP

from domain.real_contract import ACTIVE_FEEDRATE, ENERGIZED_CURRENT, REAL_FIELDS

FIELDS = {f["key"]: f for f in REAL_FIELDS}
REF = re.compile(r"\[E(\d+)\]")
KB_REF = re.compile(r"\[KB(\d+)\]")
DATE = re.compile(r"(?<!\d)(20\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?")
MONTH_DAY = re.compile(r"(?<![\d.])(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
# "8 月 15 日–20 日", "8月15-20日": both days belong to the month written once.
DAY_RANGE = re.compile(
    r"(?<![\d.])(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?\s*[–—\-~～至到]\s*(\d{1,2})\s*[日号]"
)
# "8月27-9月1日": the first day of a range ending in another month.
CROSS_MONTH = re.compile(r"(?<![\d.])(\d{1,2})\s*月\s*(\d{1,2})(?=\s*[–—\-~～至到]\s*\d{1,2}\s*月)")
DURATION = re.compile(r"(\d+)\s*(小时|分钟?|秒)\s*(\d+)\s*(分钟?|秒)")
SECONDS = {"小时": 3600, "分": 60, "分钟": 60, "秒": 1}
MONTH = re.compile(r"(?<![\d.])(\d{1,2})\s*月(?!\s*\d)")
CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])")
UNITS = r"kW|mbar|bar|NLPM|L/min|g/min|kg|rpm|°C|℃|mV|kV|mA|kA|V|A|W|%"
# A number may be glued to its unit ("40V"), not to other letters ("E1", "x2").
NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?![0-9_.])"
    rf"(?!(?!(?:{UNITS})(?![A-Za-z]))[A-Za-z])"
)
# Names such as spray-02 identify things; they are not measurements.
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_.]*-\d+")
UNIT = re.compile(rf"\s*({UNITS})(?![A-Za-z])")
METRICS = {
    # English words must not be the "min" of a unit such as g/min or L/min.
    "mean": r"均值|平均|(?<![/\w])(?:mean|average)\b",
    "max": r"最大|最高|峰值|(?<![/\w])(?:maximum|max)\b",
    "min": r"最小|最低|(?<![/\w])(?:minimum|min)\b",
    "std": r"标准差|\bstd\b|standard deviation",
    "difference": r"差值|\bdifference\b",
    "percent_change": r"变化百分比|变化率|percent change",
}
COUNT_METRIC = re.compile(
    r"count|rows|samples|outside|episodes|files|cells|values|total|days|gaps|runs|invalid|^n$"
)
DURATION_METRIC = re.compile(r"seconds|minutes|hours")
DIFF_METRIC = re.compile(r"difference|percent_change|change|step")
COUNT_CLAIM = re.compile(
    r"\s*(处|个|次|条|项|天|日|段|样本|片段|files?\b|samples?\b|episodes?\b|days?\b)", re.I
)
# Models drop or add the space in labels such as '送料量 2'; '送料量 10.2' is a reading.
NAMES = {
    k: re.compile(
        "|".join(re.escape(n).replace("\\ ", r"\s*") + r"(?![\d.])" for n in (f["name"], k)),
        re.I,
    )
    for k, f in FIELDS.items()
}
YEAR = re.compile(r"(?<!\d)(20\d{2})\s*年(?!\s*\d)")
DECREASE = re.compile(r"下降|降低|减少|下跌|回落|低了|少了|decrease|drop|lower|fell|declin", re.I)
CHANGE = re.compile(r"上升|升高|增加|提高|高了|多了|相差|差了|increase|rise|rose|higher", re.I)
# Sentences with none of these make no data claim ("支持 28 项参数", "分 3 步").
CLAIM = re.compile(
    r"带电|运行|开机|停机|越界|超限|阈值|断档|缺失|无效|全零|样本|记录|读数|片段|换枪|电压|电流|功率|"
    r"氩气|氮气|冷却|水温|水流|温度|流量|电导|送料|送粉|载气|料斗|压力|重量|搅拌|转台|转速|氧气|"
    r"小时|分钟|秒|energi[sz]ed|running|exceed|threshold|gap|missing|invalid|sample|record|reading|"
    r"episode|voltage|current|power|argon|nitrogen|cooling|temperature|flow|conductivity|feed|"
    r"carrier|hopper|pressure|weight|stirrer|station|oxygen|hours?\b|minutes?\b|seconds?\b",
    re.I,
)
# Instrument data show values and changes in the same period, never why they happened.
# "因此/所以" mostly join statements about the data and are left alone.
CAUSE = re.compile(
    r"因为|由于|导致|造成|引起|引发|致使|使得|归因|源于|所致|起因|根源|原因(?:是|为|在于)|"
    r"\bbecause\b|\bdue to\b|\bcaused\b|\bcauses\b|\bled to\b|\bleads? to\b|"
    r"\bresult(?:s|ed)? (?:in|from)\b|\battributed?\b|\bowing to\b",
    re.I,
)
# Fault verdicts and "normal fluctuation" explanations ("正常的工作状态变化，而非故障"),
# including the reverse ("电压波动不正常", "属于异常波动").
VERDICT = re.compile(
    r"(?:而非|并非|不是|不属于|没有|无|排除了?)(?:设备|喷枪)?故障(?!记录|标签|标注|信息|代码)|"
    r"(?:出现|发生|存在|属于|是)了?(?:设备|喷枪)?故障(?!记录|标签|标注|信息|代码)|"
    r"(?:属于|是|为)(?:正常|异常|不正常)的?(?:工作|运行|工况|生产|操作)?(?:现象|波动|变化|状态|范围|情况)|"
    r"正常现象|正常波动|不正常|"
    r"\bnot (?:a )?(?:fault|failure|malfunction)\b|\bis (?:ab)?normal\b|\bnot normal\b|"
    r"\b(?:ab)?normal (?:behaviou?r|operation|fluctuation|variation)\b",
    re.I,
)
# A hypothesis, a limit of the data, a condition or a question for people on site.
HEDGE = re.compile(
    r"可能|或许|也许|大概|推测|猜测|疑似|假设|如果|假如|若|如需|如要|一旦|是否|不排除|不一定|未必|不代表|不等于|不等同|"
    r"(?:不能|无法|难以|尚不能|不足以)(?:直接)?(?:确定|证明|判断|确认|说明|断定|得出)|尚不清楚|不清楚|未知|"
    r"待核实|待确认|需.{0,10}(?:核实|核查|确认|检查|排查|核对|结合)|建议.{0,10}(?:核实|核查|确认|检查|排查|核对)|"
    r"(?:了解|查明|排查|分析|核实|确认)[^，,。；;]{0,8}原因|"
    r"\bmay\b|\bmight\b|\bpossibl|\bperhaps\b|\bcould\b|\bunclear\b|\bunknown\b|\bsuggests?\b|\bif\b|"
    r"\bwhether\b|\bcannot (?:confirm|determine|tell|prove|establish)\b|\bnot (?:necessarily|proof)\b|"
    r"\bhypothes|\bsuspect",
    re.I,
)
# Stated rules: a de-energized gun reads near zero (a normal stop); thresholds are labelled.
# Reasons about the data, its acquisition or the query ("没有记录，因此无法查询") are no
# equipment claim.
RULED = re.compile(
    r"未带电|不带电|没有带电|停机|未运行|没有运行|未开机|断电|阈值|标注|规则|限值|上限|下限|"
    r"断档|采集|记录间隔|时间点|"
    r"无法(?:直接)?(?:查询|回答|获取|提供)|不能(?:直接)?(?:查询|回答|提供)|没有(?:数据|记录|查询|接入)|无(?:数据|记录)|"
    r"未(?:接入|查询|记录)|不在(?:数据|覆盖)|超出(?:数据|覆盖)|数据(?:范围|覆盖)|未包含|不包含|"
    r"energized\W+false|not energi[sz]ed|de-?energi[sz]ed|shut ?down|switched off|stopped|threshold|"
    r"\blimit|\bno (?:data|records?)\b|\bnot (?:recorded|available|covered)\b|\bout(?:side)? of (?:the )?(?:data|range|coverage)\b",
    re.I,
)
LIST_ITEM = re.compile(r"^\s*(?:[-*•·]|\d+[.)、])\s*")


def compact(result, budget=7000):
    """Keep valid JSON; reduce long collections rather than cutting encoded text."""

    def trim(value, limit):
        if isinstance(value, dict):
            return {k: trim(v, limit) for k, v in value.items() if k != "links"}
        if isinstance(value, list):
            return [trim(v, limit) for v in value[:limit]]
        return value

    for limit in (48, 12, 6, 3, 1):
        value = trim(result, limit)
        if limit < 48:
            value["truncated"] = "列表已缩短；需要更多明细请缩小查询时段。"
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) <= budget:
            return text
    return json.dumps({"error": "结果过大，请缩小时段或减少参数后重新查询。"}, ensure_ascii=False)


def _facts(value, path=(), context=None):
    context = dict(context or {})
    if isinstance(value, dict):
        for k in ("field", "unit", "start", "end", "date", "timestamp", "scope", "metric"):
            if k in value and not isinstance(value[k], (dict, list)):
                context[k] = value[k]
        # Rows that name their parameter ("field": "Voltage") carry its unit.
        if value.get("field") in FIELDS and "unit" not in value:
            context["unit"] = FIELDS[value["field"]]["unit"]
        for key, item in value.items():
            child = dict(context)
            if key in FIELDS:
                child.update(field=key, unit=FIELDS[key]["unit"])
            yield from _facts(item, path + (key,), child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            metric = (
                ("mean", "min", "max")[index]
                if context.get("field")
                and len(value) == 3
                and all(isinstance(v, (int, float)) or v is None for v in value)
                else str(index)
            )
            yield from _facts(item, path + (metric,), context)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        metric = path[-1] if path else ""
        if metric == "value":
            metric = context.get("metric", metric)
        unit = "%" if metric == "percent_change" else context.get("unit")
        if COUNT_METRIC.search(metric) or DURATION_METRIC.search(metric):
            unit = None
        yield dict(context, metric=metric, unit=unit, value=value, path=".".join(path))


_SYSTEM = []


def system_facts():
    """Rules stated in the prompt and tool specs; the model may repeat them uncited."""
    if not _SYSTEM:
        from api.agent.tools import MAX_SPAN_DAYS
        from domain import briefing

        _SYSTEM.extend(
            [
                # "word": the text that must follow the figure ("28 项", "60 秒").
                dict(metric="parameter_count", unit=None, value=len(REAL_FIELDS), word="项|个参数"),
                dict(metric="max_query_days", unit=None, value=MAX_SPAN_DAYS, word="天"),
                dict(metric="window_seconds", unit=None, value=60, word="秒"),
                dict(field="Current", metric="rule", unit="A", value=ENERGIZED_CURRENT),
                dict(field="Voltage", metric="rule", unit="V", value=-briefing.STEP_VOLTS),
                dict(
                    metric="run_gap_minutes",
                    unit=None,
                    value=briefing.RUN_GAP_SECONDS // 60,
                    word="分钟",
                ),
                dict(metric="edge_minutes", unit=None, value=briefing.EDGE_MINUTES, word="分钟"),
                dict(field="Voltage", metric="rule", unit="V", value=51.0),
                dict(metric="rule", unit="V", value=51.0),
                dict(metric="rule", unit="g/min", value=9.1),
                dict(metric="rule", unit="g/min", value=11.1),
                dict(metric="rule", unit=None, value=9.1),
                dict(metric="rule", unit=None, value=11.1),
                dict(metric="warning_threshold_min", unit=None, value=150, word="工作分钟|分钟|min"),
                dict(metric="warning_threshold_min", unit=None, value=150),
                dict(metric="warning_threshold_hours", unit=None, value=2.5, word="小时|h"),
                dict(metric="tag_count", unit=None, value=33, word="个测点|测点|项|tags?"),
            ]
            + [
                dict(field=f"Feedrate_{i}", metric="rule", unit="g/min", value=v)
                for i in (1, 2)
                for v in (ACTIVE_FEEDRATE, 9.1, 11.1)
            ]
        )
    return _SYSTEM


def causal_claims(answer):
    """Clauses that state a cause or a fault verdict as fact.

    Tool results show co-occurring values, so a cause may only be offered as a marked
    hypothesis or rest on a stated rule. A hedge covers the rest of its sentence, and
    a hedged heading ("可能的原因：") covers the list items under it. A verdict may rest
    on a rule named earlier in its sentence ("由于未带电，流量为 0 是正常现象").
    """
    found, inherited = [], False
    for line in answer.split("\n"):
        bare = REF.sub("", line).strip()
        item = bool(LIST_ITEM.match(bare))
        hedged = inherited and item
        for sentence in re.split(r"[。！？!?]|(?<=[A-Za-z)])\.\s", bare):
            prefix = ""
            # Clock times keep their colon ("06:00").
            for clause in re.split(r"(?<=[，,；;：])|(?<=:)(?!\d)", sentence):
                prefix += clause
                cause, verdict = CAUSE.search(clause), VERDICT.search(clause)
                if not (cause or verdict) or hedged or HEDGE.search(prefix):
                    continue
                if (cause and RULED.search(clause)) or (not cause and RULED.search(prefix)):
                    continue
                # "…，因为：" only introduces the list items, which are checked as lines.
                if cause and not verdict and not CAUSE.sub("", clause).strip(" *，,；;：:"):
                    continue
                found.append(LIST_ITEM.sub("", clause).strip(" *，,；;：:")[:80])
        if not item:
            heading = re.search(r"[：:]\s*$|^#|^\*\*[^*]+\*\*$", bare)
            inherited = bool(heading and HEDGE.search(bare))
    return list(dict.fromkeys(found))[:6]


def _clock(match):
    return f"{int(match[1]):02d}:{match[2]}" + (f":{match[3]}" if match[3] else "")


def _number(raw):
    return float(raw.replace(",", "").replace("−", "-"))


def _claim(text):
    return bool(
        CLAIM.search(text)
        or any(re.search(pattern, text, re.I) for pattern in METRICS.values())
        or any(k in text or f["name"] in text for k, f in FIELDS.items())
        or any(UNIT.match(text[m.end() :]) for m in NUMBER.finditer(text))
    )


class _UserTerms:
    """Dates, clock times and figures from the current question; echoing them is no claim."""

    def __init__(self, question):
        self.years = {m[1] for m in DATE.finditer(question)}
        self.days = {f"{int(m[2]):02d}-{int(m[3]):02d}" for m in DATE.finditer(question)}
        self.days |= {f"{int(m[1]):02d}-{int(m[2]):02d}" for m in MONTH_DAY.finditer(question)}
        self.clocks = {_clock(m) for m in CLOCK.finditer(question)}
        rest = CLOCK.sub(" ", MONTH_DAY.sub(" ", DATE.sub(" ", question)))
        self.numbers = {_number(m[0]) for m in NUMBER.finditer(rest)}


def _count(fact):
    """Whole-number counts; 'energized_hours_mean_previous_days' is not one."""
    metric = fact["metric"]
    return (
        bool(COUNT_METRIC.search(metric))
        and not DURATION_METRIC.search(metric)
        and float(fact["value"]).is_integer()
    )


def _metric(fact, metrics):
    """A statistic word matches its family: '平均' covers energized_hours_mean_*."""
    return not metrics or any(
        m == fact["metric"] or m in fact["metric"].split("_") for m in metrics
    )


def _same(fact, value, digits, unit, count_claim, decreasing):
    expected = [fact["value"]]
    if decreasing and fact["value"] < 0 and DIFF_METRIC.search(fact["metric"]):
        # "下降 2.5 V" restates a signed difference of -2.5 V.
        expected.append(-fact["value"])
    return (
        any(
            float(Decimal(str(e)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
            == value
            for e in expected
        )
        and (unit is None or fact.get("unit") == unit)
        and (not count_claim or _count(fact))
    )


class Ledger:
    def __init__(self, context=()):
        self.records = {}
        # Program-written page context (the selected sample): it may back dates and
        # times, but it is not a citable query result.
        self.context = [dict(text=text, facts=[], error=True) for text in context]

    def fields(self):
        """Parameters that have figures in this turn's results."""
        return {f["field"] for r in self.results for f in r["facts"] if f.get("field")}

    @property
    def results(self):
        """Successful tool results this turn; errors are kept only for the dates they state."""
        return [r for r in self.records.values() if not r["error"]]

    def add(self, name, result):
        key = f"E{len(self.records) + 1}"
        text = compact(dict(result, evidence_id=key))
        visible = json.loads(text)
        error = "error" in visible
        facts = [] if error else list(_facts(visible))
        # Errors get an id too, so the next result never reuses the one the model saw.
        self.records[key] = dict(tool=name, data=visible, facts=facts, text=text, error=error)
        if error:
            return text, None
        return text, dict(
            type="evidence",
            id=key,
            tool=name,
            start=visible.get("start", visible.get("timestamp")),
            end=visible.get("end"),
            scope=visible.get("scope"),
            fields=list(dict.fromkeys(f["field"] for f in facts if f.get("field"))),
            rows=[
                dict(
                    field=FIELDS.get(f.get("field"), {}).get("name", f.get("field")),
                    metric=f["metric"],
                    value=f["value"],
                    unit=f.get("unit"),
                    start=f.get("start"),
                    end=f.get("end"),
                    date=f.get("date"),
                )
                for f in facts
                if f.get("field") and f["metric"] in METRICS
            ][:18],
        )

    def verify(self, answer, question=""):
        checked = 0
        missing = []
        uncited = []
        every = list(self.records.values()) + self.context
        user = _UserTerms(question)

        def miss(raw):
            if raw not in missing:
                missing.append(raw)

        def known_date(value, pool):
            if any(value in r["text"] for r in pool):
                return True
            # The user's own date, in a year that this turn's results mention.
            return value[5:] in user.days and (
                value[:4] in user.years or any(value[:4] + "-" in r["text"] for r in every)
            )

        kb_records = [
            r for r in self.results
            if r.get("tool") in ("search_knowledge_base", "draft_inspection_checklist")
        ]
        for line in answer.split("\n"):
            line_refs = [f"E{x}" for x in REF.findall(line)]
            line_kb = bool(KB_REF.search(line))
            for sentence in re.split(r"[。！？;；]", line):
                own = [f"E{x}" for x in REF.findall(sentence)]
                own_kb = bool(KB_REF.search(sentence))
                for key in own:
                    if key not in self.records:
                        miss(f"[{key}]")
                # A citation covers its sentence, or its line when the sentence has none;
                # never the entire answer. An uncited figure may match any result of this
                # turn; it is then listed as uncited, not as unverified.
                refs = own or line_refs
                has_kb = (own_kb or line_kb) and bool(kb_records)
                records = [self.records[k] for k in refs if k in self.records]
                if has_kb:
                    records = records + [r for r in kb_records if r not in records]
                if not records and not refs and not has_kb:
                    records = self.results
                # Dates and times are whole strings: any result of this turn can back an
                # uncited one, and invented dates appear in none.
                pool = records if (refs or has_kb) else every
                text = IDENTIFIER.sub(" ", KB_REF.sub("", REF.sub("", sentence)))
                text = DAY_RANGE.sub(lambda m: f"{m[1]}月{m[2]}日至{m[1]}月{m[3]}日", text)
                text = CROSS_MONTH.sub(lambda m: f"{m[1]}月{m[2]}日", text)
                # Ignore Markdown numbering, never small measured values.
                text = re.sub(r"^\s*\d+[.)、]\s*", "", text)
                dated = False
                for match in DATE.finditer(text):
                    checked += 1
                    dated = True
                    value = f"{match[1]}-{int(match[2]):02d}-{int(match[3]):02d}"
                    if not known_date(value, pool):
                        miss(match[0].strip())
                sentence_dates = [
                    f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}" for m in DATE.finditer(text)
                ]
                text = DATE.sub(" ", text)
                for match in MONTH_DAY.finditer(text):
                    checked += 1
                    dated = True
                    day = f"{int(match[1]):02d}-{int(match[2]):02d}"
                    if day not in user.days and not any(f"-{day}" in r["text"] for r in pool):
                        miss(match[0])
                for match in CLOCK.finditer(text):
                    checked += 1
                    dated = True
                    value = _clock(match)
                    if value not in user.clocks and not any(value in r["text"] for r in pool):
                        miss(match[0])
                text = CLOCK.sub(" ", MONTH_DAY.sub(" ", text))
                # "8月中旬": a month the results (or the question) cover.
                for match in MONTH.finditer(text):
                    month = f"-{int(match[1]):02d}-"
                    if not any(month in r["text"] for r in every) and not any(
                        d.startswith(f"{int(match[1]):02d}-") for d in user.days
                    ):
                        checked += 1
                        miss(match[0])
                text = MONTH.sub(" ", text)
                for match in YEAR.finditer(text):
                    checked += 1
                    if (
                        not any(match[1] + "-" in r["text"] for r in pool)
                        and match[1] not in user.years
                    ):
                        miss(match[0])
                text = YEAR.sub(" ", text)
                # "5分34秒" restates a duration in seconds.
                for match in DURATION.finditer(text):
                    checked += 1
                    seconds = int(match[1]) * SECONDS[match[2]] + int(match[3]) * SECONDS[match[4]]
                    if not any(
                        f["value"] == seconds and DURATION_METRIC.search(f["metric"])
                        for r in (records or self.results)
                        for f in r["facts"]
                    ):
                        miss(match[0])
                text = DURATION.sub(" ", text)
                if not (refs or has_kb or dated or _claim(text)):
                    continue
                facts = [f for r in records for f in r["facts"]] + system_facts()
                found = uncited if not (refs or has_kb) else []
                # Each comma-separated claim gets its own parameter/statistic filters.
                for clause in re.split(r"[，,](?!\d{3}\b)|[（()）]", text):
                    mentioned = [k for k, pattern in NAMES.items() if pattern.search(clause)]
                    metrics = [
                        k for k, pattern in METRICS.items() if re.search(pattern, clause, re.I)
                    ]
                    decreasing = bool(DECREASE.search(clause))
                    scoped = [
                        f
                        for f in facts
                        if (not mentioned or f.get("field") in mentioned)
                        and (
                            len(sentence_dates) != 1
                            or not f.get("date")
                            or f["date"] == sentence_dates[0]
                        )
                        and (
                            len(sentence_dates) != 1
                            or not f.get("start")
                            or f["start"][:10]
                            <= sentence_dates[0]
                            <= (f.get("end") or f["start"])[:10]
                        )
                    ]
                    candidates = [f for f in scoped if "word" not in f and _metric(f, metrics)]
                    # "均值下降 0.057 V" states the difference of two means.
                    if decreasing or CHANGE.search(clause):
                        candidates += [f for f in scoped if DIFF_METRIC.search(f["metric"])]
                    words = [f for f in scoped if "word" in f]
                    # "前 7 日平均": a count is never the statistic named next to it.
                    counts = [f for f in scoped if _count(f)]
                    # Parameter labels like '料斗 1' are identifiers, not measurements.
                    for pattern in NAMES.values():
                        clause = pattern.sub(" ", clause)
                    for match in NUMBER.finditer(clause):
                        raw = match[0].replace(",", "").replace("−", "-")
                        value = float(raw)
                        digits = len(raw.split(".")[1]) if "." in raw else 0
                        unit_match = UNIT.match(clause[match.end() :])
                        unit = unit_match[1].replace("℃", "°C") if unit_match else None
                        count_claim = bool(COUNT_CLAIM.match(clause[match.end() :]))
                        # A figure from the question itself ("低于 50 V 的时间"), unless the
                        # clause presents it as a statistic.
                        if not metrics and value in user.numbers:
                            continue
                        # Steps and list positions ("分 3 步"); counts, units and statistics
                        # are still checked.
                        if (
                            not (unit or count_claim or metrics)
                            and digits == 0
                            and 0 <= value <= 10
                        ):
                            continue
                        checked += 1
                        rest = clause[match.end() :]
                        if not any(
                            _same(f, value, digits, unit, count_claim, decreasing)
                            for f in (counts if count_claim else candidates)
                        ) and not any(
                            f["value"] == value and re.match(rf"\s*(?:{f['word']})", rest)
                            for f in words
                        ) and not (
                            kb_records and any(raw in r["text"] for r in kb_records)
                        ):
                            miss(match[0] + (unit or ""))
                        elif not (refs or has_kb) and records:
                            found.append(match[0] + (unit or ""))
        return dict(
            checked=checked,
            derived=0,
            unverified=missing[:12],
            uncited=list(dict.fromkeys(uncited))[:12],
            causal=causal_claims(answer),
            method="本轮工具引用、参数、统计量、原单位和日期一致性检查，并标出写成确定事实的原因或故障判断；不证明推测本身正确。",
        )
