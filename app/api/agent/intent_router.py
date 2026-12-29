"""Lightweight natural-language intent routing for proactive pre-fetching."""

import re

_PAST_DATE_RE = re.compile(
    r"\d\s*月|\d{4}[-/]\d|历史|那一天|哪几天|覆盖|趋势对比|排名|昨天|上周|前几天",
    re.I,
)

_LIVE_FORECAST_RE = re.compile(
    r"模型.{0,8}(?:输出|预测|结果|状态)"
    r"|(?:实时|当前|现在|目前).{0,8}(?:输出|预测|读数|状态|寿命|时间|预警|报警)"
    r"|剩余(?:带电)?(?:时间|寿命)"
    r"|电极.{0,6}(?:时间|寿命|预警|还能用|多久)"
    r"|送粉.{0,6}(?:时间|异常|预警|正常吗|状态)"
    r"|model.{0,12}(?:output|forecast|predict)"
    r"|live\s+(?:status|output)|remaining",
    re.I,
)

_CONCEPT_ONLY_RE = re.compile(
    r"是什么意思|含义|定义|口径|原理|怎么算|如何计算|怎么排查|排查步骤|流程|检查清单|SOP|FMEA|TRL|"
    r"meaning|definition|how\s+to\s+troubleshoot|procedure|difference\s+between|有什么区别",
    re.I,
)

_LIVE_MODEL_IDS_RE = re.compile(
    r"(?<![A-Za-z0-9_])(life_fusion|life_tree|life_gru|electrode|active|life)(?![A-Za-z0-9_])",
    re.I,
)

_GUN_QUERY_RE = re.compile(
    r"换枪|更换.*喷枪|枪号|点火次数|Gun_Hours|gun\s+(?:change|replacement|id)",
    re.I,
)


_COVERAGE_RE = re.compile(
    r"覆盖.{0,6}(?:日期|范围|时间|多久)|有多少.{0,4}(?:数据|小时|文件)|有哪些日期|数据范围|data\s+coverage",
    re.I,
)

_HEALTH_RE = re.compile(
    r"系统.{0,6}(?:健康|状态|诊断)|采集.{0,6}(?:健康|状态)|索引.{0,6}(?:健康|状态|容量)|system\s+health",
    re.I,
)


_KB_RE = re.compile(
    r"怎么排查|如何排查|排查步骤|排查清单|处理流程|报警流程|SOP|FMEA|TRL\s*4|规范口径|操作流程|检查清单|how\s+to\s+troubleshoot|procedure",
    re.I,
)


_BENCHMARK_RE = re.compile(
    r"(?:模型|算法).{0,8}(?:对比|比较|排名|指标|误差|成绩|评测|哪个好|表现)"
    r"|(?:v2\.?0|v1\.?0|PlasmaSurvNet|KAN|HistGBDT|Ridge).{0,10}(?:对比|比较|MAE|AUC|C-Index|指标|误差|提升|哪个好)"
    r"|model\s+(?:benchmark|comparison|metrics)",
    re.I,
)


def route_initial_query(app, question: str):
    """Return a single proactive tool call dict when the user's intent is unambiguously live/site-specific."""
    if not isinstance(question, str) or not question.strip():
        return None
    q = question.strip()

    # 0. Explicit data coverage, system health, model benchmarks, or offline KB troubleshooting/SOP queries
    if _COVERAGE_RE.search(q):
        return dict(name="get_data_coverage", arguments={})
    if _HEALTH_RE.search(q):
        return dict(name="get_system_health_and_diagnostics", arguments={})
    if _BENCHMARK_RE.search(q):
        return dict(name="get_model_benchmarks", arguments={})
    if not _PAST_DATE_RE.search(q) and _KB_RE.search(q):
        return dict(name="search_knowledge_base", arguments={"query": q, "limit": 3})

    # 1. Live dual-output forecast questions (unless asking about a past date or pure conceptual SOP/FMEA)
    if not _PAST_DATE_RE.search(q) and not _CONCEPT_ONLY_RE.search(q) and _LIVE_FORECAST_RE.search(q):
        if re.search(r"\bv1\.?0\b|plasmasurvnet_v1", q, re.I) and not re.search(r"\bv2\.?0\b", q, re.I):
            return dict(name="get_dual_forecast_status", arguments={"model": "plasmasurvnet_v1"})
        return dict(name="get_dual_forecast_status", arguments={})

    # 2. Company live PLC / gun-change records (only when company history store is attached)
    if not getattr(app.state, "history", None):
        return None

    has_observer = getattr(app.state, "field_observer", None) is not None
    models = set(_LIVE_MODEL_IDS_RE.findall(q))
    if (
        len(models) == 1
        and has_observer
        and re.search(r"现在|当前|目前|current|now", q, re.I)
        and re.search(r"寿命|风险|预测|预警|life|risk|predict|warning", q, re.I)
        and not re.search(r"\d\s*月|\d{4}[-/]\d|为什么|为何|比较|对比|算法|解释|why|compar|algorithm|explain", q, re.I)
    ):
        return dict(name="get_live_status", arguments={"model": models.pop().lower()})

    if not _GUN_QUERY_RE.search(q):
        return None
    if re.search(r"\d\s*月|\d{1,4}[-/]\d|什么是|是什么意思|含义|定义|what (?:is|does)|meaning", q, re.I):
        return None

    current = re.search(r"现在|当前|目前|\bcurrent\b|\bnow\b", q, re.I)
    replacement = re.search(r"换枪|更换|change|replacement", q, re.I)
    if current and not replacement:
        if not has_observer or re.search(r"模型|寿命|风险|model|life|risk", q, re.I):
            return None
        return dict(name="get_live_status", arguments={})
    return dict(name="get_gun_change_records", arguments={})
