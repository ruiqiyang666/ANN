"""Curated read-only tools for the panel agent; results stay compact for local models.

Every tool reads the same stores as the dashboard pages, so the agent never sees
numbers the operator cannot open. Tools return {"error": ...} instead of raising,
letting the model correct its arguments. Navigation links are attached by the
tools themselves, never written by the model.
"""

import json
import math
import re

import pandas as pd
from fastapi import HTTPException

from domain.real_contract import REAL_FIELDS, REAL_KEYS
from domain.real_data import iso
from api.agent.analysis_tools import AnalysisTools, analysis_specs

FIELDS = {f["key"]: f for f in REAL_FIELDS}
SCOPES = ("all", "energized", "feeder1", "feeder2")
MAX_SPAN_DAYS = 31
TIME_HINT = (
    "仪器本地时间，格式 YYYY-MM-DDTHH:MM:SS；仅给日期时，起点取当天 00:00:00，终点取 23:59:59"
)
SCOPE_HINT = "all=全部记录；energized=带电（Current>100 A）；feeder1/feeder2=对应料斗活动送料"


def _alias(text):
    return re.sub(r"[\s_.\-]", "", text).lower()


# Small models also send display names ("喷枪电压") or loose keys ("feedrate1").
ALIASES = {_alias(k): k for k in FIELDS} | {_alias(f["name"]): f["key"] for f in REAL_FIELDS}
ALIASES |= {
    _alias(name): key
    for name, key in {
        "电压": "Voltage",
        "电流": "Current",
        "功率": "Power",
        "氩气": "Argon",
        "氮气": "Nitrogen",
        "电导率": "Conductivity",
        "水流量": "Cooling_water_flow",
        "入口温度": "Cooling_water_inlet_temp.",
        "进水温度": "Cooling_water_inlet_temp.",
        "出口温度": "Cooling_water_outlet_temp.",
        "出水温度": "Cooling_water_outlet_temp.",
        "氧气": "O2_Sensor",
    }.items()
}


# Paired feeder inputs need their number; name both choices instead of guessing.
def _paired():
    paired = {}
    for f in REAL_FIELDS:
        if f["key"][-2:] in ("_1", "_2"):
            paired.setdefault(_alias(f["key"][:-2]), []).append(f["key"])
            if f["name"][-2:] in (" 1", " 2"):
                paired.setdefault(_alias(f["name"][:-2]), []).append(f["key"])
    return paired


PAIRED = _paired()


class ToolError(Exception):
    """Argument problems the model can fix; reported back as the tool result."""


def _round(value, digits=3):
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return value


def _field(value):
    if not isinstance(value, str):
        raise ToolError("参数键需为字符串")
    key = value if value in FIELDS else ALIASES.get(_alias(value))
    if key:
        return key
    choices = PAIRED.get(_alias(value))
    if choices:
        raise ToolError(f"{value} 有两路，请指定 {' 或 '.join(dict.fromkeys(choices))}")
    raise ToolError(f"未知参数键 {value!r}；可用键见系统说明中的参数表")


def _fields(value, maximum):
    if isinstance(value, str) and value.strip().startswith("["):
        # Small models sometimes send the array JSON-encoded as a string.
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if isinstance(value, str):
        value = [part.strip() for part in re.split(r"[,，、;；]", value) if part.strip()]
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise ToolError(f"fields 需为 1–{maximum} 个参数键")
    return list(dict.fromkeys(_field(k) for k in value))


def _time(value, end=False, year=None):
    """Parse instrument-local time; a bare month-day takes the data's single year."""
    if not isinstance(value, str) or not value.strip():
        raise ToolError("缺少时间；" + TIME_HINT)
    text = re.sub(r"(\d{4})\s*年\s*", r"\1-", value.strip())
    text = re.sub(
        r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?", lambda m: f"{int(m[1])}-{int(m[2])}", text
    )
    text = text.replace("/", "-")
    if re.fullmatch(r"\d{1,2}-\d{1,2}(?:[ T].*)?", text):
        if year is None:
            raise ToolError(f"{value!r} 缺少年份；" + TIME_HINT)
        text = f"{year}-{text}"
    text = text.replace(" ", "T")
    date_only = re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", text)
    try:
        stamp = pd.Timestamp(text)
    except (ValueError, TypeError, OverflowError):
        raise ToolError(f"无法解析时间 {value!r}；" + TIME_HINT)
    if pd.isna(stamp) or stamp.tzinfo is not None:
        raise ToolError(f"无法解析时间 {value!r}；" + TIME_HINT)
    if end and date_only:
        stamp += pd.Timedelta(hours=23, minutes=59, seconds=59)
    return stamp.floor("s")


def _scope(value):
    if value in (None, ""):
        return "all"
    if value not in SCOPES:
        raise ToolError(f"scope 只能为 {list(SCOPES)}")
    return value


def _limit(value, default, maximum):
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ToolError("limit 需为整数")
    return max(1, min(maximum, number))


def _stats(item):
    return {k: _round(item.get(k)) for k in ("count", "min", "max", "mean", "std")}


QUALITY_LABELS = dict(invalid="无效值", zero="全零", gap="断档")
PREDICTION_LABELS = {
    "rul_hours": ("剩余带电寿命（小时）", None),
    "rul_interval_hours": ("剩余寿命范围（小时）", None),
    "rul_pieces": ("剩余可加工件数", None),
    "rul_interval_pieces": ("剩余件数范围", None),
    "gun_health": ("喷枪健康评分（0–100）", None),
    "tank_health": ("料斗健康评分（0–100）", None),
    "pressure_now": ("当前料斗压力（bar）", None),
    "pressure_60s": ("60 秒后料斗压力预测（bar）", None),
    "pressure_trend": ("料斗压力趋势", None),
    "anomaly_type": ("当前异常判断", None),
    "anomaly_probability": ("当前异常概率", "%"),
    "next_anomaly_type": ("未来 5 分钟最可能的异常", None),
    "anomaly_300s_probability": ("未来 5 分钟异常概率", "%"),
    "predicted_anomaly_eta_s": ("预计异常发生（秒后）", None),
    "warning_level": ("预警级别", None),
    "warning_reasons": ("预警原因", None),
    "root_candidates": ("原因候选参数", None),
    "model_name": ("模型", None),
}


def _name(key):
    return FIELDS[key]["name"] if key in FIELDS else key


def _label_time(value):
    return str(value).replace("T", " ")[5:16]


def _date_ranges(dates):
    """Collapse consecutive ISO dates into 'start~end' strings."""
    ranges = []
    for value in sorted(dates):
        day = pd.Timestamp(value)
        if ranges and day - ranges[-1][1] == pd.Timedelta(days=1):
            ranges[-1][1] = day
        else:
            ranges.append([day, day])
    return [
        a.date().isoformat() if a == b else f"{a.date().isoformat()}~{b.date().isoformat()}"
        for a, b in ranges
    ]


def _span_label(fields, start, end):
    """Distinct labels per range, so links from several queries are all kept."""
    name = _name(fields[0]) + ("等" if len(fields) > 1 else "")
    days = start[5:10] if start[:10] == end[:10] else f"{start[5:10]}~{end[5:10]}"
    return f"{name} {days}"


def _link(label, start, end, fields=None):
    return dict(kind="data", label=label, start=start, end=end, fields=fields or [])


def _schema(name, description, properties=None, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": list(required),
            },
        },
    }


TIME_ARGUMENTS = ("start", "end", "baseline_start", "baseline_end", "date", "time")
TIME_START = {"type": "string", "description": "起点，" + TIME_HINT}
TIME_END = {"type": "string", "description": "终点，" + TIME_HINT}
SCOPE = {"type": "string", "enum": list(SCOPES), "description": SCOPE_HINT}

SPECS = [
    _schema(
        "get_data_coverage",
        "实测数据覆盖范围：总起止时间、有记录的日期区间、带电时间最长/越界最多/无效值最多的日期排名；"
        "给出 date 时另返回该日的记录小时、带电小时、越界样本和无效值。"
        "回答'有哪些日期''哪天开机最久'或确定查询时间段前先调用。",
        {"date": {"type": "string", "description": "可选，查看某一天，格式 YYYY-MM-DD"}},
    ),
    _schema(
        "get_instrument_snapshot",
        "某一秒的28项实测读数、阈值检查结果，以及此前60秒每个参数的均值/最小/最大。"
        "不给时间时使用当前页面所选样本。",
        {"time": {"type": "string", "description": "可选，" + TIME_HINT}},
    ),
    _schema(
        "get_parameter_statistics",
        "时间段内1–6个参数的统计（样本数、最小、最大、均值、标准差、无效值）及参数间相关系数。"
        "可跨越全部数据；超过 31 天时按整日汇总。",
        {
            "fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "参数键，1–6个",
            },
            "start": TIME_START,
            "end": TIME_END,
            "scope": SCOPE,
        },
        ("fields", "start", "end"),
    ),
    _schema(
        "get_parameter_trend",
        "时间段内1–6个参数随时间的变化，按等长时段汇总均值/最小/最大，用于描述上升、下降、波动或停机。"
        "排查原因时可一次传入电气、冷却、送料等多个相关参数。可跨越全部数据（如'8月到10月'），超过 31 天时按整日汇总。",
        {
            "fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "参数键，1–6个",
            },
            "start": TIME_START,
            "end": TIME_END,
            "scope": SCOPE,
            "buckets": {"type": "integer", "description": "分段数，4–48，默认24"},
        },
        ("fields", "start", "end"),
    ),
    _schema(
        "find_threshold_events",
        "时间段内按公司标注阈值统计的越界情况：各规则的越界样本数与片段数，以及最长的若干越界片段。"
        "越界不等于产品不合格或已确认故障。",
        {
            "start": TIME_START,
            "end": TIME_END,
            "field": {"type": "string", "description": "可选，只看某个参数键"},
            "direction": {"type": "string", "enum": ["all", "low", "high"]},
            "limit": {"type": "integer", "description": "返回片段数，默认8，最多20"},
        },
        ("start", "end"),
    ),
    _schema(
        "get_data_quality",
        "时间段内的数据质量问题：无效值、全零读数和采集断档，含汇总与明细。",
        {
            "start": TIME_START,
            "end": TIME_END,
            "category": {"type": "string", "enum": ["all", "invalid", "zero", "gap"]},
            "limit": {"type": "integer", "description": "返回明细数，默认8，最多20"},
        },
        ("start", "end"),
    ),
    _schema(
        "get_threshold_rules",
        "公司标注表中的工艺阈值规则：参数、下限、上限、适用状态和说明。",
    ),
    _schema(
        "find_gun_change_candidates",
        "从实测数据推断可能的换枪时间：同一电流设定下稳态电压持续下台阶（新枪电压偏低）的时间点及前后电压。"
        "这是启发式推断，不是维修记录；回答'什么时候换过枪''上次换枪'时调用。",
    ),
    _schema(
        "get_gun_usage_periods",
        "按换枪推断点把全部实测数据分成使用时段：每段起止、累计带电小时、稳态电压首末值与变化、典型电流。"
        "回答'喷枪用了多久''自上次换枪以来带电多久、电压怎么变'时调用。"
        "换枪点是推断；带电小时只描述历史使用，不是剩余寿命。",
    ),
    _schema(
        "get_day_summary",
        "某一天的运行概况：记录与带电小时及前 7 个有记录日的带电均值、带电时电压/电流/功率统计、"
        "越界最多的规则、无效值/全零/断档，以及当天的换枪候选。不给 date 时为数据最后一天。"
        "回答'某天运行情况怎么样''最新一天巡检'时优先调用。",
        {"date": {"type": "string", "description": "可选，YYYY-MM-DD"}},
    ),
    _schema(
        "get_equipment_status",
        "总览中所选设备的当前读数与模型预测。只有第一台设备接入了模拟数据，其余设备没有数据。",
        {
            "device_id": {
                "type": "string",
                "enum": ["sim-spray-01", "spray-02", "spray-03", "spray-04"],
                "description": "可选，默认当前对话所选设备",
            }
        },
    ),
    _schema(
        "get_dual_forecast_status",
        "查询当前双剩余带电工作时间预测（PlasmaSurvNet v2.0 / v1.0：电极剩余带电时间、25%–75% 区间、距送粉异常时间、150 工作分钟风险概率与预警状态）、"
        "关键实时传感器读数及近 60 秒变化。问当前剩余时间、风险概率、是否报警或切换查看 v1.0 / v2.0 输出时优先调用。",
        {
            "model": {
                "type": "string",
                "description": "可选：active（默认 PlasmaSurvNet v2.0）、plasmasurvnet_v1（PlasmaSurvNet v1.0）或 booth2_display",
            }
        },
    ),
    _schema(
        "get_model_benchmarks",
        "查询训练工作台已验证的模型评测基准（PlasmaSurvNet v2.0、V2 三架构融合、KAN-LiquidSDE、KAN-WaveConformer、KAN-HierSSM、PlasmaSurvNet v1.0 与 HistGBDT / Ridge 对照基线），"
        "包含留出测试与跨周期 MAE、C-Index、150m AUC 与召回率。问各模型成绩对比、v2.0 与 v1.0 差距或相对基线提升时调用。",
        {
            "model": {
                "type": "string",
                "description": "可选，按模型名或 ID 过滤（如 v2.0 / v1.0 / ensemble / histgbdt）",
            },
            "task": {
                "type": "string",
                "enum": ["all", "electrode", "feed"],
                "description": "可选，默认 all",
            },
        },
    ),
    _schema(
        "get_alarm_and_shadow_summary",
        "查询本地 SQLite 审计与 TRL 4 Shadow 人工反馈台账：采纳/延后/忽略次数、最近反馈记录与系统操作审计摘要。",
        {
            "limit": {
                "type": "integer",
                "description": "返回最近记录条数，默认 8，最多 20",
            }
        },
    ),
    _schema(
        "get_system_health_and_diagnostics",
        "查询系统各子模块健康状态：采集连接、历史数据索引与存储容量、模型隔离运行器延迟与超时计数、认证状态。"
        "排查是否传感器/采集异常或系统卡顿时调用。",
    ),
    _schema(
        "search_knowledge_base",
        "检索 100% 离线工艺与维护知识库（SOP、双预测口径、33 测点说明、FMEA 电极与送粉排查清单、TRL 4 报警闭环流程、模型适用范围）。"
        "回答排查步骤、规范口径、FMEA 或 TRL 流程问题时调用。",
        {
            "query": {"type": "string", "description": "中文或英文检索关键词"},
            "category": {
                "type": "string",
                "enum": [
                    "all",
                    "forecast_definition",
                    "fmea_electrode",
                    "fmea_feed",
                    "sensors_contract",
                    "data_quality_boundary",
                    "trl4_workflow",
                    "model_scope",
                ],
                "description": "可选分类过滤，默认 all",
            },
            "limit": {"type": "integer", "description": "返回条目数，默认 3，最多 7"},
        },
        ("query",),
    ),
    _schema(
        "draft_inspection_checklist",
        "结合当前双预测实时状态与 FMEA 规程，生成只读的现场检查清单与工单/Shadow 反馈草稿（仅供人工参考与确认，不执行控制动作）。",
        {
            "channel": {
                "type": "string",
                "enum": ["auto", "voltage", "feed", "both"],
                "description": "排查通道：auto 自动按当前预警选择，或指定 voltage / feed / both",
            }
        },
    ),
]


SPECS.extend(analysis_specs())


class AgentTools(AnalysisTools):
    def __init__(self, app):
        self.app = app

    @property
    def store(self):
        return self.app.state.real_data

    @property
    def monitor(self):
        return self.app.state.real_monitor

    def specs(self, context):
        equipment = context.get("scope") == "equipment"
        result = [
            spec
            for spec in SPECS
            if equipment or spec["function"]["name"] != "get_equipment_status"
        ]
        if getattr(self.app.state, 'field_observer', None) is not None:
            result.append(_schema('get_live_status', '公司现场当前读数、采集连接与实时模型推理状态。停机或输入不足时无预测输出。',
                {'model': {'type':'string','enum':['active','electrode','life','life_tree','life_gru','life_fusion'],'description':'默认 active'}}))
        if getattr(self.app.state, 'history', None):
            result.append(_schema('get_gun_change_records',
                '查询公司PLC枪号切换及点火次数、Gun_Hours计数重置的原始记录。换枪、枪号、点火计数问题优先使用。'
                '枪号切换与计数重置是不同时间，均为接收时间，不等于机械更换完成时间；单独重置不证明换枪。',
                {'start':TIME_START,'end':TIME_END,'limit':{'type':'integer','minimum':1,'maximum':100,'description':'默认最近20条'}}))
        return result

    def tool_get_gun_change_records(self, context, start=None, end=None, limit=20):
        from domain.gun_records import gun_records
        from domain.history_index import local_ms
        history=getattr(self.app.state,'history',None)
        if not history: raise ToolError('未配置PLC历史库')
        try:
            a=local_ms(start,'Asia/Shanghai') if start else None
            b=local_ms(end,'Asia/Shanghai') if end else None
            if end and len(end)==10: b+=24*3600_000
            if a is not None and b is not None and a>=b: raise ValueError('起点必须早于终点')
            if isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=100:raise ValueError('limit须为1–100')
        except (ValueError,TypeError) as exc: raise ToolError(str(exc)) from None
        coverage=history[0].summary()
        if b is not None and coverage['first_ms'] is not None and b<=coverage['first_ms']:
            raise ToolError('指定时段早于PLC历史覆盖；请调用find_gun_change_candidates查询旧CSV的换枪候选，不能据此断言没有换枪。')
        return gun_records(history[0],a,b,limit)

    def tool_get_live_status(self, context, model='active'):
        observer=getattr(self.app.state,'field_observer',None)
        if observer is None:raise ToolError('现场采集未配置')
        if model not in ('active','electrode','life','life_tree','life_gru','life_fusion'):raise ToolError('未知现场模型')
        snapshot=observer.snapshot(model);inference=snapshot.get('inference') or {}
        prediction=inference.get('life') or inference.get('electrode') or inference.get('outputs')
        prediction=prediction if inference.get('status')=='ok' and snapshot['connected'] else None
        risk_fields={'voltage':('Voltage','电压'),'feedrate':('feedrate','送料量'),'hopper_pressure':('hopper_pressure','料斗压力')}
        risks=[dict(field=risk_fields[k][0],label=risk_fields[k][1],unit='',metric='probability',value=v)
               for k,v in (prediction or {}).get('risk_by_type',{}).items() if k in risk_fields and isinstance(v,(int,float)) and math.isfinite(v)]
        values={v['key']:v['value'] for v in snapshot['values']}
        gate=[values.get(k) for k in ('Current','Power','Station_1','Station_2','Feedrate_1','Feedrate_2')]
        valid=all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in gate)
        operating=('offline' if not snapshot['connected'] else 'unknown' if not valid else 'unpowered' if not(gate[0]>100 and gate[1]>5)
                   else 'processing' if ((gate[2]>50)^(gate[3]>50)) and ((gate[4]>0)^(gate[5]>0)) else 'powered_not_confirmed')
        return dict(source='company_kepware_live',timestamp=snapshot.get('generated_at'),connected=snapshot['connected'],gun_id=snapshot.get('gun_id'),model_id=model,
                    gun_counters=snapshot.get('gun_counters'),
                    operating_state=operating,
                    inference_status=inference.get('status'),reason=inference.get('reason'),needed_seconds=inference.get('needed'),
                    readings={v['key']:dict(value=v['value'],unit=v['unit'],quality=v['quality'],last_change=v['received_at']) for v in snapshot['values']},
                    prediction=prediction,prediction_risks=risks)

    def call(self, name, arguments, context):
        handler = getattr(self, "tool_" + name, None)
        if handler is None or name not in {s["function"]["name"] for s in self.specs(context)}:
            return dict(error=f"没有名为 {name} 的工具")
        if not isinstance(arguments, dict):
            return dict(error="参数必须为 JSON 对象")
        try:
            arguments, assumed = self._data_year(arguments, context)
            result = handler(context, **arguments)
            if assumed and "error" not in result:
                result = dict(result, year_assumed=assumed)
            if "error" not in result:
                query = {k: result[k] for k in ("start", "end", "scope") if k in result}
                if result.get("baseline_start"):
                    query["baseline"] = dict(
                        start=result["baseline_start"], end=result["baseline_end"]
                    )
                keys = arguments.get("fields") or (
                    [arguments["field"]] if arguments.get("field") not in (None, "", "all") else []
                )
                if keys:
                    query["fields"] = _fields(keys, 6)
                if arguments.get("date") and result.get("day_detail"):
                    date = result["day_detail"]["date"]
                    query.update(start=date + "T00:00:00", end=date + "T23:59:59")
                if query.get("start") and query.get("end"):
                    context["last_query"] = query
            return result
        except ToolError as exc:
            return dict(error=str(exc))
        except TypeError as exc:
            return dict(error=f"参数不正确：{exc}")
        except HTTPException as exc:
            return dict(error=str(exc.detail))

    # ---- helpers over the real-data store ----

    def _ready(self):
        status = self.store.status()
        if not status["ready"]:
            raise ToolError(f"实测数据尚未就绪：{status['message']}")
        return self.store.manifest

    def _data_year(self, arguments, context):
        """Questions without a year mean the data's year; models often guess another one."""
        question = context.get("question") or ""
        if re.search(r"(?<!\d)(19|20)\d{2}(?!\d)", question):
            return arguments, None
        try:
            year = self._year()
        except ToolError:
            return arguments, None
        if year is None:
            return arguments, None
        changed = dict(arguments)
        for key in TIME_ARGUMENTS:
            value = arguments.get(key)
            match = isinstance(value, str) and re.match(r"\s*((?:19|20)\d{2})(?=\s*[-/年])", value)
            if match and int(match[1]) != year:
                changed[key] = str(year) + value.strip()[4:]
        if changed == arguments:
            return arguments, None
        return changed, f"问题未写年份，已按实测数据年份 {year} 查询"

    def _year(self):
        """The data's year when it is a single one, for dates given without a year."""
        manifest = self._ready()
        first, last = manifest["start"][:4], manifest["end"][:4]
        return int(first) if first == last else None

    def _year_hint(self, stamp):
        """Models fill a missing year with a guess; suggest the same day in the data years."""
        manifest = self._ready()
        first, last = pd.Timestamp(manifest["start"]), pd.Timestamp(manifest["end"])
        if first.year <= stamp.year <= last.year:
            return ""
        for year in range(first.year, last.year + 1):
            try:
                moved = stamp.replace(year=year)
            except ValueError:
                continue
            if first.normalize() <= moved <= last:
                years = str(first.year) if first.year == last.year else f"{first.year}–{last.year}"
                return (
                    f"；实测数据在 {years} 年，用户没写年份时请改用 {moved.date().isoformat()} 重试"
                )
        return ""

    def _range(self, start, end, max_days=MAX_SPAN_DAYS):
        manifest = self._ready()
        year = self._year()
        a, b = _time(start, year=year), _time(end, end=True, year=year)
        first, last = pd.Timestamp(manifest["start"]), pd.Timestamp(manifest["end"])
        if a > b:
            raise ToolError("起点不得晚于终点")
        if b < first or a > last:
            raise ToolError(
                f"时间段不在数据范围 {iso(first)} — {iso(last)} 内" + self._year_hint(a)
            )
        a, b = max(a, first), min(b, last)
        if max_days and b - a > pd.Timedelta(days=max_days):
            raise ToolError(
                f"该查询单次最长 {max_days} 天；长期变化请用 get_parameter_trend、get_parameter_statistics 或 rank_parameter_days"
            )
        return iso(a), iso(b)

    def gap_query(self, question, fields):
        """A query for parameters the model discussed without querying them.

        A question about the selected sample reads that second. Otherwise the period
        comes from dates written in the question (full dates, month-days or bare
        months) and spans all data when there are none; the tool still validates it.
        """
        manifest = self._ready()
        if re.search(r"样本|这一秒|此刻|当前读数|this sample|this second", question, re.I):
            return dict(name="get_instrument_snapshot", arguments={})
        year = self._year()
        stamps = []
        for match in re.finditer(
            r"((?:20\d{2})\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2})|(\d{1,2})\s*月(?:\s*(\d{1,2})\s*[日号])?",
            question,
        ):
            try:
                if match[1]:
                    day = _time(match[1])
                    stamps.append((day, day))
                elif year is not None:
                    month = pd.Timestamp(year=year, month=int(match[2]), day=1)
                    if match[3]:
                        day = month.replace(day=int(match[3]))
                        stamps.append((day, day))
                    else:
                        stamps.append((month, month + pd.offsets.MonthEnd(0)))
            except (ToolError, ValueError):
                continue
        start = iso(stamps[0][0]) if stamps else manifest["start"]
        end = (
            iso(stamps[-1][1] + pd.Timedelta(hours=23, minutes=59, seconds=59))
            if stamps
            else manifest["end"]
        )
        scope = "energized" if re.search(r"带电|energi[sz]ed", question, re.I) else "all"
        return dict(
            name="get_parameter_trend",
            arguments=dict(fields=list(fields)[:6], start=start, end=end, scope=scope, buckets=12),
        )

    def _recorded_day(self, date):
        """The ISO date if it has records, else a hint naming the neighbouring days."""
        days = [d["date"] for d in self.store.overview()["days"] if d["rows"]]
        stamp = _time(date, year=self._year())
        wanted = stamp.date().isoformat()
        if wanted in days:
            return wanted
        hint = self._year_hint(stamp)
        if not hint:
            before = [d for d in days if d < wanted][-1:]
            after = [d for d in days if d > wanted][:1]
            hint = "；相邻的有记录日期：" + "、".join(before + after) if before or after else ""
        raise ToolError(f"{wanted} 没有记录" + hint)

    # ---- tools ----

    def tool_get_data_coverage(self, context, date=None):
        manifest = self._ready()
        overview = self.store.overview()
        day = None
        if date:
            wanted = self._recorded_day(date)
            day = next(d for d in overview["days"] if d["date"] == wanted)
        totals = overview["totals"]

        # Rankings are computed here: small models misread long tables. Each entry names
        # its quantity, so counts and hours are never confused.
        def ranked(key, name):
            top = sorted(overview["days"], key=lambda d: -d[key])[:5]
            value = (lambda v: _round(v / 3600, 1)) if key == "energized" else int
            return [{"date": d["date"], name: value(d[key])} for d in top if d[key]]

        return dict(
            start=overview["start"],
            end=overview["end"],
            files=overview["file_count"],
            recorded_hours=_round(totals["rows"] / 3600, 1),
            energized_hours=_round(totals["energized_rows"] / 3600, 1),
            gap_count=totals["gap_count"],
            days_recorded=len(overview["days"]),
            top_energized_days=ranked("energized", "energized_hours"),
            top_threshold_sample_days=ranked("threshold_samples", "threshold_samples"),
            top_invalid_value_days=ranked("invalid_cells", "invalid_cells"),
            sources=[
                dict(id=s["id"], start=s["start"], end=s["end"])
                for s in self.monitor.sources()["sources"]
            ],
            date_ranges_with_records=_date_ranges([d["date"] for d in overview["days"]]),
            date_range_count=len(_date_ranges([d["date"] for d in overview["days"]])),
            day_detail=None
            if day is None
            else dict(
                date=day["date"],
                recorded_hours=_round(day["rows"] / 3600, 1),
                energized_hours=_round(day["energized"] / 3600, 1),
                threshold_samples=day["threshold_samples"],
                invalid_cells=day["invalid_cells"],
            ),
            notes=manifest.get("notes", [])[:2],
        )

    def tool_get_instrument_snapshot(self, context, time=None):
        self._ready()
        source = context.get("source")
        if time:
            stamp = iso(_time(time, year=self._year()))
            covering = [
                s["id"]
                for s in self.monitor.sources()["sources"]
                if s["start"] <= stamp <= s["end"]
            ]
            if not covering:
                raise ToolError("该时间不在任何数据来源范围内，可先调用 get_data_coverage")
            source = source if source in covering else covering[0]
        else:
            stamp = context.get("time")
        snapshot = self.monitor.snapshot(source, stamp)
        window = pd.DataFrame(snapshot["window"]["rows"])
        summary = {}
        for key in REAL_KEYS:
            values = pd.to_numeric(window[key], errors="coerce").dropna()
            summary[key] = (
                [
                    _round(float(values.mean()), 2),
                    _round(float(values.min()), 2),
                    _round(float(values.max()), 2),
                ]
                if len(values)
                else None
            )
        row = snapshot["row"]
        return dict(
            timestamp=snapshot["timestamp"][:19],
            source=snapshot["source"]["id"],
            state=dict(energized=row["energized"], feeder1=row["feeder1"], feeder2=row["feeder2"]),
            readings={key: _round(value, 3) for key, value in snapshot["inputs"].items()},
            window_60s=dict(
                legend="每个参数为 [均值, 最小, 最大]",
                continuous=snapshot["window"]["continuous"],
                count=snapshot["window"]["count"],
                values=summary,
            ),
            threshold_exceeded=[
                dict(
                    field=c["field"],
                    label=c["label"],
                    value=c["value"],
                    low=c["low"],
                    high=c["high"],
                )
                for c in snapshot["checks"]
                if c["exceeded"]
            ],
            invalid_fields=snapshot["invalid_fields"],
            links=[
                _link(
                    "查看这一分钟",
                    snapshot["window"]["start"],
                    snapshot["window"]["end"],
                    ["Voltage", "Current", "Power"],
                )
            ],
        )

    def _span(self, start, end):
        """A range of any length; long ones are answered from whole-day aggregates."""
        a, b = self._range(start, end, max_days=None)
        return a, b, pd.Timestamp(b) - pd.Timestamp(a) > pd.Timedelta(days=MAX_SPAN_DAYS)

    def _days(self, key, a, b, scope):
        table = self.store.daily_stats(key, scope)
        return table[(table.index >= a[:10]) & (table.index <= b[:10])]

    def tool_get_parameter_statistics(self, context, fields, start, end, scope="all"):
        keys = _fields(fields, 6)
        a, b, long = self._span(start, end)
        if long:
            return self._daily_statistics(keys, a, b, _scope(scope))
        result = self.store.analysis(a, b, tuple(keys), _scope(scope))
        output = dict(
            start=a,
            end=b,
            scope=_scope(scope),
            rows=result["rows"],
            stats={s["field"]: dict(_stats(s), invalid=s["invalid"]) for s in result["stats"]},
        )
        if len(keys) > 1:
            output["correlation"] = {
                f"{keys[i]}~{keys[j]}": _round(result["correlation"][i][j], 3)
                for i in range(len(keys))
                for j in range(i + 1, len(keys))
            }
        output["links"] = [_link(_span_label(keys, a, b), a, b, keys)]
        return output

    def _daily_statistics(self, keys, a, b, scope):
        stats = {}
        for key in keys:
            table = self._days(key, a, b, scope)
            n = int(table["count"].sum())
            if not n:
                stats[key] = dict(count=0, min=None, max=None, mean=None, std=None)
                continue
            mean = float((table["count"] * table["mean"]).sum() / n)
            # Pooled population deviation from the per-day moments.
            square = float((table["count"] * (table["std"] ** 2 + table["mean"] ** 2)).sum() / n)
            stats[key] = _stats(
                dict(
                    count=n,
                    min=float(table["min"].min()),
                    max=float(table["max"].max()),
                    mean=mean,
                    std=math.sqrt(max(0.0, square - mean**2)),
                )
            )
        return dict(
            start=a,
            end=b,
            scope=scope,
            days_with_records=len(self._days(keys[0], a, b, scope)),
            stats=stats,
            method="超过 31 天时按整日汇总：首尾两天按全天计入，不计算相关系数和无效值。",
            links=[_link(_span_label(keys, a, b), a, b, keys)],
        )

    def _daily_trend(self, keys, a, b, scope, count):
        first, last = pd.Timestamp(a[:10]), pd.Timestamp(b[:10])
        width = ((last - first).days + 1) / count
        tables = {key: self._days(key, a, b, scope) for key in keys}
        rows = []
        for i in range(count):
            left = first + pd.Timedelta(days=math.ceil(i * width))
            right = first + pd.Timedelta(days=math.ceil((i + 1) * width) - 1)
            if right < left:
                continue
            entry = dict(start=left.date().isoformat(), end=right.date().isoformat())
            for key, table in tables.items():
                part = table[(table.index >= entry["start"]) & (table.index <= entry["end"])]
                n = int(part["count"].sum())
                entry.setdefault("n", n)
                entry[key] = (
                    [
                        _round(float((part["count"] * part["mean"]).sum() / n), 2),
                        _round(float(part["min"].min()), 2),
                        _round(float(part["max"].max()), 2),
                    ]
                    if n
                    else None
                )
            rows.append(entry)
        return dict(
            start=a,
            end=b,
            scope=scope,
            bucket_days=_round(width, 1),
            legend="每段为 [均值, 最小, 最大]（按整日汇总）；n=该段记录数，n=0 表示没有记录",
            buckets=rows,
            links=[_link(_span_label(keys, a, b), a, b, keys)],
        )

    def tool_get_parameter_trend(self, context, fields, start, end, scope="all", buckets=24):
        keys = _fields(fields, 6)
        a, b, long = self._span(start, end)
        count = _limit(buckets, 24, 48) if buckets else 24
        # Keep the result under the size the model is shown.
        count = max(4, min(count, 24 if len(keys) > 3 else 48))
        if long:
            output = self._daily_trend(keys, a, b, _scope(scope), min(count, 24))
            whole = self._daily_statistics(keys, a, b, _scope(scope))
            return output | {"stats": whole["stats"], "method": whole["method"]}
        frame = self.store.frame(a, b, keys, _scope(scope))
        # Whole-period figures must not be inferred by averaging bucket means:
        # buckets may contain different numbers of valid observations.
        stats = {}
        for key in keys:
            values = frame[key].dropna()
            stats[key] = _stats(dict(count=len(values), min=values.min(), max=values.max(),
                                     mean=values.mean(), std=values.std(ddof=0)))
        span = (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() + 1
        width = span / count
        rows = []
        if not frame.empty:
            offsets = (frame.timestamp - pd.Timestamp(a)).dt.total_seconds()
            frame = frame.assign(_bucket=(offsets // width).clip(upper=count - 1).astype(int))
            grouped = frame.groupby("_bucket")
        for i in range(count):
            bucket_start = pd.Timestamp(a) + pd.Timedelta(seconds=i * width)
            entry = dict(start=iso(bucket_start.floor("s")))
            group = grouped.get_group(i) if not frame.empty and i in grouped.groups else None
            entry["n"] = 0 if group is None else len(group)
            for key in keys:
                values = None if group is None else group[key].dropna()
                entry[key] = (
                    [
                        _round(float(values.mean()), 2),
                        _round(float(values.min()), 2),
                        _round(float(values.max()), 2),
                    ]
                    if values is not None and len(values)
                    else None
                )
            rows.append(entry)
        return dict(
            start=a,
            end=b,
            scope=_scope(scope),
            stats=stats,
            bucket_seconds=_round(width, 1),
            legend="stats 是整个查询时段的统计；buckets 每段为 [均值, 最小, 最大]；n=该段记录数，n=0 表示没有记录（停机或断档）",
            buckets=rows,
            links=[_link(_span_label(keys, a, b), a, b, keys)],
        )

    def tool_find_threshold_events(
        self, context, start, end, field="all", direction="all", limit=8
    ):
        a, b = self._range(start, end)
        field = "all" if field in (None, "", "all") else _field(field)
        if field != "all" and field not in {r["field"] for r in self.store.annotations}:
            raise ToolError("该参数没有阈值规则，可先调用 get_threshold_rules")
        if direction not in (None, "", "all", "low", "high"):
            raise ToolError("direction 只能为 all/low/high")
        summary = self.store.anomaly_summary(a, b, "all")
        page = self.store.annotated_event_page(a, b, field, direction or "all", 0, 500)
        episodes = sorted(page["rows"], key=lambda r: -r["count"])[: _limit(limit, 8, 20)]
        # With a field filter, report only that field so totals cannot be mixed up.
        rules = [r for r in summary["rules"] if r["samples"] and field in ("all", r["field"])]
        output = dict(start=a, end=b, recorded_samples=summary["rows"])
        if field == "all":
            output["samples_outside_any_rule"] = summary["affected_rows"]
        return output | dict(
            rules=[
                dict(
                    field=r["field"],
                    label=r["label"],
                    low=r["low"],
                    high=r["high"],
                    samples_outside=r["samples"],
                    episodes=r["episodes"],
                )
                for r in rules
            ],
            episodes_total=page["total"],
            longest_episodes=[
                dict(
                    field=e["field"],
                    direction=e["direction"],
                    limit=e["limit"],
                    start=e["start"][:19],
                    end=e["end"][:19],
                    seconds=e["count"],
                    min=_round(e["min"]),
                    max=_round(e["max"]),
                    mean=_round(e["mean"]),
                )
                for e in episodes
            ],
            caution="阈值越界是瞬时判定，不等于产品不合格或已确认故障。",
            links=[
                _link(
                    f"{_name(e['field'])} {_label_time(e['start'])}",
                    iso(pd.Timestamp(e["start"]) - pd.Timedelta(minutes=2)),
                    iso(pd.Timestamp(e["end"]) + pd.Timedelta(minutes=2)),
                    [e["field"]],
                )
                for e in episodes[:3]
            ],
        )

    def tool_get_data_quality(self, context, start, end, category="all", limit=8):
        a, b = self._range(start, end)
        if category not in (None, "", "all", "invalid", "zero", "gap"):
            raise ToolError("category 只能为 all/invalid/zero/gap")
        result = self.store.data_quality(a, b, category or "all", 0, _limit(limit, 8, 20))
        rows = [
            dict(
                category=r["category"],
                field=r["field"],
                start=str(r["start"])[:19],
                end=str(r["end"])[:19],
                count=r.get("count"),
                missing_seconds=r.get("missing_in_range", r.get("missing")),
                detail=r.get("detail"),
            )
            for r in result["rows"]
        ]
        return dict(
            start=a,
            end=b,
            summary=result["summary"],
            total=result["total"],
            rows=rows,
            legend="invalid=无效数值单元；zero=全零读数样本；gap=采集断档区间",
            links=[
                _link(
                    f"{QUALITY_LABELS.get(r['category'], r['category'])} {_label_time(r['focus_start'])}",
                    r["focus_start"],
                    r["focus_end"],
                    [r["field"]] if r["field"] in FIELDS else ["Voltage", "Current", "Power"],
                )
                for r in result["rows"][:3]
            ],
        )

    def tool_get_threshold_rules(self, context):
        self._ready()
        return dict(
            source="标注.xlsx",
            rules=[
                dict(
                    field=r["field"],
                    name=r.get("name"),
                    unit=r.get("unit"),
                    low=r["low"],
                    high=r["high"],
                    scope=r["scope"],
                    label=r["label"],
                    note=r.get("note"),
                )
                for r in self.store.annotations
            ],
            scope_note="带电暂用 Current > 100 A；活动送料暂用带电且对应 Feedrate > 1 g/min。",
        )

    def tool_find_gun_change_candidates(self, context):
        from domain.briefing import METHOD, STRENGTH, gun_change_candidates

        self._ready()
        changes = gun_change_candidates(self.store)
        return dict(
            # Readings sit under their parameter key, so their units are explicit.
            candidates=[
                dict(date=c['date'],source='plc',**c['record']) if c.get('source')=='plc' else dict(
                    date=c["date"],
                    previous_steady_run_end=c["before_end"],
                    next_steady_run_start=c["after_start"],
                    strength=STRENGTH[c["strength"]],
                    Voltage=dict(
                        before=c["voltage_before"], after=c["voltage_after"], step=c["step_volts"]
                    ),
                    Current=dict(set_point=c["current"]),
                )
                for c in changes
            ],
            latest=changes[-1]["date"] if changes else None,
            method=('现场使用PLC枪号变化和计数记录；旧CSV使用稳态电压推断。稳态段边界不是精确启停时间。'
                    if getattr(self.app.state,'history',None) else METHOD),
            caution="推断结果，需与实际维修记录核对；不能据此推算剩余寿命。",
            links=[
                _link(
                    f"换枪候选 {c['date'][5:]}",
                    c["link"]["start"],
                    c["link"]["end"],
                    c["link"]["fields"],
                )
                for c in changes[-3:]
            ],
        )

    def tool_get_gun_usage_periods(self, context):
        from domain.briefing import gun_usage_periods

        self._ready()
        periods = gun_usage_periods(self.store)
        return dict(
            periods=periods,
            current_period=periods[-1] if periods else None,
            legend="Voltage.first_steady/last_steady=该段首次/末次稳态运行的电压中位数，change=末减首；"
            "energized_hours=该段累计带电小时（Current>100 A）",
            caution="分段边界是换枪推断，不是维修记录；带电小时只描述历史使用，不能推算剩余寿命。",
            links=[
                _link(
                    f"使用时段 {p['start'][5:10]}~{p['end'][5:10]}",
                    p["start"],
                    p["end"],
                    ["Voltage", "Current"],
                )
                for p in periods[-2:]
            ],
        )

    def tool_get_day_summary(self, context, date=None):
        from domain.briefing import day_report, gun_change_candidates

        self._ready()
        days = [d["date"] for d in self.store.overview()["days"] if d["rows"]]
        day = self._recorded_day(date) if date else days[-1]
        report = day_report(self.store, day)
        start, end = f"{day}T00:00:00", f"{day}T23:59:59"
        electrical = ["Voltage", "Current", "Power"]
        energized = self.store.analysis(start, end, tuple(electrical), "energized")
        latest = report["latest"]
        return dict(
            date=day,
            is_last_recorded_day=day == days[-1],
            recorded_hours=latest["recorded_hours"],
            energized_hours=latest["energized_hours"],
            energized_hours_mean_previous_days=report["energized_baseline_hours"],
            previous_days_compared=report["baseline_days"],
            energized_statistics={s["field"]: _stats(s) for s in energized["stats"] if s["count"]},
            threshold_samples=latest["threshold_samples"],
            top_rules=latest["rules"],
            invalid_values=latest["invalid_values"],
            all_zero_rows=latest["zero_rows"],
            gap_count=latest["gaps"],
            gun_change_candidates_this_day=[
                c["date"] for c in gun_change_candidates(self.store) if c["date"] == day
            ],
            note="带电统计只含 Current>100 A 的记录；越界为瞬时判定。",
            links=[_link(f"{day[5:]} 全天", start, end, electrical)],
        )

    def tool_get_equipment_status(self, context, device_id=None):
        if getattr(self.app.state,'field_observer',None) is not None:
            if (device_id or context.get('device_id')) not in (None,'sim-spray-01'):
                return dict(device_id=device_id or context.get('device_id'),data_state='unavailable',readings=None,prediction=None)
            return self.tool_get_live_status(context)
        from api.equipment_context import equipment_context

        device = device_id or context.get("device_id")
        body = dict(
            device_id=device,
            session_id=context.get("session_id") if device == context.get("device_id") else None,
            simulation_model=context.get("simulation_model", "active"),
            maintenance_plans=context.get("maintenance_plans", [])
            if device == context.get("device_id")
            else [],
        )
        current, _ = equipment_context(self.app, body)
        predictions = current.get("predictions") or {}
        # Named, unit-bearing outputs: raw keys such as tank_health were misread by models.
        compact = {}
        for key, (label, kind) in PREDICTION_LABELS.items():
            value = predictions.get(key)
            if value is None or value == []:
                continue
            if kind == "%":
                value = f"{value * 100:.1f}%"
            elif isinstance(value, list):
                value = [_round(v, 1) for v in value]
            else:
                value = _round(value, 2)
            compact[label] = value
        return dict(
            equipment_id=current["equipment_id"],
            data_source=current["data_source"],
            data_state=current["data_state"],
            timestamp=current.get("timestamp"),
            readings={k: _round(v, 3) for k, v in (current.get("readings") or {}).items()},
            prediction_ready=current.get("prediction_ready", False),
            predictions=compact or None,
            simulation_basis=current.get("simulation_basis"),
            user_entered_plans=current.get("user_entered_local_plans", []),
            notes=[
                # The equipment context reports which stream answered; never call recorded rows simulated.
                "第一台设备的数据是 2026-10-27 至 2026-11-01 的实测回放，不是实时产线；预测来自训练截至 2026-10-23 的 28 参数实验模型，"
                "寿命为弱标签估计且系统性偏低，不能作为换枪依据；其余设备没有数据。"
                if current["data_source"] == "recorded_replay"
                else "第一台设备的数据来自模拟，不是实际产线；其余设备没有数据。",
                "维护计划由用户手动录入，不是已核实维修记录。",
            ],
        )

    def tool_get_dual_forecast_status(self, context, model=None):
        mode = getattr(self.app.state, "runtime_mode", "local_replay")
        observer = getattr(self.app.state, "field_observer", None)
        local_mock = getattr(self.app.state, "local_mock", None)
        snap = None
        available_models = []
        if local_mock is not None:
            alt = getattr(local_mock, "alt_predictors", None) or {}
            chosen = model if (model in ("active", "booth2_display") or model in alt) else "active"
            snap = local_mock.snapshot(chosen)
            available_models = [
                {"id": "active", "name": getattr(local_mock.predictor, "model_name", "active")},
                *[{"id": mid, "name": getattr(p, "model_name", mid)} for mid, p in alt.items()],
            ]
        elif observer is not None:
            alt = getattr(getattr(observer, "booth2", None), "alt_runners", None) or {}
            has_adapter = getattr(getattr(observer, "booth2", None), "adapter_runner", None) is not None
            default_id = "active" if has_adapter else "booth2_display"
            chosen = model if (model in ("active", "booth2_display", "electrode", "life") or model in alt) else default_id
            snap = observer.snapshot(chosen)
            if has_adapter:
                ad = observer.booth2.adapter
                alt_ad = getattr(observer.booth2, "alt_adapters", None) or {}
                available_models = [
                    {"id": "active", "name": getattr(ad, "model_name", "active")},
                    *[{"id": mid, "name": getattr(p, "model_name", mid)} for mid, p in alt_ad.items()],
                ]
        if snap is not None:
            inf = snap.get("inference") or {}
            board = inf.get("booth2") or {}
            outputs = inf.get("outputs") or {}
            v_chan = board.get("voltage") or {}
            f_chan = board.get("feed") or {}
            v_min = v_chan.get("predicted_remaining_min")
            if v_min is None and isinstance(outputs.get("rul_hours"), (int, float)):
                v_min = round(float(outputs["rul_hours"]) * 60.0, 1)
            f_min = f_chan.get("predicted_remaining_min")
            if f_min is None and isinstance(outputs.get("feed_remaining_min"), (int, float)):
                f_min = round(float(outputs["feed_remaining_min"]), 1)
            v_hours = _round(v_min / 60.0, 2) if isinstance(v_min, (int, float)) else None
            f_hours = _round(f_min / 60.0, 2) if isinstance(f_min, (int, float)) else None
            v_alert = bool(
                v_chan.get("alarm_latched")
                or v_chan.get("alarm_triggered")
                or (outputs.get("alarm_by_type") or {}).get("voltage")
            )
            f_alert = bool(
                f_chan.get("alarm_latched")
                or f_chan.get("alarm_triggered")
                or (outputs.get("alarm_by_type") or {}).get("feedrate")
            )
            risk_map = outputs.get("risk_by_type") or {}
            v_risk = risk_map.get("voltage")
            f_risk = risk_map.get("feedrate")
            v_risk_pct = _round(float(v_risk) * 100.0, 1) if isinstance(v_risk, (int, float)) else None
            f_risk_pct = _round(float(f_risk) * 100.0, 1) if isinstance(f_risk, (int, float)) else None
            raw_iv = outputs.get("rul_interval_hours")
            v_interval = (
                [_round(float(raw_iv[0]), 2), _round(float(raw_iv[1]), 2)]
                if isinstance(raw_iv, list)
                and len(raw_iv) == 2
                and all(isinstance(x, (int, float)) for x in raw_iv)
                else None
            )
            active_model_name = None
            if local_mock is not None:
                alt = getattr(local_mock, "alt_predictors", None) or {}
                pred = alt.get(snap.get("model_id"), local_mock.predictor)
                active_model_name = getattr(pred, "model_name", None)
            elif observer is not None and getattr(getattr(observer, "booth2", None), "adapter", None) is not None:
                alt_ad = getattr(observer.booth2, "alt_adapters", None) or {}
                pred = alt_ad.get(snap.get("model_id"), observer.booth2.adapter)
                active_model_name = getattr(pred, "model_name", None)
            if not active_model_name:
                active_model_name = (snap.get("model") or {}).get("name") or snap.get("model_id")
            rows = (snap.get("window") or {}).get("rows") or []
            watch_keys = (
                "Voltage",
                "Current",
                "Power",
                "Feedrate_1",
                "Feedrate_2",
                "Press._Hopper_1",
                "Press._Hopper_2",
                "Weight_Hopper_1",
                "Weight_Hopper_2",
                "Cooling_water_flow",
            )
            val_map = {v["key"]: v for v in (snap.get("values") or []) if isinstance(v, dict) and "key" in v}
            readings = {}
            trends_60s = {}
            for key in watch_keys:
                if key in val_map:
                    readings[key] = {
                        "value": _round(val_map[key].get("value"), 2),
                        "unit": val_map[key].get("unit", ""),
                        "quality": val_map[key].get("quality", "good"),
                    }
                series = [r.get(key) for r in rows if isinstance(r, dict) and isinstance(r.get(key), (int, float))]
                if len(series) >= 6:
                    trends_60s[key] = {
                        "start": _round(series[0], 2),
                        "end": _round(series[-1], 2),
                        "change": _round(series[-1] - series[0], 3),
                        "unit": FIELDS[key]["unit"] if key in FIELDS else "",
                    }
            return {
                "timestamp": snap.get("generated_at") or inf.get("timestamp"),
                "connected": bool(snap.get("connected")),
                "cycle_id": board.get("cycle_id") or snap.get("gun_id"),
                "model_id": snap.get("model_id"),
                "model_name": active_model_name,
                "available_models": available_models or None,
                "inference_status": inf.get("status"),
                "warning_threshold_min": 150.0,
                "risk_threshold_pct": 50.0,
                "clock_unit": "working_min",
                "electrode": {
                    "model": v_chan.get("model_version") or v_chan.get("model_id"),
                    "remaining_hours": v_hours,
                    "remaining_working_min": _round(v_min, 1) if isinstance(v_min, (int, float)) else None,
                    "interval_25_75_hours": v_interval,
                    "risk_150m_pct": v_risk_pct,
                    "alert_active": v_alert,
                },
                "feed": {
                    "model": f_chan.get("model_version") or f_chan.get("model_id"),
                    "remaining_hours": f_hours,
                    "remaining_working_min": _round(f_min, 1) if isinstance(f_min, (int, float)) else None,
                    "risk_150m_pct": f_risk_pct,
                    "alert_active": f_alert,
                },
                "warning_reasons": outputs.get("warning_reasons") or [],
                "key_readings": readings,
                "recent_60s_changes": trends_60s,
            }
        # Historical / school replay fallback when no live observer is active
        store_st = self.store.status() if self.store else {"ready": False}
        latest_sample = None
        if store_st.get("ready") and self.monitor is not None:
            try:
                cur = self.monitor.snapshot()
                latest_sample = {
                    "timestamp": cur.get("timestamp"),
                    "source": (cur.get("source") or {}).get("id"),
                }
            except Exception:
                latest_sample = None
        return {
            "runtime_mode": mode,
            "connected": False,
            "inference_status": "historical_only",
            "reason": "当前为历史回放/学校数据中心模式，未连接实时现场采集；可调用 get_day_summary / get_parameter_trend 查询真实历史实测数据。",
            "latest_historical_sample": latest_sample,
            "warning_threshold_min": 150.0,
            "electrode": {"remaining_hours": None, "remaining_working_min": None, "alert_active": False},
            "feed": {"remaining_hours": None, "remaining_working_min": None, "alert_active": False},
        }

    def tool_get_model_benchmarks(self, context, model=None, task="all"):
        from pathlib import Path

        wb_path = Path(__file__).resolve().parents[1].parent / "static" / "research" / "plasmasurvnet-workbench.json"
        if not wb_path.exists():
            return {"error": "未找到训练工作台模型评测文件。"}
        try:
            payload = json.loads(wb_path.read_text(encoding="utf-8"))
        except Exception:
            return {"error": "读取模型评测数据失败。"}
        models = payload.get("models") or []
        q = str(model or "").strip().lower()
        if q:
            filtered = [
                m
                for m in models
                if q in str(m.get("id", "")).lower()
                or q in str(m.get("zh", "")).lower()
                or q in str(m.get("en", "")).lower()
                or q in str(m.get("gen", "")).lower()
            ]
            if filtered:
                models = filtered
        scope = str(task or "all").lower()
        rows = []
        for m in models:
            mt = m.get("metrics") or {}
            entry = {
                "id": m.get("id"),
                "name": m.get("zh"),
                "architecture": m.get("kind_zh"),
                "params": m.get("params"),
                "baseline": bool(m.get("ref")),
            }
            if scope in ("all", "electrode"):
                entry["electrode"] = {
                    "holdout_final1h_mae_min": mt.get("e_h_f60"),
                    "holdout_end2h_mae_min": mt.get("e_h_end120"),
                    "holdout_full_mae_min": mt.get("e_h_full"),
                    "holdout_c_index": mt.get("e_h_c"),
                    "cv_end2h_mae_min": mt.get("e_l_end120"),
                    "cv_full_mae_min": mt.get("e_l_full"),
                    "cv_c_index": mt.get("e_l_c"),
                }
            if scope in ("all", "feed"):
                entry["feed"] = {
                    "holdout_final1h_mae_min": mt.get("f_h_f60"),
                    "holdout_end2h_mae_min": mt.get("f_h_end120"),
                    "holdout_full_mae_min": mt.get("f_h_full"),
                    "holdout_150m_auc": mt.get("f_h_auc"),
                    "holdout_150m_recall_pct": _round(mt["f_h_rec"] * 100.0, 1) if isinstance(mt.get("f_h_rec"), (int, float)) else None,
                    "cv_full_mae_min": mt.get("f_l_full"),
                    "cv_150m_auc": mt.get("f_l_auc"),
                }
            rows.append(entry)
        return {
            "baseline_model": "HistGBDT 树基线",
            "protocol": "严格零泄露评估（因果特征 + 时间留出测试 + 留一跨周期验证）",
            "task": scope,
            "count": len(rows),
            "models": rows,
        }

    def tool_get_alarm_and_shadow_summary(self, context, limit=8):
        audit = getattr(self.app.state, "audit_log", None)
        if audit is None:
            return {"available": False, "message": "本地审计与 Shadow 反馈库未初始化"}
        cap = max(1, min(int(limit or 8), 20))
        summary = audit.summary()
        recent_shadow = audit.recent_shadow(limit=cap)
        recent_events = audit.recent_events(limit=cap)
        return {
            "available": True,
            "summary": summary,
            "recent_shadow_feedback": recent_shadow,
            "recent_audit_events": recent_events,
            "note": "Shadow 反馈由现场人员人工确认录入（accepted=已采纳, deferred=延后复核, dismissed=暂忽略/误报）。",
        }

    def tool_get_system_health_and_diagnostics(self, context):
        mode = getattr(self.app.state, "runtime_mode", "local_replay")
        store_st = self.store.status() if self.store else {"ready": False, "state": "unconfigured"}
        storage = self.store.storage_info() if (self.store and hasattr(self.store, "storage_info")) else None
        observer = getattr(self.app.state, "field_observer", None)
        local_mock = getattr(self.app.state, "local_mock", None)
        runner_diag = None
        if observer is not None and getattr(observer, "booth2", None) is not None and hasattr(observer.booth2, "diagnostics"):
            runner_diag = observer.booth2.diagnostics()
        collector = {
            "mode": mode,
            "connected": bool(local_mock is not None or (observer is not None and observer.snapshot().get("connected"))),
            "live_company": mode == "company",
        }
        return {
            "runtime_mode": mode,
            "collector": collector,
            "data_index": {
                "ready": bool(store_st.get("ready")),
                "state": store_st.get("state"),
                "message": store_st.get("message"),
                "storage": storage,
            },
            "model_runner": runner_diag or {"status": "mock_or_local", "timeouts": 0, "errors": 0},
            "auth_enabled": bool(getattr(self.app.state, "accounts", None) is not None),
        }

    def tool_search_knowledge_base(self, context, query, category="all", limit=3):
        from domain.knowledge_base import search_knowledge

        lang = "en" if str(context.get("language", "")).startswith("en") else "zh"
        cap = max(1, min(int(limit or 3), 7))
        hits = search_knowledge(query, category=category, limit=cap, language=lang)
        return {
            "query": query,
            "category": category,
            "count": len(hits),
            "entries": hits,
            "note": "以上内容来自 100% 离线受控工艺与维护知识库，引用时请标明 [KB编号] 并与实测数据 [E编号] 区分。",
        }

    def tool_draft_inspection_checklist(self, context, channel="auto"):
        from domain.knowledge_base import get_checklist_for_channel

        lang = "en" if str(context.get("language", "")).startswith("en") else "zh"
        live = self.tool_get_dual_forecast_status(context)
        chosen = (channel or "auto").lower()
        if chosen == "auto":
            v_alert = bool((live.get("electrode") or {}).get("alert_active"))
            f_alert = bool((live.get("feed") or {}).get("alert_active"))
            if v_alert and f_alert:
                chosen = "both"
            elif v_alert:
                chosen = "voltage"
            elif f_alert:
                chosen = "feed"
            else:
                chosen = "both"
        guides = get_checklist_for_channel(chosen, language=lang)
        return {
            "advisory_only": True,
            "human_confirmation_required": True,
            "channel": chosen,
            "timestamp": live.get("timestamp"),
            "cycle_id": live.get("cycle_id"),
            "electrode": live.get("electrode"),
            "feed": live.get("feed"),
            "checklists": guides,
            "note": "此检查清单仅为只读人工辅助草稿，不执行任何 PLC 控制；现场核实后可在看板 Shadow 反馈栏确认入库。",
        }
