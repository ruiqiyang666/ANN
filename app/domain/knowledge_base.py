"""100% offline industrial domain knowledge base for Booth 02 / Plasma 2 (HA Plasma Spray).

Zero external network dependencies and zero third-party vector DB requirements.
Provides deterministic, auditable retrieval over verified SOP, FMEA, sensor,
forecast definition, and TRL 4 governance entries so Vega can cite [KB#]
alongside program-verified telemetry [E#].
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class KnowledgeEntry:
    kb_id: str
    category: str
    title_zh: str
    title_en: str
    keywords: tuple[str, ...]
    summary_zh: str
    summary_en: str
    checklist_zh: tuple[str, ...]
    checklist_en: tuple[str, ...]
    source: str

    def to_dict(self, language: str = "zh") -> dict[str, Any]:
        en = language == "en"
        return {
            "kb_id": self.kb_id,
            "category": self.category,
            "title": self.title_en if en else self.title_zh,
            "summary": self.summary_en if en else self.summary_zh,
            "checklist": list(self.checklist_en if en else self.checklist_zh),
            "source": self.source,
        }


ENTRIES: tuple[KnowledgeEntry, ...] = (
    KnowledgeEntry(
        kb_id="KB1",
        category="forecast_definition",
        title_zh="双剩余带电工作时间预测口径与预警门槛",
        title_en="Dual energized working-time forecast definitions and warning threshold",
        keywords=(
            "电极", "剩余", "带电", "工作时间", "工作分钟", "送粉", "速率", "越界", "低压",
            "51", "9.1", "11.1", "150", "2.5", "阈值", "口径", "定义", "停机",
            "electrode", "feed", "working", "energized", "threshold", "rul", "forecast", "eta",
        ),
        summary_zh=(
            "看板围绕两项核心预测输出，均按累计带电工作时长计算（停机期间不扣减寿命）："
            "1) 电极剩余带电时间：距下一件有效喷涂段整件平均电压 < 51 V 的低压产品开工的剩余带电工作时长；"
            "2) 距送粉异常时间：距下一件活动料斗有效喷涂段平均送粉速率 < 9.1 或 > 11.1 g/min 的越界产品开工的剩余带电工作时长。"
            "默认提前预警门槛为 150 工作分钟（2.5 小时），界面在总览以小时显示，实时预测页同时显示小时与分钟。"
        ),
        summary_en=(
            "The dashboard tracks two primary outputs measured strictly in energized working time "
            "(downtime does not consume remaining life): "
            "1) Remaining electrode life: working time until the next low-voltage product (< 51 V effective spray mean) starts; "
            "2) Time to feed anomaly: working time until the next out-of-range feed-rate product (< 9.1 or > 11.1 g/min active hopper mean) starts. "
            "Default warning threshold is 150 working minutes (2.5 h)."
        ),
        checklist_zh=(
            "确认当前设备处于带电有效喷涂状态（未带电停机时读数接近 0 属正常停机，不代表寿命归零）",
            "注意带电工作时长不等同于日历倒计时，换算排班需结合产线实际开机率",
            "任一通道 <= 150 工作分钟（2.5 h）即触发预警，应按对应通道启动人工核查流程",
        ),
        checklist_en=(
            "Verify the gun is energized and actively spraying (near-zero readings when unpowered indicate normal stop)",
            "Working hours are energized runtime, not wall-clock calendar countdowns",
            "Either channel <= 150 working min (2.5 h) activates warning and requires manual verification",
        ),
        source="Phase2 Dual-Output Contract / V7 Model Specification",
    ),
    KnowledgeEntry(
        kb_id="KB2",
        category="fmea_electrode",
        title_zh="电极老化与低压预警现场排查清单（FMEA 参考）",
        title_en="Electrode wear and low-voltage alert inspection checklist (FMEA reference)",
        keywords=(
            "电极", "低压", "电压", "波动", "下降", "换枪", "更换", "冷却水", "电流", "功率",
            "排查", "检查", "FMEA", "维修", "工单", "预警", "报警",
            "voltage", "electrode", "wear", "gun", "cooling", "current", "power", "inspect", "fmea", "alarm",
        ),
        summary_zh=(
            "历史敏感性分析表明，喷枪电压（Voltage）波动增大、冷却水流量（Cooling_water_flow）变化及电流/功率漂移与低压风险高度相关。"
            "电极剩余带电时间触发预警时，需结合现场趋势与点检排除传感器/冷却异常后再决定是否安排换枪工单。"
        ),
        summary_en=(
            "Sensitivity analysis shows Voltage fluctuation, Cooling_water_flow shifts, and Current/Power drift "
            "strongly co-occur with low-voltage risk. Verify trends and cooling/sensor integrity before scheduling gun replacement."
        ),
        checklist_zh=(
            "1. 先核查数据质量与采集链路：确认 Voltage、Current、Power 无坏质量码、冻值或采集断档",
            "2. 查看近 30–60 分钟电压均值与波动趋势：观察有效喷涂段是否持续向 51 V 下限逼近",
            "3. 交叉核对关联参数：检查冷却水流量（L/min）、进出水温度、氩气/氮气流量与电流是否同步异常",
            "4. 核对本周期喷枪累计带电时长与上次换枪记录，确认是否处于电极寿命中后期",
            "5. ME 现场确认后如需更换电极，按流程开具维护工单并在看板 Shadow 反馈栏记录处理结论",
        ),
        checklist_en=(
            "1. Check data quality first: verify Voltage, Current, and Power have no bad quality codes, frozen values, or gaps",
            "2. Review the last 30-60 min Voltage mean and variance for steady drift toward 51 V",
            "3. Cross-check Cooling_water_flow, inlet/outlet water temperatures, Argon/Nitrogen flow, and Current",
            "4. Check cumulative energized hours since the last gun change record",
            "5. After ME on-site confirmation, create an electrode replacement work order and log Shadow feedback",
        ),
        source="TRL 3.09 FMEA Draft / TRL 4 Q2 Sensitivity Analysis",
    ),
    KnowledgeEntry(
        kb_id="KB3",
        category="fmea_feed",
        title_zh="送粉速率异常与料斗排查清单（FMEA 参考）",
        title_en="Feed-rate anomaly and hopper inspection checklist (FMEA reference)",
        keywords=(
            "送粉", "送料", "料斗", "粉盘", "搅拌", "载气", "罐压", "料斗压力", "重量", "清洁",
            "堵塞", "结块", "越界", "波动", "排查", "检查", "FMEA", "报警", "预警",
            "feed", "feedrate", "hopper", "powder", "disk", "stirrer", "carrier", "pressure", "clean", "clog", "fmea",
        ),
        summary_zh=(
            "送粉异常监控目标为活动料斗有效喷涂段平均送粉速率越界（< 9.1 或 > 11.1 g/min）。"
            "双料斗（1/2 号）同一时刻应由单一正送料罐供粉；送粉速率抖动常与料斗压力、载气流量、送粉盘转速、搅拌器状态或粉体余量/结块相关。"
        ),
        summary_en=(
            "Feed anomaly tracks active hopper mean feed rate outside 9.1-11.1 g/min during effective spraying. "
            "Only one active hopper should feed at a time; instability often co-occurs with hopper pressure, carrier gas, powder disk, stirrer, or powder level/clogging."
        ),
        checklist_zh=(
            "1. 确认当前活动料斗（1 号或 2 号罐）：排除双罐同时读数异常或切罐过渡瞬时波动",
            "2. 查看近 30 分钟送粉速率（g/min）是偏低（< 9.1）还是偏高（> 11.1）及波动幅度",
            "3. 联动核查活动罐配套参数：料斗压力（mbar）、载气流量（NLPM）、送粉盘设定（%）、送料系数与搅拌器（%）",
            "4. 检查活动罐料斗重量（kg）余量是否偏低，现场检查管路/喷嘴/粉盘是否存在堵塞或结块迹象",
            "5. ME 现场核实后按需安排料斗清洁或参数核对，并在看板 Shadow 反馈栏记录结果（采纳/延后/忽略）",
        ),
        checklist_en=(
            "1. Confirm the active hopper (Hopper 1 or 2) and rule out transient hopper-switch artifacts",
            "2. Check whether recent Feedrate trends low (< 9.1 g/min), high (> 11.1 g/min), or oscillates",
            "3. Cross-check active hopper Press._Hopper, carrier gas flow, Disk setting, Feed_Factor, and Stirrer",
            "4. Check Weight_Hopper level and inspect powder lines/disk for blockage or caking on site",
            "5. Schedule hopper cleaning if confirmed by ME and record Shadow feedback (accepted/deferred/dismissed)",
        ),
        source="TRL 3.09 FMEA Draft / TRL 4 Q2 Business Workflow",
    ),
    KnowledgeEntry(
        kb_id="KB4",
        category="sensors_contract",
        title_zh="Booth 02 采集点位与 28 项核心仪表参数说明",
        title_en="Booth 02 PLC tags and 28 core instrument channel contract",
        keywords=(
            "测点", "参数", "28", "33", "PLC", "Kepware", "OPC", "料斗", "通道", "传感器", "单位",
            "AirJet", "Gun_Hours", "活动罐", "双通道", "字段",
            "sensor", "channel", "tag", "plc", "opc", "kepware", "unit", "hopper", "28", "33",
        ),
        summary_zh=(
            "现场通过独立映射 PLC 单向复制原设备 PLC 数据（只读，不反向写控制逻辑），共 33 个测点（28 项实时仪表参数 + 5 个扩展状态点）。"
            "28 项含 12 项设备参数（氩气、氮气、冷却气压、电流、功率、电压、冷却水流量/电导率/进出水温、环境氧气）与 8 组双通道料斗/转台参数。"
            "成对料斗参数在展示时按唯一正送料罐统一取值；双罐同时正送料或均未送料时不猜测取值。"
        ),
        summary_en=(
            "A dedicated mirror PLC copies data one-way (read-only, zero write-back to control PLC) across 33 tags "
            "(28 instrument channels + 5 status points): 12 single-channel system parameters and 8 dual-channel hopper/station pairs. "
            "Paired hopper displays follow the single active feeding hopper without guessing."
        ),
        checklist_zh=(
            "未带电停机时电流/电压/功率接近 0 属于正常停机，不是传感器故障",
            "零值是有效读数，仅质量码异常或明确标为 invalid 的样本才视作无效值",
            "换枪计数与枪号切换记录均为数据接收时间，不直接等同于机械换枪完成时刻",
        ),
        checklist_en=(
            "Near-zero Current/Voltage/Power while unpowered is normal downtime, not a fault",
            "Zero is a valid reading; only explicit bad-quality or invalid entries are invalid",
            "PLC gun ID switches and counter resets reflect receipt timestamps, not exact mechanical swap completion",
        ),
        source="Phase2 real_contract.py / TRL 4 Q2 Section A",
    ),
    KnowledgeEntry(
        kb_id="KB5",
        category="data_quality_boundary",
        title_zh="数据中断、异常质量与只读安全边界",
        title_en="Data gaps, quality anomalies, and read-only safety boundary",
        keywords=(
            "断档", "缺失", "中断", "质量", "坏点", "冻值", "时钟", "离线", "断网", "只读",
            "控制", "PLC", "安全", "超时", "回退", "熔断",
            "gap", "missing", "quality", "frozen", "clock", "offline", "readonly", "control", "timeout", "safety",
        ),
        summary_zh=(
            "ANN 看板严格运行在只读监测与人工决策辅助边界内：不改变 PLC 控制逻辑、不自动停机、不自动调参；原 PLC 越限报警与人工点检始终作为安全兜底。"
            "遇到上游采集断档、坏质量码、未带电或历史采样不足时，系统不伪造/插补预测值，而是暂停输出并提示明确原因；插件模型推理带超时熔断保护，超时不拖垮看板。"
        ),
        summary_en=(
            "The dashboard operates strictly within a read-only advisory boundary: it never alters PLC control or stops production. "
            "Native PLC alarms and manual inspections remain the safety fallback. During gaps, bad quality, unpowered states, "
            "or insufficient history, predictions pause transparently rather than fabricating numbers, and external models run under timeout isolation."
        ),
        checklist_zh=(
            "先用系统健康检查确认采集连接、数据索引状态、模型推理耗时与超时计数",
            "若采集断档或质量码异常，优先联系 IT / 仪表维护排查 Kepware 与映射 PLC 链路",
            "若模型推理超时熔断触发，检查本地模型进程与显存/CPU 负载，必要时回退上一个已校验版本",
        ),
        checklist_en=(
            "Inspect system health first for collector state, index status, model latency, and timeout count",
            "For gaps or bad quality codes, notify IT / instrumentation to inspect Kepware and mirror PLC",
            "If model timeout circuit breaker triggers, check model worker resources or roll back to prior verified version",
        ),
        source="TRL 3.09 / TRL 4 Q3 Risk Controls",
    ),
    KnowledgeEntry(
        kb_id="KB6",
        category="trl4_workflow",
        title_zh="TRL 4 报警响应流程与 Shadow 人工闭环规范",
        title_en="TRL 4 alarm response workflow and Shadow feedback governance",
        keywords=(
            "TRL", "TRL4", "流程", "响应", "报警", "工单", "关闭", "Shadow", "反馈", "采纳",
            "延后", "忽略", "ME", "维护", "角色", "职责", "班次", "简报", "审计",
            "trl", "trl4", "workflow", "alarm", "workorder", "shadow", "feedback", "me", "maintenance", "audit",
        ),
        summary_zh=(
            "标准现场报警响应链路为：接收报警（ME）→ 确认设备（ME）→ 查看趋势（ME）→ 现场检查（ME）→ 开工单（仅电极更换）/ 安排清洁（料斗送粉）→ 处理（ME 或维护）→ 关闭与记录。"
            "团队日常按报警触发查看并每日巡检看板 3 次；每次预警可在看板 Shadow 反馈栏记录“已采纳 / 延后复核 / 暂忽略（误报）”及备注，自动写入本地 SQLite 审计台账用于 TRL 4 评审导出。"
        ),
        summary_en=(
            "Standard site alarm workflow: Receive alarm (ME) -> Confirm equipment (ME) -> Inspect trends (ME) -> "
            "On-site check (ME) -> Create work order (electrode swap) / schedule hopper cleaning -> Execute (ME or Maintenance) -> Close & log. "
            "Shadow feedback (accepted / deferred / dismissed) is persisted in the local SQLite audit ledger for TRL 4 review export."
        ),
        checklist_zh=(
            "ME 工程师负责接报、核查趋势与现场初检，必要时安排料斗清洁",
            "维护工程师（Maintenance）负责依据确认后的工单执行电极更换",
            "处理或核查后务必在看板记录 Shadow 反馈与简短现场结论，沉淀误报/真实异常统计台账",
        ),
        checklist_en=(
            "ME reviews alarms, checks trends/site condition, and coordinates hopper cleaning",
            "Maintenance Engineer executes electrode replacement against confirmed work orders",
            "Record Shadow feedback and brief findings after every alarm review to build TRL 4 accuracy records",
        ),
        source="TRL 4 Q2 Section C / Q3 Governance",
    ),
    KnowledgeEntry(
        kb_id="KB7",
        category="model_scope",
        title_zh="模型适用范围、已知局限与重训触发条件",
        title_en="Model operating scope, known limitations, and retraining triggers",
        keywords=(
            "适用范围", "局限", "限制", "工况", "启停", "高负载", "低负载", "换枪初期", "重训",
            "漂移", "误报", "漏报", "验收", "V7", "V7.2", "V8", "独立测试",
            "scope", "limitation", "retrain", "drift", "false positive", "false negative", "validation",
        ),
        summary_zh=(
            "当前模型面向 Booth 02 / Plasma 2 正常带电生产阶段的维护建议参考，尚未跨设备推广；"
            "启停过渡、高低负载、维护模式及换枪后初期等工况仍待持续现场验证。"
            "模型更新触发参考：新增 >= 3 个完整电极周期（含 >= 2 次寿命末期）后启动重训评估，不启用无审批自动上线，发布须人工验证与签认。"
        ),
        summary_en=(
            "Current models serve Booth 02 / Plasma 2 normal energized production as advisory aids only. "
            "Startup/shutdown, high/low load, maintenance mode, and post-swap early phases require ongoing field validation. "
            "Retraining evaluation is triggered after >= 3 new complete cycles (including >= 2 end-of-life events), with manual approval before release."
        ),
        checklist_zh=(
            "不要将实验/研究展示阶段模型的剩余时长直接当作绝对故障时刻",
            "换枪初期或异常启停阶段出现短期预测抖动时，应结合实测曲线与现场工艺状态综合判断",
            "发现明显误报或漏报案例时，记录时间戳、周期号与现场实情供后续迭代复盘",
        ),
        checklist_en=(
            "Treat research/advisory forecasts as planning aids rather than exact failure guarantees",
            "Interpret early post-swap or startup/shutdown fluctuations alongside raw sensor trends",
            "Log timestamps, cycle IDs, and actual outcomes for any suspected false positives or misses",
        ),
        source="TRL 4 Q2 Section B & E / Q3 Section A",
    ),
)

_TOKEN_RE = re.compile(r"[a-z0-9_.\-]+|[\u4e00-\u9fff]{2,}", re.I)


def _query_terms(query: str) -> list[str]:
    text = (query or "").strip().lower()
    if not text:
        return []
    terms: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        terms.append(tok)
        if re.fullmatch(r"[\u4e00-\u9fff]+", tok) and len(tok) > 2:
            for i in range(len(tok) - 1):
                terms.append(tok[i : i + 2])
    return list(dict.fromkeys(terms))


def search_knowledge(query: str, *, category: str | None = None, limit: int = 3, language: str = "zh") -> list[dict[str, Any]]:
    """Deterministic offline keyword + n-gram search over verified Booth 02 knowledge."""
    terms = _query_terms(query)
    q_low = (query or "").strip().lower()
    scored: list[tuple[float, KnowledgeEntry]] = []
    for entry in ENTRIES:
        if category and category != "all" and entry.category != category:
            continue
        blob = " ".join(
            [
                entry.title_zh,
                entry.title_en,
                entry.summary_zh,
                entry.summary_en,
                " ".join(entry.checklist_zh),
                " ".join(entry.checklist_en),
            ]
        ).lower()
        score = 0.0
        for kw in entry.keywords:
            kw_low = kw.lower()
            if kw_low in q_low:
                score += 4.0 if len(kw_low) >= 2 else 1.5
        for term in terms:
            if term in entry.title_zh.lower() or term in entry.title_en.lower():
                score += 2.5
            elif term in blob:
                score += 1.0
        if not terms:
            score = 1.0
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda item: (-item[0], item[1].kb_id))
    return [entry.to_dict(language=language) for _, entry in scored[: max(1, min(limit, len(ENTRIES)))]]


def get_checklist_for_channel(channel: str = "both", language: str = "zh") -> list[dict[str, Any]]:
    """Return structured FMEA + governance checklists for voltage, feed, or both."""
    wanted = {
        "voltage": ("KB2", "KB6"),
        "electrode": ("KB2", "KB6"),
        "feed": ("KB3", "KB6"),
        "feedrate": ("KB3", "KB6"),
        "data_quality": ("KB5", "KB4"),
    }.get((channel or "both").lower(), ("KB2", "KB3", "KB6"))
    by_id = {e.kb_id: e for e in ENTRIES}
    return [by_id[k].to_dict(language=language) for k in wanted if k in by_id]


def list_catalog(language: str = "zh") -> list[dict[str, Any]]:
    return [e.to_dict(language=language) for e in ENTRIES]
