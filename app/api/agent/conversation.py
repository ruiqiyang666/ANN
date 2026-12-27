"""Short-lived server-owned query memory; assistant prose is never evidence."""

import json
import re
import secrets
import time
from collections import OrderedDict
from threading import Lock

import pandas as pd


class QueryMemory:
    def __init__(self, capacity=128, ttl=1800):
        self.capacity, self.ttl = capacity, ttl
        self.entries = OrderedDict()
        self.lock = Lock()

    @staticmethod
    def scope(context, fingerprint):
        return (
            context.get("auth_user"),
            context.get("scope"),
            context.get("device_id"),
            context.get("session_id"),
            context.get("simulation_model"),
            fingerprint,
        )

    def get(self, token, context, fingerprint):
        with self.lock:
            value = self.entries.get(token) if isinstance(token, str) else None
            if not value or time.monotonic() - value[0] > self.ttl:
                return None
            if value[1] != self.scope(context, fingerprint):
                return None
            return dict(value[2])

    def put(self, context, fingerprint, query):
        token = secrets.token_hex(24)
        with self.lock:
            now = time.monotonic()
            for key, value in list(self.entries.items()):
                if now - value[0] > self.ttl:
                    del self.entries[key]
            self.entries[token] = (now, self.scope(context, fingerprint), dict(query))
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return token


SHIFTS = (
    (r"前一天|上一天|previous day|day before", -1),
    (r"后一天|下一天|next day|following day", 1),
    (r"上周|前一周|previous week|last week", -7),
)
COMPARE = r"对比|比较|比一下|相比|compare|versus|\bvs\b"
# "那电流呢？", "换成功率", "what about current?": same conditions, other parameters.
# Only these explicit forms; a fresh question naming a parameter is planned afresh.
SWITCH = r"^\s*(?:那么?|换成|改成|改看|what about|how about)\s*(.{1,24}?)\s*(?:呢|怎么样|如何)?\s*[？?。.!！]?\s*$"
SWITCH_TAIL = r"^\s*(.{1,24}?)\s*呢\s*[？?。.!！]?\s*$"


def mentioned_fields(text):
    """Parameter keys named in free text, longest names first ("喷枪电压" before "电压")."""
    from api.agent.tools import ALIASES, _alias

    rest, found = _alias(text), []
    for alias in sorted(ALIASES, key=len, reverse=True):
        if alias and alias in rest:
            found.append(ALIASES[alias])
            rest = rest.replace(alias, " ")
    return list(dict.fromkeys(found))


def _shift(period, days):
    return {
        key: (pd.Timestamp(period[key]) + pd.Timedelta(days=days)).isoformat(timespec="seconds")
        for key in ("start", "end")
    }


def resolve_followup(question, previous):
    """Resolve only explicit relative requests; all final arguments still pass tool validation.

    A query is {fields, start, end, scope, baseline?}: start/end is the main period and
    an optional baseline is the period it is compared with.
    """
    if not previous or re.search(r"20\d{2}[-/年]|\d{1,2}月\d", question):
        return None
    query = dict(previous)
    changed = False
    shift = next((d for pattern, d in SHIFTS if re.search(pattern, question, re.I)), None)
    if shift is not None and query.get("start") and query.get("end"):
        changed = True
        main = {k: query[k] for k in ("start", "end")}
        if re.search(COMPARE, question, re.I):
            # "与前一天对比": keep this day and compare it with the shifted one.
            query["baseline"] = _shift(main, shift)
        else:
            query.update(_shift(main, shift))
            if query.get("baseline"):
                query["baseline"] = _shift(query["baseline"], shift)
    if re.search(r"只看带电|仅带电|带电时段|energized only", question, re.I):
        changed = True
        query["scope"] = "energized"
    elif re.search(r"全部工况|全部记录|all records", question, re.I):
        changed = True
        query["scope"] = "all"
    match = re.match(SWITCH, question, re.I) or re.match(SWITCH_TAIL, question)
    fields = mentioned_fields(match[1]) if match and not changed else []
    if fields:
        changed = True
        query["fields"] = fields[:6]
    return query if changed else None


# "当前的数据是什么情况": small models answered with the page sample instead of the dataset.
SCOPE_QUESTION = (
    r"^\s*(?:当前|现在|目前|全部|所有|这些|你的)?\s*(?:有|的)?\s*(?:哪些)?\s*(?:实测)?数据"
    r"(?:是|有|的)?(?:什么|哪些|怎样|怎么样)?(?:情况|概况|范围|内容)?\s*[？?。.!！]?\s*$"
    r"|^\s*(?:what|which) (?:instrument )?data (?:is there|is available|do you have)\s*[?.]?\s*$"
)


def scope_tool(question):
    """A plain question about the dataset itself starts from its coverage."""
    if re.search(SCOPE_QUESTION, question, re.I):
        return dict(name="get_data_coverage", arguments={})
    return None


def instruction(query):
    return "\n上一轮服务器保存的查询条件（不是查询结果；本轮必须重新查询）：" + json.dumps(
        query, ensure_ascii=False
    )


def followup_tool(question, query):
    """Execute unambiguous relative requests with server-owned conditions."""
    if not query or not query.get("fields") or not all(query.get(k) for k in ("start", "end")):
        return None
    # A new explicit date request must be planned afresh by the model.
    if re.search(r"20\d{2}[-/年]|\d{1,2}月\d", question):
        return None
    args = {k: query[k] for k in ("fields", "start", "end")}
    args["scope"] = query.get("scope", "all")
    if query.get("baseline"):
        args.update(
            baseline_start=query["baseline"]["start"], baseline_end=query["baseline"]["end"]
        )
        return dict(name="compare_periods", arguments=args)
    return dict(name="get_parameter_statistics", arguments=args)
