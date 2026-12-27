"""Program-computed comparisons, daily rankings and event context."""

import math

import pandas as pd


def analysis_specs():
    from api.agent.tools import _schema, TIME_START, TIME_END, TIME_HINT, SCOPE

    fields = {"type": "array", "items": {"type": "string"}, "description": "1–6 个参数键"}
    return [
        _schema(
            "compare_periods",
            "比较两个时段同参数、同工况的均值与差值、变化百分比；差值由程序计算。",
            dict(
                fields=fields,
                start=TIME_START,
                end=TIME_END,
                baseline_start=TIME_START,
                baseline_end=TIME_END,
                scope=SCOPE,
            ),
            ("fields", "start", "end", "baseline_start", "baseline_end"),
        ),
        _schema(
            "rank_parameter_days",
            "按某参数的均值、最大值、最小值或波动排名日期，适合查哪天最高/波动最大。"
            "不给 start/end 时排名全部数据。",
            dict(
                field={"type": "string"},
                start={"type": "string", "description": "可选，起点，" + TIME_HINT},
                end={"type": "string", "description": "可选，终点，" + TIME_HINT},
                scope=SCOPE,
                metric={"type": "string", "enum": ["mean", "max", "min", "std"]},
                order={"type": "string", "enum": ["desc", "asc"]},
                limit={"type": "integer", "description": "前几名，最多10"},
            ),
            ("field",),
        ),
        _schema(
            "compare_event_context",
            "比较异常片段前、片段内和片段后的参数统计；只说明伴随变化，不证明故障原因。",
            dict(
                fields=fields,
                start=TIME_START,
                end=TIME_END,
                scope=SCOPE,
                minutes={"type": "integer", "description": "前后各取多少分钟，1–60，默认5"},
            ),
            ("fields", "start", "end"),
        ),
    ]


class AnalysisTools:
    def tool_compare_periods(
        self, context, fields, start, end, baseline_start, baseline_end, scope="all"
    ):
        from api.agent.tools import _round, FIELDS

        current = self.tool_get_parameter_statistics(context, fields, start, end, scope)
        baseline = self.tool_get_parameter_statistics(
            context, fields, baseline_start, baseline_end, scope
        )
        changes = {}
        for key, stats in current["stats"].items():
            a, b = stats["mean"], baseline["stats"][key]["mean"]
            valid = a is not None and b is not None and math.isfinite(a) and math.isfinite(b)
            changes[key] = dict(
                unit=FIELDS[key]["unit"],
                mean=_round(a),
                baseline_mean=_round(b),
                difference=_round(a - b) if valid else None,
                percent_change=_round((a - b) / abs(b) * 100) if valid and b else None,
            )
        return dict(
            start=current["start"],
            end=current["end"],
            scope=scope,
            baseline_start=baseline["start"],
            baseline_end=baseline["end"],
            current={k: v for k, v in current.items() if k != "links"},
            baseline={k: v for k, v in baseline.items() if k != "links"},
            changes=changes,
            note="差值=当前均值−基准均值；百分比以基准均值绝对值为分母，基准为0或缺数据时不计算。",
            links=current["links"] + baseline["links"],
        )

    def tool_rank_parameter_days(
        self,
        context,
        field,
        start=None,
        end=None,
        scope="all",
        metric="mean",
        order="desc",
        limit=5,
    ):
        from api.agent.tools import _field, _scope, _limit, _round, _link, FIELDS, ToolError

        field = _field(field)
        if metric not in ("mean", "max", "min", "std") or order not in ("asc", "desc"):
            raise ToolError("metric/order 无效")
        manifest = self._ready()
        a, b = self._range(start or manifest["start"], end or manifest["end"], max_days=None)
        # Whole recorded days from the cached daily table; the range picks days by date.
        table = self._days(field, a, b, _scope(scope))
        rows = [
            dict(date=day, value=float(row[metric]), count=int(row["count"]))
            for day, row in table.iterrows()
            if math.isfinite(row[metric])
        ]
        rows.sort(key=lambda r: ((-r["value"] if order == "desc" else r["value"]), r["date"]))
        selected = rows[: _limit(limit, 5, 10)]
        selected = [dict(r, value=_round(r["value"])) for r in selected]
        return dict(
            field=field,
            unit=FIELDS[field]["unit"],
            start=a,
            end=b,
            scope=scope,
            metric=metric,
            order=order,
            days=len(rows),
            ranking=selected,
            links=[
                _link(
                    FIELDS[field]["name"] + " " + r["date"],
                    max(a, r["date"] + "T00:00:00"),
                    min(b, r["date"] + "T23:59:59"),
                    [field],
                )
                for r in selected[:3]
            ],
        )

    def tool_compare_event_context(self, context, fields, start, end, scope="all", minutes=5):
        from api.agent.tools import _limit, iso

        a, b = self._range(start, end)
        span = pd.Timedelta(minutes=_limit(minutes, 5, 60))
        first, last = (
            pd.Timestamp(self.store.manifest["start"]),
            pd.Timestamp(self.store.manifest["end"]),
        )
        ranges = {
            "before": (
                max(first, pd.Timestamp(a) - span),
                pd.Timestamp(a) - pd.Timedelta(seconds=1),
            ),
            "event": (pd.Timestamp(a), pd.Timestamp(b)),
            "after": (pd.Timestamp(b) + pd.Timedelta(seconds=1), min(last, pd.Timestamp(b) + span)),
        }
        result = dict(
            start=a,
            end=b,
            scope=scope,
            periods={},
            links=[],
            caution="前后参数变化只表示关联；停机、工况变化和采集断档都可能影响比较，不证明故障原因。",
        )
        for label, (left, right) in ranges.items():
            if left > right:
                result["periods"][label] = None
                continue
            stats = self.tool_get_parameter_statistics(
                context, fields, iso(left), iso(right), scope
            )
            result["links"].extend(stats.pop("links"))
            result["periods"][label] = stats
        return result
