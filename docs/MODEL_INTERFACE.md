# 模型接入接口规范（Model Integration Interface）

`Dashboard` 分支只包含看板应用、接口适配层与运维脚本，**不包含训练数据集与模型权重**。算法模型（例如 `main` 分支的 V7 / V7.2 / V7.3 或后续 V8）通过本文档定义的标准契约接入看板，实现算法与前端展示解耦。

---

## 1. 核心双输出定义

看板当前围绕**两路独立的剩余带电工作时间**进行展示（停机不扣减工作时长）：

| 通道键 | 业务目标 | 单件异常判据（参考 `main` 分支） | 单位 |
| --- | --- | --- | --- |
| `voltage` | 距**下一件低压产品开工**的剩余带电工作时间 | 有效喷涂段整件平均电压 `< 51 V` | `working_min`（带电工作分钟） |
| `feed` | 距**下一件送粉越界产品开工**的剩余带电工作时间 | 活动料斗有效喷涂段平均送粉速率 `< 9.1` 或 `> 11.1 g/min` | `working_min`（带电工作分钟） |

> 说明：
> - 单位为**带电工作分钟**时，由于停机时长未知，看板不再强行将其换算为日历钟表时刻；若旧模型返回 `clock_unit: "calendar_min"`，看板自动兼容显示“自然分钟”及预计开工时刻。
> - 现场 40 次点火 / 80 工作小时上限仍由现场独立计数与人工规则把关，模型输出仅作只读预警参考。

---

## 2. Python 接入协议（推荐）

算法适配器只需实现 [app/inference/model_interface.py](../app/inference/model_interface.py) 中的 `DualForecastPredictor` 协议：

```python
from datetime import datetime
from inference.model_interface import (
    ChannelForecast,
    DualForecastPredictor,
    DualForecastResult,
    VOLTAGE_TARGET,
    FEED_TARGET,
)

class MyV72Adapter:
    model_name = "booth2_v72_working_min"

    def predict(self, *, cycle_id, as_of: datetime, recent_rows, completed_products=None) -> DualForecastResult:
        # 1. 从 recent_rows（28路秒级读数）与 completed_products 计算特征并推理
        # 2. 返回标准化双通道结果
        return DualForecastResult(
            status="ok",
            cycle_id=cycle_id,
            last_processing_at=as_of.isoformat(),
            requested_as_of=as_of.isoformat(),
            voltage=ChannelForecast(
                prediction_target=VOLTAGE_TARGET,
                predicted_remaining_min=142.5,
                clock_unit="working_min",
                alarm_triggered=True,
                alarm_latched=True,
                model_id="v72_voltage",
                model_version="V7.2",
            ),
            feed=ChannelForecast(
                prediction_target=FEED_TARGET,
                predicted_remaining_min=210.0,
                clock_unit="working_min",
                alarm_triggered=False,
                alarm_latched=False,
                model_id="v7_feed",
                model_version="V7",
            ),
        )
```

---

## 3. HTTP JSON 响应契约（`/api/real/field-snapshot?model=booth2_display`）

前端看板组件 `booth2_view.js` 与总览页读取 `inference.booth2` 对象，标准 JSON 结构如下：

```json
{
  "model_id": "booth2_display",
  "status": "ok",
  "reason": "现场加工预测",
  "booth2": {
    "cycle_id": "L018",
    "last_processing_at": "2026-12-16T08:30:00+08:00",
    "requested_as_of": "2026-12-16T08:30:05+08:00",
    "data_mode": "external_inputs",
    "model_status": "research_display",
    "data_age_seconds": 5.0,
    "stale": false,
    "clock_unit": "working_min",
    "voltage": {
      "prediction_target": "next_single_low_voltage_product_start",
      "predicted_remaining_min": 142.5,
      "clock_unit": "working_min",
      "status": "ready",
      "processing_eligible": true,
      "warning_threshold_min": 150.0,
      "predicted_alarm_offset_min": -7.5,
      "alarm_triggered": true,
      "alarm_latched": true,
      "first_alarm_at": "2026-12-16T08:20:00+08:00",
      "notification_id": "V-L018-001",
      "published_failures": 0,
      "model_id": "v72_voltage",
      "model_version": "V7.2"
    },
    "feed": {
      "prediction_target": "next_single_feed_outside_product_start",
      "predicted_remaining_min": 210.0,
      "clock_unit": "working_min",
      "status": "ready",
      "processing_eligible": true,
      "warning_threshold_min": 150.0,
      "predicted_alarm_offset_min": 60.0,
      "alarm_triggered": false,
      "alarm_latched": false,
      "first_alarm_at": null,
      "notification_id": null,
      "published_failures": 0,
      "model_id": "v7_feed",
      "model_version": "V7"
    }
  }
}
```

### 支持的状态码（`status`）
- `ok`：加工中且两路预测有效；
- `unpowered`：设备未带电（`Current <= 100 A` 或 `Power <= 5 kW`）；
- `idle`：已带电但未处于连续加工（转台转速 `<= 50 rpm`）；
- `paused_stale`：停机/暂停后展示上次有效预测，且距今已超过 30 秒；
- `waiting_samples` / `waiting_history` / `waiting_cycle`：等待有效读数、历史档案同步或喷枪周期登记；
- `model_unavailable`：未挂载模型权重（看板自动降级展示“待模型接入”，不报错崩溃）；
- `offline` / `stalled` / `error`：采集离线、数据停更或推理异常。

---

## 4. 无模型本地演示模式（Mock Mode）
本地调试看板 UI 时，无需任何数据集或 `.joblib` 权重，直接以 `PHASE2_LOCAL_MODE=mock` 启动 `local/local_server.py`，内置的 `MockDualPredictor` 会按上述契约持续返回 28 路模拟读数与双剩余带电工作分钟预测。
