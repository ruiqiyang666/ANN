"""Overview briefing endpoints: program-computed facts plus an optional Vega note.

The facts come from domain.briefing and never depend on a model. The note is a
short paraphrase of those facts by the local model; its numbers are checked with
the same grounding check as chat answers, and it is dropped when they do not hold
or when it states a cause or fault verdict as fact.
The note takes a slot in the chat queue (one GPU model serves both) and is cached
per dataset, language and model, so reopening Vega does not run the model again.
"""

import json
import secrets

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from api.agent import grounding, loop
from api.agent.control import Interrupted
from api.agent.evidence import causal_claims
from api.chat import status as model_status
from domain.briefing import briefing

NOTE_PROMPT = """你是 Vega，等离子喷涂产线看板的数据助手。下面是程序从实测数据统计出的最新一天简报（JSON）。
用 2–3 句中文给班组长写一段提示：先说这一天总体情况（带电时长与近几日对比），再点出最值得关注的一两个问题。
只能使用 JSON 里的数字和日期，不要编造原因，不要提剩余寿命或预测，不要使用列表、标题或表情符号。"""
NOTE_PROMPT_EN = """You are Vega, the data assistant of a plasma-spray line dashboard. Below is a program-computed
briefing of the latest instrument day (JSON). Write 2–3 sentences for the shift lead: overall picture first
(energized hours versus recent days), then the one or two issues most worth attention. Use only numbers and
dates from the JSON; do not invent causes or predictions; no lists, headings or emoji."""


def _facts(data):
    latest = data["latest"]
    return dict(
        date=latest["date"],
        energized_hours=latest["energized_hours"],
        energized_baseline_hours_previous_days=data["energized_baseline_hours"],
        baseline_days=data["baseline_days"],
        recorded_hours=latest["recorded_hours"],
        samples_outside_thresholds=latest["threshold_samples"],
        rules=latest["rules"],
        invalid_values=latest["invalid_values"],
        all_zero_rows=latest["zero_rows"],
        acquisition_gaps=latest["gaps"],
        possible_gun_change_on_this_day=[
            c for c in data["gun_changes"] if c["date"] == latest["date"]
        ],
    )


def register_briefing(app, preferred, queue):
    notes = {}

    def ready_store():
        store = app.state.real_data
        if not store.status()["ready"]:
            raise HTTPException(503, "实测数据尚未就绪")
        return store

    @app.get("/api/agent/briefing")
    async def get_briefing():
        store = app.state.real_data
        st = store.status()
        if not st["ready"]:
            return {
                "ready": False,
                "available": False,
                "state": st.get("state", "indexing"),
                "message": st.get("message", "实测数据尚未就绪"),
                "gun_changes": [],
                "latest": None,
            }
        data = await run_in_threadpool(briefing, store)
        return {"ready": True, "available": True, **data}

    @app.post("/api/agent/briefing/note")
    async def briefing_note(body: dict | None = None):
        body = body if isinstance(body, dict) else {}
        state = await run_in_threadpool(model_status)
        model = body.get("model") if body.get("model") in state["models"] else preferred
        if not state["connected"] or model not in state["models"]:
            raise HTTPException(503, "本地模型未连接")
        store = ready_store()
        english = body.get("language") == "en"
        key = (store.manifest["fingerprint"], english, model)
        if key in notes:
            return notes[key]
        data = await run_in_threadpool(briefing, store)
        facts = json.dumps(_facts(data), ensure_ascii=False)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": NOTE_PROMPT_EN if english else NOTE_PROMPT},
                {"role": "user", "content": facts},
            ],
            "stream": False,
            "think": False,
            "keep_alive": loop.KEEP_ALIVE,
            "options": {
                # Ollama keys the runner by context size. A different size here
                # reloaded the shared model before the next chat (~5.7s measured).
                "num_ctx": loop.NUM_CTX,
                "num_predict": 320,
                "temperature": 0.2,
                "presence_penalty": loop.SAMPLING["presence_penalty"],
            },
        }

        def ask():
            with loop._open("/api/chat", payload, 90) as response:
                return json.load(response)["message"]["content"].strip()

        try:
            job = queue.reserve(secrets.token_hex(16))
        except ValueError:
            raise HTTPException(429, "AI 请求队列已满，请稍后重试。")
        try:
            await queue.acquire(job)
            text = await run_in_threadpool(ask)
            verification = grounding.verify(text, [facts])
            verification["causal"] = causal_claims(text)
            if verification["unverified"] or verification["causal"]:
                # One correction round, the same as chat answers.
                payload["messages"] += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": loop._revision_note(
                            verification["unverified"], verification["causal"]
                        ),
                    },
                ]
                job.check()
                text = await run_in_threadpool(ask)
                verification = grounding.verify(text, [facts])
                verification["causal"] = causal_claims(text)
        except Interrupted:
            raise HTTPException(503, "AI 正忙，请稍后重试。")
        except (OSError, ValueError, KeyError):
            raise HTTPException(503, "本地模型未返回结果")
        finally:
            job.stop()
            queue.release(job)
        # A briefing note with untraceable numbers or asserted causes is worse than none.
        result = dict(
            text=None if verification["unverified"] or verification["causal"] else text,
            model=model,
            verification=verification,
        )
        if len(notes) >= 16:
            notes.clear()
        notes[key] = result
        return result
