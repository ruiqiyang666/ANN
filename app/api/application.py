"""Application assembly; page and legacy static URLs remain compatible."""

import asyncio
import json
import os
import sys

sys.dont_write_bytecode = True
import torch  # noqa: F401 -- initialize native libraries before NumPy/PyArrow
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from domain.contract import ROOT
from domain.portal_assets import PortalAssets
from api.runtime import create_runtime
from api.security import register_local_guard
from api.data_routes import register_data_routes
from api.live_routes import register_live_routes
from api.simulation_routes import register_simulation_routes
from api.portal import register_portal
from api.chat import register_chat
from api.agent.routes import register_agent

LEGACY_ASSETS = {
    "availability.js": "js/shared/availability.js",
    "chat.css": "css/chat.css",
    "chat.js": "js/pages/chat.js",
    "common.js": "js/shared/common.js",
    "i18n.js": "js/shared/i18n.js",
    "neural_view.js": "js/components/neural_view.js",
    "phase2.css": "css/phase2.css",
    "plotly.min.js": "vendor/plotly.min.js",
    "portal.css": "css/portal.css",
    "portal.js": "js/pages/portal.js",
    "realtime.js": "js/pages/realtime.js",
    "realtime_ann.css": "css/realtime_ann.css",
    "theme.css": "css/theme.css",
    "tokens.css": "css/tokens.css",
    "translations.js": "js/shared/translations.js",
}


def create_app(output, real_data=None, *, demo=False, index_output=None, real28=None, suite=False, electrode=None, life=None,
               survival=None, research=None, runtime_mode=None):
    app = FastAPI(title="Phase2 Local Unified", docs_url=None, redoc_url=None)
    mode = (runtime_mode or os.environ.get("PHASE2_MODE") or "").strip().lower()
    if mode not in ("company", "local_replay", "local_mock"):
        mode = "company" if (suite and os.environ.get("PHASE2_FIELD_LIVE") == "1") else "local_replay"
    app.state.runtime_mode = mode
    app.state.local_mock = None
    dev_reload = (mode != "company") or (os.environ.get("PHASE2_DEV_RELOAD") == "1")
    portal_assets = PortalAssets(ROOT, watch_mtime=dev_reload)
    portal_document = None
    data_documents = {}

    def data_page(name):
        if dev_reload or name not in data_documents:
            document = (ROOT / 'static' / name).read_text(encoding='utf-8')
            if history is not None and name == 'real-data.html':
                document = document.replace('data-page="real-data"', 'data-page="real-data" data-site-history="true"', 1)
            data_documents[name] = portal_assets.render(document)
        return HTMLResponse(data_documents[name], headers={"Cache-Control": "no-store"} if dev_reload else None)

    @app.get('/static/portal-assets/{name}', include_in_schema=False)
    def portal_asset(name: str):
        if name not in portal_assets.bundles and suite:
            # A worker may receive an asset before it has served the page itself.
            suite_page()
        if name not in portal_assets.bundles:
            data_page('real-data.html')
            if history is not None:
                data_page('site-data.html')
        payload = portal_assets.bundles.get(name)
        if payload is None:
            raise HTTPException(404)
        media = 'text/css' if name.endswith('.css') else 'application/javascript'
        return Response(payload, media_type=media,
                        headers={'Cache-Control': 'public, max-age=31536000, immutable'})
    runtime = create_runtime(output)
    app.state.real28 = None
    if real28 is not None:
        # Fail at start-up, not on the first request: a changed or partial bundle must not serve.
        from inference.real28 import Real28Bundle, Real28Service
        from domain.real_contract import REAL_KEYS

        bundle = Real28Bundle(real28)
        bundle.verify()
        if bundle.field_keys != REAL_KEYS:
            raise RuntimeError("The real-28 bundle field order differs from the instrument contract")
        second = None
        if electrode is not None:
            from inference.electrode import ElectrodeBundle

            second = ElectrodeBundle(electrode)
            second.verify()
        third = None
        if life is not None:
            from inference.life import LifeBundle

            third = LifeBundle(life)  # recomputes every origin and compares with the training ledger
            third.verify()
        fourth = None
        if survival is not None:
            from inference.survival import SurvivalBundle

            fourth = SurvivalBundle(survival)  # recomputes a spread of origins and compares with the training ledger
            fourth.verify()
        fifth = None
        if research is not None:
            from inference.research import LedgerBundle

            fifth = LedgerBundle(research)  # recorded held-out predictions of the research candidates
            fifth.verify()
        app.state.real28 = Real28Service(
            bundle, default_segment="normal_20261029" if suite else None, electrode=second, life=third, survival=fourth,
            research=fifth,
        )
    register_local_guard(app, runtime.readiness)
    from api.real_routes import register_real_routes

    index_root = index_output if index_output is not None else runtime.out
    from domain.history_sync import from_environment
    history = from_environment(index_root)
    app.state.history = history
    register_real_routes(app, index_root, real_data)

    field_live = suite and (mode == "company" or os.environ.get("PHASE2_FIELD_LIVE") == "1")
    local_mock = mode == "local_mock"
    # The plant history (read-only API of the data server) is indexed locally when it is configured.
    # A half-made configuration fails here, at start-up; an unreachable API does not: the sync retries.

    if local_mock:
        from pydantic import BaseModel
        from api.local_mock import LocalMockObserver

        mock_observer = LocalMockObserver()
        app.state.local_mock = mock_observer

        class _LocalControl(BaseModel):
            cycle: str | None = None
            fraction: float = 0.9
            playing: bool | None = None
            speed: float | None = None

        @app.get("/api/real/field-snapshot")
        def mock_field_snapshot(model: str = "booth2_display"):
            if model not in ("active", "booth2_display", "unconfigured") and model not in mock_observer.alt_predictors:
                raise HTTPException(422, "Unknown model")
            return mock_observer.snapshot(model)

        @app.get("/api/local/state")
        def mock_local_state():
            return mock_observer.state()

        @app.post("/api/local/control")
        def mock_local_control(body: _LocalControl):
            if body.speed is not None and body.speed not in (1, 5, 10, 30):
                raise HTTPException(422, "Invalid replay speed")
            return mock_observer.control(playing=body.playing, speed=body.speed)

        @app.get("/api/real/stream")
        async def mock_real_stream(
            request: Request,
            model: str = "booth2_display",
            interval: float = Query(1.0, ge=0.5, le=5.0),
            max_events: int | None = Query(default=None, ge=1, le=100),
        ):
            if model not in ("active", "booth2_display", "unconfigured") and model not in mock_observer.alt_predictors:
                raise HTTPException(422, "Unknown model")

            async def event_generator():
                sent = 0
                while True:
                    if await request.is_disconnected():
                        break
                    payload = await run_in_threadpool(mock_observer.snapshot, model)
                    yield f"event: snapshot\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        break
                    await asyncio.sleep(interval)

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

    elif field_live:
        from api.field_inference import FieldObserver

        @app.middleware("http")
        async def field_only(request, call_next):
            if request.url.path.startswith("/api/simulation/sessions"):
                return JSONResponse({"detail": "现场模式不运行历史回放"}, status_code=409)
            return await call_next(request)

        observer = FieldObserver(app.state.real28, history[0] if history else None, index_root / 'live-model-state.json')
        app.state.field_observer = observer
        app.router.add_event_handler("startup", observer.start)
        app.router.add_event_handler("shutdown", observer.close)
        app.add_api_route("/api/real/field-snapshot", observer.snapshot, methods=["GET"])

        @app.get("/api/real/stream")
        async def live_real_stream(
            request: Request,
            model: str = "active",
            interval: float = Query(1.0, ge=0.5, le=5.0),
            max_events: int | None = Query(default=None, ge=1, le=100),
        ):
            async def event_generator():
                sent = 0
                while True:
                    if await request.is_disconnected():
                        break
                    payload = await run_in_threadpool(observer.snapshot, model)
                    yield f"event: snapshot\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        break
                    await asyncio.sleep(interval)

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

    def demo_page():
        if local_mock:
            document = (ROOT / "static" / "field-realtime.html").read_text(encoding="utf-8")
            document = document.replace(
                'data-page="realtime"',
                'data-page="realtime" data-field-live="true" data-local-replay="true" data-runtime-mode="local_mock"',
                1,
            )
            return HTMLResponse(portal_assets.stamp_urls(document))
        if field_live:
            document = (ROOT / "static" / "field-realtime.html").read_text(encoding="utf-8")
            return HTMLResponse(portal_assets.stamp_urls(document))
        # Reuse the complete current panel so the separate presentation cannot drift.
        def asset(path):
            # The modification time keeps presenters' browsers from reusing a stale copy.
            return f"/static/{path}?v={int((ROOT / 'static' / path).stat().st_mtime)}"

        document = (ROOT / "static" / "realtime.html").read_text(encoding="utf-8")
        document = document.replace(
            'data-page="realtime"', 'data-page="realtime" data-demo="true"', 1
        )
        document = document.replace(
            "<head>",
            f'<head>\n<script defer src="{asset("js/components/model_launch.js")}"></script>',
            1,
        )
        document = document.replace(
            "</head>", f'<link rel="stylesheet" href="{asset("css/model-launch.css")}" /></head>', 1
        )
        # After common.js (it reads P2 on load) and before the page script that calls it.
        page_script = '<script defer="" src="/static/js/pages/realtime.js'
        document = document.replace(
            page_script,
            f'<script defer src="{asset("js/components/real28_view.js")}"></script>\n    ' + page_script,
            1,
        )
        launch = (ROOT / "static" / "model-launch.html").read_text(encoding="utf-8")
        if app.state.real28 is not None and app.state.real28.electrode is not None:
            document = document.replace(
                page_script, f'<script defer src="{asset("js/components/electrode_view.js")}"></script>\n    ' + page_script, 1
            )
        if app.state.real28 is not None and app.state.real28.life_models:
            document = document.replace(
                page_script, f'<script defer src="{asset("js/components/life_view.js")}"></script>\n    ' + page_script, 1
            )
            document = document.replace("</head>", f'<link rel="stylesheet" href="{asset("css/life-view.css")}" /></head>', 1)
        return HTMLResponse(document.replace("</body>", launch + "</body>", 1))

    app.add_api_route("/realtime-demo/", demo_page, methods=["GET"], include_in_schema=False)

    def suite_page():
        nonlocal portal_document
        if not dev_reload and portal_document is not None:
            return HTMLResponse(portal_document)
        # The unified dashboard opens on the launch stage and names the stream it shows,
        # so recorded or mock readings are labelled as such from the first paint.
        if local_mock:
            marks = 'data-page="portal" data-field-live="true" data-local-replay="true" data-runtime-mode="local_mock"'
        elif field_live:
            marks = 'data-page="portal" data-field-live="true" data-runtime-mode="company"'
        else:
            marks = 'data-page="portal" data-launch="true" data-runtime-mode="local_replay"'
        if app.state.real28 is not None and not field_live and not local_mock:
            marks += ' data-live-source="recorded_replay"'
        document = (ROOT / "static" / "portal.html").read_text(encoding="utf-8")
        if field_live or local_mock:
            # Ship the existing launch stage in the first response. Fetching it after
            # the overview painted exposed the dashboard during every cold reload.
            marks += ' data-demo="true"'
            launch = (ROOT / "static" / "model-launch.html").read_text(encoding="utf-8")
            document = document.replace("</body>", launch + "</body>", 1)
            marker = '<script defer src="/static/js/components/site_startup.js'
            document = document.replace(marker,
                '<script defer src="/static/js/components/model_launch.js"></script>\n    ' + marker, 1)
        portal_document = portal_assets.render(document.replace('data-page="portal"', marks, 1))
        return HTMLResponse(portal_document, headers={"Cache-Control": "no-store"} if dev_reload else None)

    if history is not None:
        from api.history_routes import register_history_routes

        index, sync = history
        register_history_routes(app, index, sync, getattr(app.state, "field_observer", None))
        app.router.add_event_handler("startup", sync.start)
        app.router.add_event_handler("shutdown", sync.close)
        # The data centre opens on the plant history; the CSV data set stays reachable beside it.
        app.add_api_route("/data/", lambda: data_page('real-data.html'), methods=["GET"], include_in_schema=False)
        app.add_api_route("/data/site", lambda: data_page('site-data.html'), methods=["GET"], include_in_schema=False)
        app.add_api_route("/data/offline", lambda: data_page('real-data.html'), methods=["GET"], include_in_schema=False)
    else:
        app.add_api_route("/data/", lambda: data_page('real-data.html'), methods=["GET"], include_in_schema=False)
        @app.get("/api/site/status")
        def site_status_unavailable():
            return {
                "available": False,
                "mode": mode,
                "sync": {"status": "unavailable"},
                "index": {"events": 0},
                "zone": os.environ.get("PHASE2_DISPLAY_TZ", "Asia/Shanghai"),
                "message": "本地模式未配置现场历史档案",
            }

    if suite:
        # Registered before the plain pages, so these take precedence: the suite's realtime
        # view is the launch presentation, which also carries the measured-model panel.
        app.add_api_route("/portal/", suite_page, methods=["GET"], include_in_schema=False)
        app.add_api_route("/workbench/realtime-ann", demo_page, methods=["GET"], include_in_schema=False)

    @app.get("/")
    def index():
        if suite:
            return suite_page()
        if demo:
            return demo_page()
        return FileResponse(ROOT / "static" / "portal.html")

    @app.get("/static/{asset_name}", include_in_schema=False)
    def legacy_asset(asset_name: str):
        target = LEGACY_ASSETS.get(asset_name)
        path = ROOT / "static" / (target or asset_name)
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    overview, snapshot = register_data_routes(app, runtime)
    register_live_routes(app, runtime)
    register_simulation_routes(app, runtime)
    register_chat(app, overview, snapshot, app.state.real_monitor)
    register_agent(app)
    from api.workbench_routes import register_workbench

    register_workbench(app)
    register_portal(
        app, runtime.out, runtime.gun_frame, runtime.model, runtime.manifest, runtime.read, snapshot
    )
    from api.audit_routes import register_audit_routes

    register_audit_routes(app, index_root / "audit.sqlite3")
    if os.environ.get('PHASE2_AUTH_ENABLED') == '1':
        from api.accounts import register_accounts
        register_accounts(app, ROOT)
    else:
        @app.get('/auth/health')
        def auth_health_disabled():
            return {'status': 'ok', 'authentication': False, 'local_only': True}
    return app
