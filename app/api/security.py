"""Loopback access checks, request boundaries and response security headers."""

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware


class ReplayCompression(GZipMiddleware):
    """Compress replay JSON and text assets; leave HTML transforms and SSE alone."""

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        static_text = path.startswith('/static/') and path.endswith(('.css', '.js', '.svg'))
        if scope["type"] == "http" and (path.startswith("/api/simulation/") or static_text):
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def register_local_guard(app, readiness):
    app.add_middleware(ReplayCompression, minimum_size=1000, compresslevel=3)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0]
        if host not in ["127.0.0.1", "localhost", "testserver"]:
            return JSONResponse({"detail": "Loopback host required"}, status_code=403)
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if request.headers.get("x-phase2-request") != "1":
                return JSONResponse({"detail": "Local UI request header required"}, status_code=403)
            origin = request.headers.get("origin")
            if origin and origin != f"http://{request.headers.get('host')}":
                return JSONResponse({"detail": "Origin mismatch"}, status_code=403)
            if int(request.headers.get("content-length", "0")) > 20_000_000:
                return JSONResponse({"detail": "文件上限20MB"}, status_code=413)
        if (
            request.url.path.startswith("/api/")
            and not request.url.path.startswith("/api/real/")
            and not request.url.path.startswith("/api/site/")
            and not request.url.path.startswith("/api/simulation/")
            and not request.url.path.startswith("/api/agent/")
            and not request.url.path.startswith(("/api/auth/", "/api/admin/", "/api/audit/"))
            and request.url.path not in ["/api/health", "/api/chat/status", "/api/chat/message"]
            and not readiness()["ready"]
        ):
            return JSONResponse(
                {
                    "detail": "模拟数据/模型尚未配置。真实数据中心可独立使用；预测与训练报告所需产物见 README。",
                    "code": "artifacts_unavailable",
                },
                status_code=503,
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith(("/api/real/", "/api/site/", "/api/audit/")):
            response.headers["Cache-Control"] = "no-store"
        elif request.url.path.startswith('/static/') and response.status_code == 200 and 'h' in request.query_params:
            # The portal resolves these URLs from file content on each release.
            # An updated file gets a different URL, so reloads can reuse the body.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif request.url.path.startswith(("/static/fonts/", "/static/vendor/")):
            # Fonts and the vendored chart library (about 1.7 MB together) change only with a new
            # file name, so a browser keeps them for a week instead of asking again on every page.
            response.headers["Cache-Control"] = "public, max-age=604800"
        elif not request.url.path.startswith("/api/"):
            # Pages and assets revalidate, so an updated panel never mixes stale files.
            response.headers.setdefault("Cache-Control", "no-cache")
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self' data:; object-src 'none'; frame-ancestors 'self'"
        )
        return response
