"""Authentication and deny-by-default authorization, enabled only by deployment config."""
import json
import os
import secrets
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool
from domain.accounts import Accounts, AccountError, ROLES, SCOPE, SESSION_SECONDS, can, scoped, assignable_roles

READ_PATHS = {
    '/api/health', '/api/overview', '/api/series', '/api/snapshot', '/api/detail',
    '/api/model-report', '/api/gun-analysis', '/api/evaluation',
    '/api/real/sources', '/api/real/monitor', '/api/real/status', '/api/real/overview',
    '/api/real/series', '/api/real/analysis', '/api/real/anomalies', '/api/real/highlights',
    '/api/real/events', '/api/real/data-quality', '/api/real/annotation-rules',
    '/api/real/annotated-events', '/api/real/files', '/api/real/sample', '/api/real/field-snapshot', '/api/real/stream', '/api/real/gun-cycles',
    '/api/site/status', '/api/site/gun-records', '/api/site/overview', '/api/site/series',
    '/api/site/events', '/api/site/quality', '/api/site/sources', '/api/simulation/config',
    '/api/agent/status', '/api/agent/readiness', '/api/agent/briefing', '/api/agent/kb', '/api/chat/status',
    '/api/audit/summary', '/api/audit/shadow',
    '/workbench/api/training/realtime-ann/models', '/workbench/api/training/realtime-ann/readiness',
}


def required(path, method):
    if path.startswith('/api/admin/'):
        return 'audit.read' if path == '/api/admin/audit' else 'users.manage'
    if path in ['/api/audit/events', '/api/audit/export']:
        return 'audit.read'
    if path == '/api/audit/shadow' and method == 'POST':
        return 'records.write'
    if path in ['/api/site/export', '/api/real/export'] or path.startswith('/api/download/'):
        return 'data.export'
    if path == '/api/real/experiments':
        return 'workbench.read'
    if path in ['/api/agent/chat', '/api/agent/cancel', '/api/agent/diagnose', '/api/chat/message', '/api/agent/briefing/note'] and method == 'POST':
        return 'ai.use'
    if (path == '/api/agent/sessions' or path.startswith('/api/agent/sessions/')) and method in ['GET', 'DELETE']:
        return 'ai.use'
    if method in ['GET', 'HEAD'] and (path in READ_PATHS or path.startswith(('/api/portal-health/', '/api/real/gun-cycles/'))):
        return 'data.read'
    # Existing writes ingest data or alter simulation state; only the developer has these.
    if path.startswith(('/api/', '/workbench/api/')):
        return 'system.write'
    if path in ['/workbench/', '/static/training.html']:
        return 'workbench.read'
    return 'dashboard.read'


def register_accounts(app, root):
    if os.environ.get('PHASE2_AUTH_ENABLED') != '1':
        return
    store = Accounts(os.environ['PHASE2_AUTH_DATABASE'])
    app.state.accounts = store
    cookie = os.environ.get('PHASE2_AUTH_COOKIE', 'phase2_session_18893')
    secure = os.environ.get('PHASE2_AUTH_SECURE') == '1'
    root = Path(root)
    # This small bridge must precede every page script. Inline the local source so
    # a cold SSH connection cannot block the HTML parser on another round trip.
    auth_client = (root / 'static/js/shared/auth-client.js').read_text(encoding='utf-8')
    assert '</script' not in auth_client.lower()

    def failure(code, status):
        return JSONResponse(dict(code=code, detail=code), status_code=status,
                            headers={'Cache-Control': 'no-store'})

    @app.exception_handler(AccountError)
    async def account_error(_, exc):
        return failure(exc.code, exc.status)

    async def payload(request):
        raw = await request.body()
        if len(raw) > 8192:
            raise AccountError('request_too_large', 413)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError):
            raise AccountError('invalid_request', 422)
        if not isinstance(body, dict):
            raise AccountError('invalid_request', 422)
        return body

    @app.get('/auth/health', include_in_schema=False)
    def auth_health():
        with store.db() as db:
            db.execute('SELECT 1').fetchone()
        return dict(status='ok', authentication=True)

    @app.get('/login/', include_in_schema=False)
    def login_page():
        return FileResponse(root/'static/login.html')

    @app.get('/account/', include_in_schema=False)
    def account_page():
        return FileResponse(root/'static/account.html')

    @app.post('/api/auth/login')
    async def login(request: Request):
        body = await payload(request)
        token, session = await run_in_threadpool(store.login, body.get('username', ''), body.get('password', ''),
                                                 request.client.host if request.client else 'unknown')
        response = JSONResponse(dict(user=session['user'], csrf=session['csrf'], expires_at=session['expires_at']))
        response.set_cookie(cookie, token, max_age=SESSION_SECONDS, httponly=True, secure=secure, samesite='strict', path='/')
        return response

    @app.get('/api/auth/me')
    def me(request: Request):
        s = request.state.auth
        return dict(user=s['user'], csrf=s['csrf'], expires_at=s['expires_at'])

    @app.post('/api/auth/logout')
    def logout(request: Request):
        store.logout(request.state.auth)
        response = JSONResponse(dict(ok=True))
        response.delete_cookie(cookie, path='/')
        return response

    @app.post('/api/auth/change-password')
    async def change_password(request: Request):
        b = await payload(request)
        await run_in_threadpool(store.change_password, request.state.auth, b.get('current_password', ''), b.get('new_password', ''))
        response = JSONResponse(dict(ok=True))
        response.delete_cookie(cookie, path='/')
        return response

    @app.get('/api/auth/catalog')
    def catalog(request: Request):
        return dict(roles={k: sorted(v) for k,v in ROLES.items()},
                    assignable_roles=assignable_roles(request.state.auth['user']),
                    scopes=[dict(id=SCOPE, name='Plasma 2')])

    @app.get('/api/admin/users')
    def users(request: Request):
        return dict(users=store.list_users(request.state.auth['user']))

    @app.post('/api/admin/users')
    async def create_user(request: Request):
        b = await payload(request)
        return await run_in_threadpool(store.create, request.state.auth['user'], b.get('username', ''),
                                       b.get('name', ''), b.get('role', ''), b.get('scopes', []))

    @app.patch('/api/admin/users/{uid}')
    async def edit_user(uid: str, request: Request):
        b = await payload(request)
        await run_in_threadpool(store.update, request.state.auth['user'], uid, b.get('name', ''),
                                b.get('role', ''), b.get('scopes', []), b.get('enabled'))
        return dict(ok=True)

    @app.post('/api/admin/users/{uid}/reset-password')
    def reset_password(uid: str, request: Request):
        return store.reset(request.state.auth['user'], uid)

    @app.get('/api/admin/audit')
    def audit(request: Request, before: int = 0):
        return dict(events=store.audit(request.state.auth['user'], max(before, 0)))

    @app.middleware('http')
    async def authenticate(request, call_next):
        path, method = request.url.path, request.method
        static_public = path.startswith('/static/') and not path.lower().endswith(('.html', '.json'))
        public = static_public or path in ['/login/', '/favicon.ico', '/auth/health'] or (path == '/api/auth/login' and method == 'POST')
        session = await run_in_threadpool(store.session, request.cookies.get(cookie))
        request.state.auth = session
        # Same-origin check also covers login CSRF. The existing local guard is retained.
        if method not in ['GET', 'HEAD', 'OPTIONS']:
            if request.headers.get('origin') != str(request.base_url).rstrip('/') or request.headers.get('x-phase2-request') != '1':
                return failure('invalid_origin', 403)
        if not public:
            if not session:
                if path.startswith(('/api/', '/workbench/api/')):
                    return failure('authentication_required', 401)
                return RedirectResponse('/login/', status_code=303, headers={'Cache-Control': 'no-store'})
            if method not in ['GET', 'HEAD', 'OPTIONS'] and not secrets.compare_digest(
                    request.headers.get('x-phase2-csrf', ''), session['csrf']):
                return failure('invalid_csrf', 403)
            account_path = path.startswith('/api/auth/') or path == '/account/'
            if session['user']['must_change_password'] and not account_path:
                if path.startswith(('/api/', '/workbench/api/')):
                    return failure('password_change_required', 403)
                return RedirectResponse('/account/?password=required', status_code=303)
            if not account_path:
                permission = required(path, method)
                if not can(session['user'], permission) or (not path.startswith('/api/admin/') and not scoped(session['user'])):
                    if path.startswith(('/api/', '/workbench/api/')):
                        return failure('permission_denied', 403)
                    return RedirectResponse('/account/?access=denied', status_code=303)
        response = await call_next(request)
        if not static_public:
            response.headers['Cache-Control'] = 'no-store'
            response.headers['Vary'] = 'Cookie'
        if session and response.status_code < 400 and (path in ['/api/site/export','/api/real/export'] or path.startswith('/api/download/')):
            await run_in_threadpool(store.record, session['user']['username'], 'data_exported', path)
        if 'text/html' in response.headers.get('content-type', '') and response.status_code == 200:
            raw = b''.join([chunk async for chunk in response.body_iterator])
            user = {k: session[k] for k in ['user','csrf','expires_at']} if session else None
            encoded = json.dumps(user, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
            head = ('<script id="auth-state" type="application/json">'+encoded+'</script>'
                    '<link rel="stylesheet" href="/static/css/auth-shell.css?v=20261201-v11">'
                    '<script id="auth-client">'+auth_client+'</script>')
            raw = raw.replace(b'<head>', ('<head>'+head).encode(), 1)
            headers = dict(response.headers)
            for key in ['content-length', 'etag', 'last-modified']:
                headers.pop(key, None)
            response = Response(raw, status_code=response.status_code, headers=headers, background=response.background)
        return response
