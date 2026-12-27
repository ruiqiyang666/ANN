"""Persistent accounts for an explicitly enabled, isolated dashboard instance."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import re
import secrets
import sqlite3
import time

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, InvalidHashError

SCOPE = 'booth2-plasma2'
READ = {'dashboard.read', 'data.read', 'predictions.read', 'ai.use'}
ROLES = {
    'worker': READ | {'records.write'},
    'manager': READ | {'records.write', 'users.manage', 'audit.read', 'data.export'},
    'developer': {'*'},
}
SESSION_SECONDS = 8 * 3600
HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=1)


class AccountError(Exception):
    def __init__(self, code, status=400):
        self.code, self.status = code, status
        super().__init__(code)


def password_ok(password):
    if not isinstance(password, str) or not 12 <= len(password) <= 128:
        raise AccountError('password_length', 422)
    return password


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def public(row):
    return dict(id=row['id'], username=row['username'], name=row['name'], role=row['role'],
                scopes=json.loads(row['scopes']), enabled=bool(row['enabled']),
                must_change_password=bool(row['must_change']), created_at=row['created'],
                last_login=row['last_login'], permissions=sorted(ROLES[row['role']]))


def can(user, permission):
    return '*' in user['permissions'] or permission in user['permissions']


def scoped(user):
    return '*' in user['scopes'] or SCOPE in user['scopes']


def assignable_roles(actor):
    if actor['role'] == 'developer':
        return list(ROLES)
    return ['worker'] if actor['role'] == 'manager' else []


def manages(actor, target):
    if actor['role'] == 'developer':
        return True
    return (actor['role'] == 'manager' and target['role'] == 'worker' and
            ('*' in actor['scopes'] or set(target['scopes']) <= set(actor['scopes'])))


class Accounts:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.db() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS users(
                  id TEXT PRIMARY KEY, username TEXT UNIQUE COLLATE NOCASE, name TEXT NOT NULL,
                  password TEXT NOT NULL, role TEXT NOT NULL, scopes TEXT NOT NULL,
                  enabled INTEGER NOT NULL DEFAULT 1, must_change INTEGER NOT NULL DEFAULT 1,
                  version INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL, last_login REAL);
                CREATE TABLE IF NOT EXISTS sessions(
                  token TEXT PRIMARY KEY, user_id TEXT NOT NULL, version INTEGER NOT NULL,
                  csrf TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS session_user ON sessions(user_id);
                CREATE TABLE IF NOT EXISTS attempts(key TEXT NOT NULL, at REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS attempt_key ON attempts(key,at);
                CREATE TABLE IF NOT EXISTS audit(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, actor TEXT NOT NULL,
                  action TEXT NOT NULL, target TEXT NOT NULL, detail TEXT NOT NULL);
            ''')
            # Never silently promote a legacy account while changing role policy.
            if any(row[0] not in ROLES for row in db.execute('SELECT DISTINCT role FROM users')):
                raise RuntimeError('Unsupported account role; explicit migration required')
        self.path.chmod(0o600)
        self.dummy = HASHER.hash(secrets.token_urlsafe(32))

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def log(db, actor, action, target='', detail=None):
        db.execute('INSERT INTO audit(at,actor,action,target,detail) VALUES(?,?,?,?,?)',
                   (time.time(), actor, action, target, json.dumps(detail or {}, ensure_ascii=False)))

    def bootstrap(self, password):
        hashed = HASHER.hash(password_ok(password))
        with self.db(True) as db:
            if db.execute('SELECT count(*) FROM users').fetchone()[0]:
                raise AccountError('already_initialized', 409)
            uid = secrets.token_hex(16)
            db.execute('INSERT INTO users(id,username,name,password,role,scopes,created) VALUES(?,?,?,?,?,?,?)',
                       (uid, 'developer', '开发者', hashed, 'developer', '["*"]', time.time()))
            self.log(db, 'system', 'bootstrap', 'developer')

    def login(self, username, password, peer):
        username = str(username).strip().lower()[:64]
        if not isinstance(password, str) or len(password) > 128:
            raise AccountError('invalid_credentials', 401)
        now = time.time()
        keys = ['user:' + username, 'peer:' + digest(peer)]
        with self.db(True) as db:
            db.execute('DELETE FROM attempts WHERE at<?', (now-900,))
            for key, limit in zip(keys, [8, 40]):
                if db.execute('SELECT count(*) FROM attempts WHERE key=?', (key,)).fetchone()[0] >= limit:
                    raise AccountError('rate_limited', 429)
            db.executemany('INSERT INTO attempts VALUES(?,?)', [(key, now) for key in keys])
            row = db.execute('SELECT * FROM users WHERE username=?', (username,)).fetchone()
        try:
            valid = HASHER.verify(row['password'] if row else self.dummy, password)
        except (VerificationError, InvalidHashError):
            valid = False
        if not row or not valid or not row['enabled']:
            with self.db(True) as db:
                self.log(db, username, 'login_failed')
            raise AccountError('invalid_credentials', 401)
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        with self.db(True) as db:
            current = db.execute('SELECT * FROM users WHERE id=?', (row['id'],)).fetchone()
            if not current['enabled'] or current['version'] != row['version']:
                raise AccountError('invalid_credentials', 401)
            db.execute('DELETE FROM attempts WHERE key=?', (keys[0],))
            db.execute('DELETE FROM sessions WHERE expires<?', (now,))
            db.execute('INSERT INTO sessions VALUES(?,?,?,?,?,?)',
                       (digest(token), row['id'], row['version'], csrf, now, now+SESSION_SECONDS))
            db.execute('UPDATE users SET last_login=? WHERE id=?', (now, row['id']))
            self.log(db, row['username'], 'login')
        return token, self.session(token)

    def session(self, token):
        if not token or len(token) > 128:
            return None
        with self.db() as db:
            row = db.execute('''SELECT u.*,s.csrf,s.expires,s.created AS session_created,s.token AS session_key
                FROM sessions s JOIN users u ON u.id=s.user_id
                WHERE s.token=? AND s.expires>? AND u.enabled=1 AND s.version=u.version''',
                (digest(token), time.time())).fetchone()
        if not row:
            return None
        return dict(user=public(row), csrf=row['csrf'], expires_at=row['expires'],
                    session_key=row['session_key'], session_created=row['session_created'])

    def logout(self, session):
        with self.db(True) as db:
            db.execute('DELETE FROM sessions WHERE token=?', (session['session_key'],))
            self.log(db, session['user']['username'], 'logout')

    def change_password(self, session, current, replacement):
        password_ok(replacement)
        if not isinstance(current, str) or len(current) > 128:
            raise AccountError('current_password_incorrect', 400)
        with self.db() as db:
            row = db.execute('SELECT * FROM users WHERE id=?', (session['user']['id'],)).fetchone()
        try:
            HASHER.verify(row['password'], current)
        except (VerificationError, InvalidHashError):
            raise AccountError('current_password_incorrect', 400)
        if current == replacement:
            raise AccountError('password_unchanged', 422)
        hashed = HASHER.hash(replacement)
        with self.db(True) as db:
            fresh = db.execute('SELECT version FROM users WHERE id=?', (row['id'],)).fetchone()
            if fresh['version'] != row['version']:
                raise AccountError('session_expired', 401)
            db.execute('UPDATE users SET password=?,must_change=0,version=version+1 WHERE id=?', (hashed, row['id']))
            db.execute('DELETE FROM sessions WHERE user_id=?', (row['id'],))
            self.log(db, row['username'], 'password_changed')

    @staticmethod
    def grant(actor, role, scopes):
        if not isinstance(role, str) or role not in ROLES or not isinstance(scopes, list) or any(s not in [SCOPE, '*'] for s in scopes):
            raise AccountError('invalid_grant', 422)
        if role not in assignable_roles(actor) or ('*' not in actor['scopes'] and not set(scopes) <= set(actor['scopes'])):
            raise AccountError('forbidden_grant', 403)
        return ['*'] if role == 'developer' else sorted(set(scopes))

    def list_users(self, actor):
        if not can(actor, 'users.manage'):
            raise AccountError('permission_denied', 403)
        with self.db() as db:
            rows = [public(row) for row in db.execute('SELECT * FROM users ORDER BY created')]
        return [{**r, 'can_manage': manages(actor, r)} for r in rows
                if r['id'] == actor['id'] or manages(actor, r)]

    def create(self, actor, username, name, role, scopes, *, password=None, must_change=True):
        username, name = str(username).strip().lower(), str(name).strip()
        if not re.fullmatch(r'[a-z0-9][a-z0-9._-]{2,47}', username) or not 1 <= len(name) <= 64:
            raise AccountError('invalid_user', 422)
        scopes = self.grant(actor, role, scopes)
        password = password or secrets.token_urlsafe(18)
        hashed = HASHER.hash(password_ok(password))
        uid = secrets.token_hex(16)
        try:
            with self.db(True) as db:
                if db.execute('SELECT count(*) FROM users').fetchone()[0] >= 200:
                    raise AccountError('user_limit', 409)
                db.execute('INSERT INTO users(id,username,name,password,role,scopes,must_change,created) VALUES(?,?,?,?,?,?,?,?)',
                           (uid, username, name, hashed, role, json.dumps(scopes), int(must_change), time.time()))
                self.log(db, actor['username'], 'user_created', username, dict(role=role, scopes=scopes))
        except sqlite3.IntegrityError:
            raise AccountError('username_exists', 409)
        return dict(user_id=uid, username=username, temporary_password=password)

    def editable(self, db, actor, uid):
        row = db.execute('SELECT * FROM users WHERE id=?', (uid,)).fetchone()
        if not row:
            raise AccountError('user_not_found', 404)
        target = public(row)
        if not manages(actor, target):
            raise AccountError('forbidden_grant', 403)
        return row

    def update(self, actor, uid, name, role, scopes, enabled):
        name = str(name).strip()
        if not 1 <= len(name) <= 64 or not isinstance(enabled, bool):
            raise AccountError('invalid_user', 422)
        scopes = self.grant(actor, role, scopes)
        with self.db(True) as db:
            row = self.editable(db, actor, uid)
            if row['role'] == 'developer' and row['enabled'] and (role != 'developer' or not enabled):
                if db.execute("SELECT count(*) FROM users WHERE role='developer' AND enabled=1").fetchone()[0] <= 1:
                    raise AccountError('last_developer', 409)
            if uid == actor['id'] and (not enabled or role != actor['role']):
                raise AccountError('self_permission_change', 409)
            before = dict(role=row['role'], scopes=json.loads(row['scopes']), enabled=bool(row['enabled']), name=row['name'])
            after = dict(role=role, scopes=scopes, enabled=enabled, name=name)
            changed_access = any(before[k] != after[k] for k in ['role', 'scopes', 'enabled'])
            db.execute('UPDATE users SET name=?,role=?,scopes=?,enabled=?,version=version+? WHERE id=?',
                       (name, role, json.dumps(scopes), int(enabled), int(changed_access), uid))
            if changed_access:
                db.execute('DELETE FROM sessions WHERE user_id=?', (uid,))
            self.log(db, actor['username'], 'user_updated', row['username'], dict(before=before, after=after))

    def reset(self, actor, uid):
        password = secrets.token_urlsafe(18)
        hashed = HASHER.hash(password)
        with self.db(True) as db:
            row = self.editable(db, actor, uid)
            if uid == actor['id']:
                raise AccountError('use_change_password', 409)
            db.execute('UPDATE users SET password=?,must_change=1,version=version+1 WHERE id=?', (hashed, uid))
            db.execute('DELETE FROM sessions WHERE user_id=?', (uid,))
            self.log(db, actor['username'], 'password_reset', row['username'])
        return dict(username=row['username'], temporary_password=password)

    def audit(self, actor, before=0):
        if not can(actor, 'audit.read'):
            raise AccountError('permission_denied', 403)
        with self.db() as db:
            clause, args = '', [before, before]
            if actor['role'] != 'developer':
                names = [actor['username']] + [r['username'] for r in db.execute('SELECT * FROM users')
                         if manages(actor, public(r))]
                marks = ','.join('?' for _ in names)
                clause = f" AND (target IN ({marks}) OR ((target='' OR action='data_exported') AND actor IN ({marks})))"
                args.extend(names + names)
            rows = db.execute('SELECT * FROM audit WHERE (?=0 OR id<?)' + clause + ' ORDER BY id DESC LIMIT 50', args)
            return [{**dict(r), 'detail': json.loads(r['detail'])} for r in rows]

    def record(self, actor, action, target):
        with self.db(True) as db:
            self.log(db, actor, action, target)
