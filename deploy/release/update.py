"""Deploy the field display using both installed read-only model mounts."""
import argparse
import copy
import getpass
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid
import zipfile

import alignment as a
import auth_release as auth
import company_base as base
import background as bg
import model_release as models
import booth2_release as booth

RELEASE = 'company-booth2-board-20261211'
STATE = Path('/home/dell/phase2/releases') / RELEASE
ADDED = set()
ALLOWED = {'api/booth2_live.py','static/field-realtime.html','static/css/production-outputs.css',
           'static/js/components/booth2_view.js','static/js/pages/field-realtime.js'}
PREVIOUS = 'company-booth2-display-20261211'
BASELINES = {PREVIOUS}
ARCHIVE = Path(sys.argv[0]).resolve()
EXPORT = Path('/home/dell/phase2/exports') / RELEASE / 'deployment.json'


def configure():
    a.RELEASE, a.STATE, a.EXPORT, a.ALLOWED = RELEASE, STATE, EXPORT, ALLOWED


def load():
    with zipfile.ZipFile(ARCHIVE) as archive:
        m = json.loads(archive.read('manifest.json'))
        base.require(m['release'] == RELEASE and set(m['baselines']) == BASELINES, 'Unexpected release baseline.')
        base.require(m['pressure_weight_sha256'] == models.WEIGHT_SHA and not any(n.startswith('model/') for n in archive.namelist()), 'Unexpected model payload or checksum.')
        base.require(len(m['base_model_manifest']['files']) == 13 and models.WEIGHT not in m['base_model_manifest']['files'], 'Unexpected base model.')
        payload = {name: archive.read('payload/' + name) for name in ALLOWED}
    base.require(set(m['payload']) == ALLOWED, 'Unexpected payload scope.')
    for name, data in payload.items():
        base.require(a.digest(data) == m['payload'][name] == m['after'][name], 'Payload checksum mismatch: ' + name)
    for before in m['baselines'].values():
        base.require(set(m['after']) - set(before) == ADDED and not set(before)-set(m['after']), 'Unexpected application files.')
        base.require(all(before[k] == m['after'][k] for k in set(before) - ALLOWED), 'Unrelated application change.')
    return m, payload


def baseline(m):
    target = base.inspect_target()
    actual = base.app_files(target['Id'])
    versions = [name for name, files in m['baselines'].items() if files == actual['files']]
    base.require(len(versions) == 1, 'Running source differs from the reviewed baseline.')
    version = versions[0]
    path = STATE.parent / version / 'compose.json'
    cfg = base.read(path)
    service = cfg['services'][base.SERVICE]
    env = service['environment']
    base.require(set(cfg['services']) == {base.SERVICE} and service['image'] == target['Image'] and a.matches(target, path), 'Running Compose configuration changed.')
    base.require(env.get('PHASE2_VERSION') == version and env.get('PHASE2_FIELD_LIVE') == '1' and env.get('PHASE2_AUTH_ENABLED') == '1', 'Expected an authenticated live company release.')
    base.require(re.fullmatch(r'/[A-Za-z0-9_./-]+/simulation/pipeline', actual['root']), 'Unexpected application path.')
    previous_tx = base.read(path.parent / 'transaction.json')
    base.require(target['Image'] == previous_tx['image'], 'Baseline image differs from the last transaction.')
    a.assets({'before': m['baselines'][version]}, 'before')
    return target, cfg, actual['root'], version


def credentials(password):
    http = auth.client()
    login = auth.request(http, '/api/auth/login', {'username': 'developer', 'password': password})
    try:
        base.require(login['user']['role'] == 'developer', 'Developer verification account required.')
        base.require(auth.request(http, '/api/health').get('ready'), 'Current dashboard is not ready; inspect before updating.')
        return auth.request(http, '/api/site/status')['index']['events']
    finally:
        auth.request(http, '/api/auth/logout', {}, login['csrf'])


def guard(m, tx, container=None):
    target = base.inspect_target()
    base.require(target['Image'] == tx['image'] and a.matches(target, STATE / 'compose.json'), 'Current release changed.')
    if container:
        base.require(target['Id'] == container, 'Container changed during verification.')
    base.require(base.app_files(target['Id'])['files'] == m['after'], 'Running source changed.')
    base.require(a.accounts(target) == tx['accounts'] and base.protected(target['Id']) == tx['protected'], 'Accounts or protected services changed.')
    a.assets(m, 'after')
    verify_installed_model(target, m)
    booth.verify_mount(target, STATE.parent / PREVIOUS)
    return target


def existing_model(config, target, m):
    bind = models.volume(config, target, base.SERVICE)
    source = Path(bind['source']).resolve()
    base.require(source == (STATE.parent / 'company-launch-pressure-20261211' / 'real28').resolve(), 'Default model mount differs from the deployed baseline.')
    models.verify_directory(source, models.manifest_for(m['base_model_manifest']))
    return bind


def prepare_model(config, target, m, image, app_root):
    bind = existing_model(config, target, m)
    return models.runtime_check(base.run, ARCHIVE, app_root, bind['target'], image=image, source=bind['source'])


def verify_installed_model(target, m):
    bind = existing_model(base.read(STATE / 'compose.json'), target, m)
    return bind['target']


def verify_page(password, m):
    http = auth.client()
    login = auth.request(http, '/api/auth/login', {'username': 'developer', 'password': password})
    try:
        home = auth.request(http, '/')
        base.require(all(marker in home for marker in (b'id="auth-state"', b'data-field-live="true"', b'id="modelLaunch"', b'id="equipmentEta"')), 'Current launch or overview markup is missing.')
        for kind, digest in m['portal_bundles'].items():
            path = '/static/portal-assets/' + digest[:20] + '.' + kind
            base.require(path.encode() in home and a.digest(auth.request(http, path)) == digest, 'Authenticated portal bundle mismatch: ' + kind)
        page = auth.request(http, '/workbench/realtime-ann')
        base.require(b'id="auth-state"' in page and b'id="pressureTimeTitle"' in page and b'js/shared/pressure_time.js' in page and b'id="booth2Results"' in page and b'js/components/booth2_view.js' in page and all(marker in page for marker in (b'booth2-times', b'booth2-record')), 'Current real-time page is missing.')
        return dict(overview_pressure_card=True, overview_bundle_sha256=m['portal_bundles']['js'],
                    overview_style_sha256=m['portal_bundles']['css'], realtime_pressure_card=True)
    finally:
        auth.request(http, '/api/auth/logout', {}, login['csrf'])


def live_pressure(password):
    http = auth.client()
    login = auth.request(http, '/api/auth/login', {'username': 'developer', 'password': password})
    try:
        data = auth.request(http, '/api/real/field-snapshot?model=active')
        inference = data['inference']
        value = (inference.get('outputs') or {}).get('pressure_energized_eta')
        if inference['status'] == 'ok':
            base.require(isinstance(value, dict) and value.get('status') in ('research', 'insufficient_inputs'), 'Live default model did not provide a pressure-time status.')
            if value['status'] == 'research':
                base.require(isinstance(value.get('hours'), (int,float)) and math.isfinite(value['hours']) and value['hours'] >= 0 and value.get('heldout_episodes') == 6, 'Invalid pressure-time estimate.')
        else:
            base.require(value is None, 'Unexpected estimate for an unavailable prediction.')
        return dict(sample=data.get('generated_at'), status=inference['status'], pressure=value)
    finally:
        auth.request(http, '/api/auth/logout', {}, login['csrf'])


def observe(m, tx, password, events, job, container, restarted):
    auth.RELEASE = RELEASE
    evidence = auth.verify_live(password, events)
    pages = verify_page(password, m)
    mounted = verify_installed_model(base.inspect_target(), m)
    booth_runtime = booth.run_check(base.run, ARCHIVE, tx['app_root'], container=container)
    booth_live = booth.live(auth, base, password)
    replay = models.runtime_check(base.run, ARCHIVE, tx['app_root'], mounted, container=container)
    print('Watching live collection and inference for 150 seconds...', flush=True)
    recovery = a.verify_recovery(password)
    live = live_pressure(password)
    after = guard(m, tx, container)
    activation = {'status': 'ready', 'release': RELEASE, 'previous': tx['previous'],
                  'changed': tx['changed'], 'verification_method': 'detached_deploy_or_resume',
                  'completed_at': bg.now(), 'deployment_or_restart_performed': restarted,
                  'verification_job': job.name, 'recovery': recovery, 'pages': pages, 'model_preflight': tx['model_preflight'],
                  'model_runtime': replay, 'booth2_preflight': tx['booth2_preflight'], 'booth2_runtime': booth_runtime, 'booth2_field': booth_live, 'live_pressure': live, **evidence}
    receipt = a.make_receipt(activation, after, m, tx['protected'])
    base.save(job / 'receipt.json', receipt)
    base.save(STATE / 'activation.json', receipt)
    return receipt


def rollback(tx, m):
    current = base.inspect_target(must_run=False)
    base.require(current['Image'] in (tx['image'], tx['previous_image']), 'Another release is running; automatic rollback refused.')
    path = STATE / ('compose.json' if current['Image'] == tx['image'] else 'previous-compose.json')
    base.require(a.matches(current, path), 'Configuration drift; automatic rollback refused.')
    base.up(STATE / 'previous-compose.json')
    auth.wait_for(lambda: a.assets({'before': m['baselines'][tx['previous']]}, 'before'), 180, 'Restore previous recovered release')
    base.save(STATE / 'activation.json', {'status': 'rolled_back', 'previous': tx['previous'], 'at': bg.now()})


def deploy(m, payload, password, events, job, expected):
    target, cfg, app_root, version = baseline(m)
    base.require(target['Id'] == expected['container'], 'Baseline container changed before build.')
    base.require(a.accounts(target) == expected['accounts'] and base.protected(target['Id']) == expected['protected'], 'Baseline protection changed before build.')
    print('Building the field-model integration offline...', flush=True)
    image = a.build(target, app_root, payload, m)
    again, _, _, _ = baseline(m)
    base.require(again['Id'] == target['Id'] and a.accounts(again) == expected['accounts'] and base.protected(again['Id']) == expected['protected'], 'Baseline changed during build.')
    next_cfg = copy.deepcopy(cfg)
    preflight = prepare_model(next_cfg, target, m, image, app_root)
    booth_report = booth.prepare(base.run, ARCHIVE, STATE.parent / PREVIOUS, next_cfg['services'][base.SERVICE], target, image, app_root)
    next_cfg['services'][base.SERVICE]['image'] = image
    next_cfg['services'][base.SERVICE]['environment']['PHASE2_VERSION'] = RELEASE
    tx = {**expected, 'app_root': app_root, 'model_preflight': preflight, 'booth2_preflight': booth_report, 'previous': version, 'previous_image': target['Image'], 'image': image,
          'changed': sorted(k for k in m['after'] if m['after'][k] != m['baselines'][version].get(k))}
    base.save(STATE / 'previous-compose.json', cfg)
    base.save(STATE / 'compose.json', next_cfg)
    base.save(STATE / 'manifest.json', m)
    base.save(STATE / 'transaction.json', tx)
    try:
        print('Activating the selectable Booth2 research model.', flush=True)
        base.up(STATE / 'compose.json')
        after = base.inspect_target()
        receipt = observe(m, tx, password, events, job, after['Id'], True)
    except BaseException:
        print('Runtime verification failed; restoring the previous recovered dashboard.', flush=True)
        rollback(tx, m)
        raise
    # Export failures must not roll back a dashboard that passed runtime checks.
    a.export_receipt(receipt)
    print('Selectable Booth2 model verified on the company dashboard.', flush=True)


def resume(m, tx, password, events, job, container):
    guard(m, tx, container)
    receipt = observe(m, tx, password, events, job, container, False)
    a.export_receipt(receipt)
    print('Existing release verified without another restart.', flush=True)


def current_job():
    pointer = STATE / 'job-current.json'
    if not pointer.exists():
        return None
    name = base.read(pointer)['job']
    base.require(re.fullmatch(r'[0-9a-f]{32}', name), 'Invalid job identifier.')
    return STATE / 'jobs' / name


def watch(job):
    offset = 0
    end = time.monotonic() + 900
    while time.monotonic() < end:
        log = job / 'worker.log'
        if log.exists():
            with log.open(encoding='utf-8', errors='replace') as stream:
                stream.seek(offset)
                chunk = stream.read()
                offset = stream.tell()
            if chunk:
                print(chunk, end='', flush=True)
        status = bg.read_status(job)
        if status['status'] in bg.TERMINAL:
            print(json.dumps(status), flush=True)
            base.require(status['status'] == 'ready', 'Update did not finish. Preserve the report; do not run earlier installers.')
            return
        base.require(status['status'] == 'starting' or bg.job_alive(job), 'Background worker stopped. Rerun to inspect and resume the current version.')
        time.sleep(2)
    raise RuntimeError('Background update is still pending. Rerun this same command to reconnect without starting a second job.')


def start(m, payload):
    existing = current_job()
    if existing and bg.job_alive(existing):
        print('Reconnecting to the existing background update; no second deployment.', flush=True)
        watch(existing)
        return
    with base.lock():
        configure()
        STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
        a.prepare_export()
        tx_path = STATE / 'transaction.json'
        tx = base.read(tx_path) if tx_path.exists() else None
        was_restored = tx and base.inspect_target()['Image'] == tx['previous_image']
        if tx and not was_restored:
            current = guard(m, tx)
            activation = STATE / 'activation.json'
            if activation.exists():
                receipt = base.read(activation)
                if receipt.get('status') == 'ready' and receipt.get('container') == current['Id']:
                    a.export_receipt(receipt)
                    print('Verified release is already running; receipt exported without restart.', flush=True)
                    return
            mode = 'resume'
        else:
            current, _, _, version = baseline(m)
            print('Verified current baseline: ' + version, flush=True)
            tx = {'container': current['Id'], 'accounts': a.accounts(current), 'protected': base.protected(current['Id'])}
            mode = 'deploy'
        password = getpass.getpass('Existing dashboard developer password (verification only): ')
        events = credentials(password)
        job = STATE / 'jobs' / uuid.uuid4().hex
        job.mkdir(parents=True, mode=0o700)
        base.save(job / 'status.json', {'status': 'starting', 'created_at': bg.now(), 'mode': mode})
        base.save(STATE / 'job-current.json', {'job': job.name})
        action = (lambda: deploy(m, payload, password, events, job, tx)) if mode == 'deploy' else (lambda: resume(m, tx, password, events, job, current['Id']))
        pid = bg.detached(job, action)
        password = None
    print(f'Background task {pid} started. SSH disconnects do not stop it.', flush=True)
    watch(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'self-test', 'start', 'status', 'rollback'])
    args = parser.parse_args()
    os.umask(0o077)
    configure()
    m, payload = load()
    if args.action == 'check':
        print('Electrode label package verified.')
        return
    if args.action == 'self-test':
        import installer_regression
        if not installer_regression.run(): raise RuntimeError('Installer self-test failed.')
        return
    base.require(os.name == 'posix' and os.geteuid() == 0, 'Run with sudo on the company server.')
    if args.action == 'status':
        job = current_job()
        print(json.dumps({'job': str(job) if job else None, 'status': bg.read_status(job) if job else None}))
        return
    if args.action == 'rollback':
        with base.lock():
            tx = base.read(STATE / 'transaction.json')
            guard(m, tx)
            rollback(tx, m)
            print('Previous recovered dashboard restored; collection services retained.', flush=True)
        return
    try:
        start(m, payload)
    except BlockingIOError as error:
        raise RuntimeError('Another updater/verifier holds the company deployment lock. Wait for it to finish; no new deployment attempted.') from error


if __name__ == '__main__':
    main()
