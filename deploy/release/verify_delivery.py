"""Check the local release, its server receipt and the assets served over the company tunnel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

from model_release import WEIGHT_SHA

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / 'company-booth2-board.pyz'
RELEASE = HERE.name
PREVIOUS = 'company-booth2-display-20261211'


def read(path):
    return json.loads(path.read_bytes())


def sha(body):
    return hashlib.sha256(body).hexdigest()


def save(path, body):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(body)
        temporary = Path(tmp.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def accept_receipt(content):
    m = read(HERE / 'manifest.json')
    result = json.loads(content)
    assert (result['release'], result['previous'], result['status']) == (RELEASE, PREVIOUS, 'ready')
    assert result['application_files'] == m['after'] and sorted(result['changed']) == sorted(m['payload'])
    assert result['health'] == 'healthy' and result['container'] and result['completed_at']
    assert result['accounts_preserved'] is True and result['protected_services_preserved'] is True
    assert result['pages'] == dict(overview_pressure_card=True, overview_bundle_sha256=m['portal_bundles']['js'],
                                   overview_style_sha256=m['portal_bundles']['css'], realtime_pressure_card=True)
    assert result['recovery']['healthy_checks'] >= 20 and result['events_after'] > result['events_before']
    expected = read(HERE / 'model-cases.json')
    for key in ('model_preflight', 'model_runtime'):
        evidence = result[key]
        assert evidence['weight_sha256'] == WEIGHT_SHA and evidence['verified_files'] == 14 and evidence['legacy_outputs_equal'] is True
        assert len(evidence['cases']) == len(expected) == 5
        for obs, reference in zip(evidence['cases'], expected):
            eta = reference['pressure']
            assert obs['status'] == eta['status']
            if 'hours' in eta:
                import math
                assert math.isclose(obs['hours'], eta['hours'], rel_tol=1e-8, abs_tol=1e-8)
            else:
                assert obs['hours'] is None
    live = result['live_pressure']
    assert live['sample'] and live['status']
    if live['status'] == 'ok':
        assert live['pressure']['status'] in ('research','insufficient_inputs')
    else:
        assert live['pressure'] is None
    for key in ('booth2_preflight','booth2_runtime'):
        assert result[key]['passed'] and result[key]['files_verified']==228 and result[key]['external_prefix_parity'] and result[key]['notification_fields_verified']
    assert result['booth2_field']['selectable'] and result['booth2_field']['model_id']=='booth2_display'
    return result


def local_check():
    import gc
    from unittest.mock import patch
    from build_bundle import inventory, MODEL
    import model_release
    m=read(HERE / 'manifest.json')
    assert inventory(HERE / 'candidate') == m['after']
    assert sha(PACKAGE.read_bytes()) == (HERE / 'package-sha256.txt').read_text().strip()
    with ZipFile(PACKAGE) as bundle:
        assert not bundle.testzip() and json.loads(bundle.read('manifest.json')) == m
        assert all(sha(bundle.read('payload/'+name)) == digest for name,digest in m['payload'].items())
        assert not any(p.startswith(('model/','delivery/')) for p in bundle.namelist())
    with ZipFile(HERE.parent / 'company-launch-pressure-20261211' / 'company-launch-pressure.pyz') as baseline:
        weight = baseline.read('model/pressure_energized.npz')
    sys.path[:0] = [str(PACKAGE), str(HERE / 'candidate')]
    import torch
    import update
    import auth_release as auth
    from fastapi.testclient import TestClient
    from api.application import create_app
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model = root / 'real28'
        model_release.stage(MODEL, model, m['base_model_manifest'], weight)
        env = {**os.environ, 'PYTHONPATH': str(HERE / 'candidate')}
        runner = "import json,sys;from model_check import check;print(json.dumps(check(sys.argv[1],json.load(open('model-cases.json',encoding='utf8')))))"
        result = subprocess.run([sys.executable,'-B','-c',runner,str(model)],cwd=HERE,env=env,check=True,capture_output=True,text=True)
        replay = json.loads(result.stdout)
        assert replay['weight_sha256']==WEIGHT_SHA and replay['verified_files']==14
        with patch.dict(os.environ, {'PHASE2_AUTH_ENABLED':'1','PHASE2_AUTH_DATABASE':str(root/'qa.sqlite3'),
                                     'PHASE2_AUTH_SECURE':'0','PHASE2_FIELD_LIVE':'1','PHASE2_HISTORY_API_URL':''}):
            app = create_app(root, suite=True)
            client = TestClient(app, base_url='http://127.0.0.1',follow_redirects=False)
            first, current = secrets.token_urlsafe(28), secrets.token_urlsafe(28)
            store = app.state.accounts
            store.bootstrap(first)
            _, session = store.login('developer',first,'qa')
            store.change_password(session,first,current)
            def request(_, path, payload=None, csrf=None):
                headers = {'Origin':'http://127.0.0.1','X-Phase2-Request':'1'}
                if csrf:
                    headers['X-Phase2-CSRF']=csrf
                response = client.get(path) if payload is None else client.post(path,json=payload,headers=headers)
                response.raise_for_status()
                return response.json() if 'application/json' in response.headers.get('content-type','') else response.content
            with patch.object(auth,'request',side_effect=request):
                pages=update.verify_page(current,m)
            client.close()
            del client, app, store
            gc.collect()
    report = {'release':RELEASE,'package_sha256':sha(PACKAGE.read_bytes()),'application_files':len(m['after']),
              'pages':pages,'model':replay}
    save(HERE/'local-verification.json',(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(report,ensure_ascii=True))


def company_check(port=18890):
    m = read(HERE / 'manifest.json')
    client = build_opener(ProxyHandler({}))
    expected = {n:h for n,h in m['payload'].items() if n.startswith('static/') and n.endswith(('.js','.css'))}
    for kind, digest in m['portal_bundles'].items():
        expected['static/portal-assets/'+digest[:20]+'.'+kind] = digest
    for name,digest in expected.items():
        with client.open(Request(f'http://127.0.0.1:{port}/'+name, headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'}),timeout=12) as response:
            assert response.status == 200 and sha(response.read()) == digest, 'Company asset mismatch: '+name
    content = (HERE/'deployment.download.json').read_bytes()
    receipt = accept_receipt(content)
    report = {'status':'deployed_and_verified','release':RELEASE,'container':receipt['container'],'completed_at':receipt['completed_at'],
              'receipt_sha256':sha(content),'public_assets':expected,'model_runtime':receipt['model_runtime'],
              'recovery':receipt['recovery'],'live_pressure':receipt['live_pressure'],'booth2_field':receipt['booth2_field'], 'booth2_runtime':receipt['booth2_runtime']}
    save(HERE/'verification.json',(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(report,ensure_ascii=True))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--deployed',action='store_true')
    args=cli.parse_args()
    company_check() if args.deployed else local_check()
