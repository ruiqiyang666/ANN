"""Package the Booth2 field display changes against the installed model release."""
import hashlib
import re
import sys
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'company-booth2-display-20261211'
added = set()
changed = {'api/booth2_live.py','static/field-realtime.html','static/css/production-outputs.css',
           'static/js/components/booth2_view.js','static/js/pages/field-realtime.js'}
MODEL = HERE.parents[1] / '.phase2-release/.tmp/electrode-gru-20261118/real28-2s'
sys.path.insert(0, str(HERE / 'candidate'))
from domain.portal_assets import PortalAssets


def sha(content):
    return hashlib.sha256(content).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def portal(root):
    assets = PortalAssets(root)
    page = (root / 'static/portal.html').read_text(encoding='utf8')
    marker = '<script defer src="/static/js/components/site_startup.js'
    page = page.replace(marker, '<script defer src="/static/js/components/model_launch.js?v=20261126-original"></script>\n    ' + marker, 1)
    page = page.replace('</body>', (root / 'static/model-launch.html').read_text(encoding='utf8') + '</body>', 1)
    page = assets.render(page)
    return {ext: sha(assets.bundles[re.search(r'/static/portal-assets/([a-f0-9]+\.' + ext + ')', page)[1]]) for ext in ('js', 'css')}


def main():
    candidate = HERE / 'candidate'
    base = read(OLD / 'manifest.json')
    before = read(OLD / 'deployment.download.json')['application_files']
    assert before == base['after'] == inventory(OLD / 'candidate')
    after = inventory(candidate)
    assert set(after)-set(before) == added and set(before)<=set(after)
    assert {f for f in after if before.get(f) != after[f]} == changed
    bundles = portal(candidate)
    assert bundles == base['portal_bundles']
    m = dict(release=HERE.name, baselines={OLD.name:before}, after=after,
             payload={k:after[k] for k in sorted(changed)}, portal_bundles=bundles,
             base_model_manifest=base['base_model_manifest'], pressure_weight_sha256=base['pressure_weight_sha256'])
    (HERE/'manifest.json').write_text(json.dumps(m,indent=2)+'\n', encoding='utf8', newline='\n')
    original = OLD/'company-booth2-display.pyz'
    assert sha(original.read_bytes()) == (OLD/'package-sha256.txt').read_text().strip()
    with ZipFile(original) as archive:
        entries = {n: archive.read(n) for n in ('__main__.py','company_base.py','alignment.py','auth_release.py','background.py')}
    for name in ('update.py','installer_regression.py','model_release.py','model_check.py','model-cases.json','manifest.json'):
        entries[name] = (HERE/name).read_bytes()
    for name in ('booth2_release.py','booth2_check.py'):
        entries[name] = (HERE/name).read_bytes()
    for name in changed:
        entries['payload/'+name] = (candidate/name).read_bytes()
    package = HERE/'company-booth2-board.pyz'
    with ZipFile(package,'w') as archive:
        for name,body in sorted(entries.items()):
            archive.writestr(ZipInfo(name,(2026,12,11,0,0,0)),body,compress_type=ZIP_DEFLATED)
    digest = sha(package.read_bytes())
    (HERE/'package-sha256.txt').write_text(digest+'\n', encoding='ascii')
    print(digest)


if __name__ == '__main__':
    main()
