"""Stage a verified real28 directory and select it with one read-only Compose bind."""
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

WEIGHT = 'models/pressure_energized.npz'
WEIGHT_SHA = 'b35feddcdd75e67481a027f7f28af88ae11eb4cc813dd84195c2989666ad4e50'


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def manifest_for(base_manifest):
    result = copy.deepcopy(base_manifest)
    if WEIGHT in result['files']:
        raise ValueError('Baseline already registers a pressure-time model.')
    result['files'][WEIGHT] = WEIGHT_SHA
    return result


def verify_directory(folder, manifest):
    if json.loads((folder / 'manifest.json').read_text(encoding='utf8')) != manifest:
        raise ValueError('Mounted model manifest differs from the reviewed version.')
    for name, expected in manifest['files'].items():
        if digest(folder / name) != expected:
            raise ValueError('Model checksum mismatch: ' + name)


def volume(config, target, service):
    command = target['Config']['Cmd']
    dest = command[command.index('--real28') + 1]
    binds = [v for v in config['services'][service]['volumes'] if v.get('target') == dest]
    mounts = [v for v in target['Mounts'] if v['Destination'] == dest]
    if len(binds) != 1 or len(mounts) != 1:
        raise ValueError('Expected one mounted default model.')
    bind, mount = binds[0], mounts[0]
    if (bind['type'] != 'bind' or bind.get('read_only') is not True or mount['Type'] != 'bind'
            or mount['RW'] or Path(bind['source']).resolve() != Path(mount['Source']).resolve()):
        raise ValueError('Default model must match the running read-only bind.')
    return bind


def stage(source, dest, base_manifest, weight):
    if hashlib.sha256(weight).hexdigest() != WEIGHT_SHA:
        raise ValueError('Unexpected pressure-time weight.')
    verify_directory(source, base_manifest)
    after = manifest_for(base_manifest)
    if dest.exists():
        verify_directory(dest, after)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        staging = Path(scratch) / 'real28'
        for name in base_manifest['files']:
            dst = staging / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dst)
        (staging / WEIGHT).write_bytes(weight)
        (staging / 'manifest.json').write_text(json.dumps(after, ensure_ascii=False, indent=2), encoding='utf8')
        for path in [staging, *staging.rglob('*')]:
            path.chmod(0o755 if path.is_dir() else 0o644)
        verify_directory(staging, after)
        staging.rename(dest)


def runtime_check(run, archive, app_root, target_path, *, image=None, source=None, container=None):
    with ZipFile(archive) as package:
        program = package.read('model_check.py').decode('utf8')
        fixtures = base64.b64encode(package.read('model-cases.json')).decode('ascii')
    if container:
        cmd = ['docker', 'exec', '--workdir', app_root, container, 'python']
    else:
        cmd = ['docker', 'run', '--rm', '--network', 'none', '--workdir', app_root, '--mount',
               f'type=bind,source={source},target={target_path},readonly', '--entrypoint', 'python', image]
    report = json.loads(run(*cmd, '-B', '-c', program, target_path, fixtures))
    if report.get('weight_sha256') != WEIGHT_SHA or report.get('verified_files') != 14 or not report.get('legacy_outputs_equal'):
        raise ValueError('Model runtime evidence is incomplete.')
    return report
