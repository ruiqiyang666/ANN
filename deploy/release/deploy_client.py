"""Deploy with the user's OpenSSH console and collect the receipt on the upload connection."""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from verify_delivery import HERE, PACKAGE, PREVIOUS, RELEASE, accept_receipt, save, sha

HOST = 'dell@100.124.199.14'
ATTEMPT = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
STATE = HERE / 'client-status.json'


def status(stage, **fields):
    record = {'stage': stage, 'at': datetime.now(timezone.utc).isoformat(), **fields}
    save(STATE, (json.dumps(record, indent=2) + '\n').encode())
    print(stage, flush=True)


@contextmanager
def client_lock():
    with (HERE / 'client.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # Closing the handle releases the lock, including on a client failure.


def ssh_args(purpose, tty=False):
    log = HERE / f'ssh-{ATTEMPT}-{purpose}.log'
    args = ['ssh.exe' if os.name == 'nt' else 'ssh', '-E', str(log),
            '-o', 'LogLevel=VERBOSE', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=15', '-o', 'ConnectionAttempts=1',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=5']
    windows_hosts = Path('/mnt/c/Users/Frank/.ssh/known_hosts')
    if os.name != 'nt' and windows_hosts.is_file():
        args += ['-o', 'UserKnownHostsFile=' + str(windows_hosts)]
    return [*args, '-tt' if tty else '-T', '--', HOST], log


def checked(code, purpose, log):
    if not code:
        return
    detail = ''
    if code == 255 and log.is_file():
        # OpenSSH connection messages only. Remote terminal I/O is never logged here.
        try:
            lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
            errors = [s for s in lines if re.search(
                r'denied|timed out|timeout|not responding|closed|reset|refused|failed|unreachable|broken pipe|verification|resolve hostname',
                s, re.I)]
            if errors:
                detail = ' ' + errors[-1].strip()
        except OSError:
            pass
    raise RuntimeError(f'{purpose} exited {code}.{detail} OpenSSH log: {log.name}')


def receipt_path(release):
    return f'/home/dell/phase2/exports/{release}/deployment.json'


def send_receipts():
    def frame(path):
        return f"sha256sum -- {path} && base64 -w0 -- {path} && printf '\\n'"
    prior = receipt_path(PREVIOUS)
    return frame(receipt_path(RELEASE)) + f' || exit 1; if test -r {prior}; then {frame(prior)} || :; fi'


def decode_frame(lines, release):
    if len(lines) != 2:
        raise ValueError('Incomplete receipt for ' + release)
    body = base64.b64decode(lines[1], validate=True)
    if lines[0] != f'{sha(body)}  {receipt_path(release)}'.encode('ascii'):
        raise ValueError('Receipt checksum or path mismatch for ' + release)
    return body


def store_receipts(output):
    lines = output.splitlines()
    body = decode_frame(lines[:2], RELEASE)
    receipt = accept_receipt(body)
    save(HERE / 'deployment.download.json', body)
    if len(lines) > 2:
        try:
            prior = decode_frame(lines[2:], PREVIOUS)
            old = json.loads(prior)
            manifest = json.loads((HERE / 'manifest.json').read_bytes())
            if (old['release'] == PREVIOUS and old['status'] == 'ready'
                    and old['application_files'] == manifest['baselines'][PREVIOUS]):
                save(HERE / 'prior-server-receipt.json', prior)
        except (ValueError, KeyError, OSError):
            print('Previous release receipt could not be archived.', flush=True)
    status('receipt_verified', container=receipt['container'], sha256=sha(body))


def upload_command(remote, digest, size):
    part = remote + '.' + uuid.uuid4().hex + '.part'
    # The remote shell asks for exactly the encoded archive; the subsequent line
    # is sent only when installation has finished. Both paths use the same SSH login.
    return (
        f"set -e; umask 077; trap 'rm -f -- {part}' 0; "
        "printf 'PHASE2_READY\\n'; "
        f'head -c {size} | base64 -d > {part}; '
        f"echo '{digest}  {part}' | sha256sum -c --status - || "
        "{ echo 'Uploaded package checksum mismatch' >&2; exit 1; }; "
        f"mv -- {part} {remote}; printf 'PHASE2_STAGED\\n'; "
        'IFS= read -r request || exit 0; test "$request" = receipt || exit 0; '
        + send_receipts()
    )


def expect_marker(proc, marker, log):
    line = proc.stdout.readline()
    if line.rstrip(b'\r\n') != marker:
        if not line:
            checked(proc.wait(), 'Transfer SSH', log)
        raise RuntimeError(f'Transfer did not acknowledge {marker.decode()}. OpenSSH log: {log.name}')


def receive():
    args, log = ssh_args('receive')
    status('collecting_server_receipt', ssh_log=log.name)
    print('Enter the company SSH password at the OpenSSH prompt to retrieve the receipt.', flush=True)
    result = subprocess.run([*args, send_receipts()], stdout=subprocess.PIPE)
    checked(result.returncode, 'Receipt SSH', log)
    store_receipts(result.stdout)


def run(action):
    if not __debug__:
        raise RuntimeError('Run without Python optimization so all receipt checks are active.')
    if action == 'receive':
        receive()
        return
    package = PACKAGE.read_bytes()
    digest = sha(package)
    if (HERE / 'package-sha256.txt').read_text().strip() != digest:
        raise ValueError('Local package checksum mismatch')
    encoded = base64.b64encode(package)
    name = f'company-booth2-board-{digest[:12]}.pyz'
    remote, installed = '/home/dell/' + name, '/root/' + name
    args, log = ssh_args('transfer')
    status('waiting_for_company_ssh', ssh_log=log.name, transport='native_openssh')
    print('1/2  Enter the company SSH password to transfer the verified package.', flush=True)
    with subprocess.Popen([*args, upload_command(remote, digest, len(encoded))],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as transfer:
        try:
            expect_marker(transfer, b'PHASE2_READY', log)
            status('uploading_verified_package', ssh_log=log.name)
            transfer.stdin.write(encoded)
            transfer.stdin.flush()
            expect_marker(transfer, b'PHASE2_STAGED', log)
            args, install_log = ssh_args('install', tty=True)
            status('server_selftest_authentication_and_installation', ssh_log=install_log.name)
            print('2/2  Enter the company SSH password again, then follow the sudo and dashboard developer prompts.', flush=True)
            command = (f"echo '{digest}  {remote}' | sha256sum -c - && "
                       f"python3 -B {remote} self-test && sudo install -m 0600 -- {remote} {installed} && "
                       f"echo '{digest}  {installed}' | sudo sha256sum -c - && sudo python3 -B {installed} {action}")
            # All three handles inherit the console. Only OpenSSH and the remote
            # programs handle credentials, terminal echo and their prompts.
            checked(subprocess.run([*args, command]).returncode, 'Installation SSH', install_log)
            if action == 'rollback':
                status('rollback_command_completed')
                return
            status('collecting_server_receipt', ssh_log=log.name)
            try:
                output, _ = transfer.communicate(input=b'receipt\n', timeout=50)
                checked(transfer.returncode, 'Receipt transfer', log)
                store_receipts(output)
            except (BrokenPipeError, OSError, ValueError, AssertionError, KeyError,
                    RuntimeError, subprocess.TimeoutExpired) as error:
                print(f'Installation returned successfully. Retrying only the receipt: {error}', flush=True)
                receive()
        finally:
            if transfer.poll() is None:
                transfer.terminate()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', nargs='?', default='start', choices=('start', 'receive', 'rollback'))
    action = cli.parse_args().action
    try:
        with client_lock():
            try:
                run(action)
            except (Exception, KeyboardInterrupt) as exc:
                previous = json.loads(STATE.read_bytes()) if STATE.is_file() else {}
                problem = str(exc) or type(exc).__name__
                status('client_failed', failed_stage=previous.get('stage'),
                       ssh_log=previous.get('ssh_log'), error=problem)
                print(problem, file=sys.stderr, flush=True)
                sys.exit(1)
    except OSError as exc:
        sys.exit(f'Could not acquire the local deployment lock: {exc}')
