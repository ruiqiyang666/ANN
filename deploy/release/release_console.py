"""Transfer, activate and verify over one interactive company OpenSSH login."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
import shlex
import socket
import subprocess
import sys
import threading
from deploy_client import STATE, checked, client_lock, receipt_path, ssh_args, status, store_receipts
from verify_delivery import HERE, PACKAGE, RELEASE, company_check, sha

REMOTE_FETCH = """
import hashlib,os,pathlib,sys,tempfile,urllib.request
url,expected,size,location=sys.argv[1:]
dest=pathlib.Path(location)
if not dest.exists():
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(url,timeout=90) as response:
        data=response.read(int(size)+1)
    if len(data)!=int(size) or hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('Transfer size or hash mismatch')
    fd,name=tempfile.mkstemp(dir=dest.parent,suffix='.part')
    part=pathlib.Path(name)
    try:
        with os.fdopen(fd,'wb') as out:
            out.write(data);out.flush();os.fsync(out.fileno())
        try:os.link(part,dest)
        except FileExistsError:pass
    finally:part.unlink(missing_ok=True)
if dest.is_symlink() or hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:
    raise ValueError('Staged package checksum mismatch')
print('Booth2 display update verified on company server.',flush=True)
"""
BEGIN=b'\x1eBOOTH2_RECEIPT\x1e'
END=b'\x1eBOOTH2_END\x1e'


def relay(stream,mark,send,part=b''):
    while mark not in part:
        keep=next((n for n in range(min(len(part),len(mark)-1),0,-1) if part.endswith(mark[:n])),0)
        if len(part)>keep:
            send(part[:len(part)-keep])
            part=part[len(part)-keep:]
        chunk=stream.read1(4096)
        if not chunk:
            raise EOFError("Company SSH closed before the receipt arrived")
        part+=chunk
    before,_,after=part.partition(mark)
    send(before)
    return after


def output(body):
    sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()


def run():
    data=PACKAGE.read_bytes()
    digest=sha(data)
    assert digest==(HERE/'package-sha256.txt').read_text().strip()
    token='/'+secrets.token_urlsafe(32)
    class PackageHandler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_GET(self):
            if self.path!=token:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)
    server=ThreadingHTTPServer(('127.0.0.1',0),PackageHandler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    remote_port=46000+secrets.randbelow(13500)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        verify_port=s.getsockname()[1]
    args,log=ssh_args('single-login',tty=True)
    point=args.index('--')
    args[point:point]=['-o','ExitOnForwardFailure=yes','-R',f'127.0.0.1:{remote_port}:127.0.0.1:{server.server_port}',
                       '-L',f'127.0.0.1:{verify_port}:127.0.0.1:18790']
    name='company-booth2-board-'+digest[:12]+'.pyz'
    user_path='/home/dell/'+name
    installed='/root/'+name
    fetch=shlex.join(['python3','-B','-c',REMOTE_FETCH,f'http://127.0.0.1:{remote_port}{token}',digest,str(len(data)),user_path])
    receipt=receipt_path(RELEASE)
    command=(fetch+f" && python3 -B {user_path} self-test && sudo install -m 0600 -- {user_path} {installed} "
             +f"&& echo '{digest}  {installed}' | sudo sha256sum -c - && sudo python3 -B {installed} start "
             +f"&& printf '\\036BOOTH2_RECEIPT\\036' && sha256sum -- {receipt} && base64 -w0 -- {receipt} "
             +"&& printf '\\n\\036BOOTH2_END\\036' && sleep 110")
    try:
        status('waiting_for_single_interactive_login',ssh_log=log.name)
        print('One company SSH login. Then follow the sudo and dashboard prompts.',flush=True)
        with subprocess.Popen([*args,command],stdout=subprocess.PIPE) as proc:
            try:
                rest=relay(proc.stdout,BEGIN,output)
                body=io.BytesIO()
                relay(proc.stdout,END,body.write,rest)
                store_receipts(body.getvalue().strip(b'\r\n'))
                company_check(port=verify_port)
                status('deployed_and_verified')
            except EOFError:
                checked(proc.wait(),'Model installation SSH',log)
                raise
            finally:
                if proc.poll() is None:proc.terminate()
    finally:
        server.shutdown()
        server.server_close()


if __name__=='__main__':
    try:
        with client_lock():
            run()
    except (OSError,ValueError,RuntimeError,EOFError,AssertionError) as exc:
        prior=json.loads(STATE.read_bytes()) if STATE.is_file() else {}
        status('client_failed',failed_stage=prior.get('stage'),error=str(exc),ssh_log=prior.get('ssh_log'))
        sys.exit(str(exc))
