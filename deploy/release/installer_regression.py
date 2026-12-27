"""Test the frozen transaction. The POSIX worker test uses real fork, HUP and flock."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT if ROOT.suffix == '.pyz' else ROOT / 'company-booth2-board.pyz'
if os.name == 'posix':
    import fcntl
else:
    import msvcrt
sys.path.insert(0, str(ARCHIVE))
import update as u
import alignment as a
import background as bg
import company_base as base
import auth_release as auth


class Fixture:
    def __init__(self, version=u.PREVIOUS):
        self.version = version

    def __enter__(self):
        self.stack = ExitStack()
        if os.name != 'posix':
            self.stack.enter_context(patch.object(a, 'export_owner', return_value=(0,0)))
            self.stack.enter_context(patch.object(os, 'chown', create=True))
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.state = self.root / 'releases' / u.RELEASE
        self.output = self.root / 'exports' / u.RELEASE / 'deployment.json'
        self.m, self.payload = u.load()
        self.before = {'Id': 'before', 'Image': 'sha256:before', 'Config': {'Image': 'before'},
                       'State': {'Health': {'Status': 'healthy'}}, 'RestartCount': 0}
        self.after = {**self.before, 'Id': 'after', 'Image': 'sha256:after', 'Config': {'Image': 'after'}}
        self.current = self.before
        self.files = self.m['baselines'][self.version]
        self.protection = {'containers': {'collector': 'untouched'}, 'collector': 'same'}
        self.previous = self.state.parent / self.version
        self.previous.mkdir(parents=True)
        cfg = {'services': {base.SERVICE: {'image': self.before['Image'], 'environment': {
            'PHASE2_VERSION': self.version, 'PHASE2_FIELD_LIVE': '1', 'PHASE2_AUTH_ENABLED': '1'}}}}
        base.save(self.previous / 'compose.json', cfg)
        base.save(self.previous / 'transaction.json', {'image': self.before['Image'], 'accounts': 'unchanged', 'protected': self.protection})
        self.stack.enter_context(patch.object(u, 'STATE', self.state))
        self.stack.enter_context(patch.object(u, 'EXPORT', self.output))
        for name in ['RELEASE', 'STATE', 'EXPORT', 'ALLOWED']:
            self.stack.enter_context(patch.object(a, name, getattr(a, name)))
        u.configure()
        self.stack.enter_context(patch.object(base, 'inspect_target', side_effect=lambda **kw: self.current))
        self.stack.enter_context(patch.object(base, 'app_files', side_effect=lambda cid: {'root': '/app/simulation/pipeline', 'files': self.files}))
        self.stack.enter_context(patch.object(base, 'protected', side_effect=lambda cid: self.protection))
        self.stack.enter_context(patch.object(a, 'accounts', return_value='unchanged'))
        self.stack.enter_context(patch.object(a, 'matches', side_effect=lambda target, path: base.read(path)['services'][base.SERVICE]['image'] == target['Image']))
        self.stack.enter_context(patch.object(a, 'assets', return_value=True))
        self.build = self.stack.enter_context(patch.object(a, 'build', return_value=self.after['Image']))
        self.up = self.stack.enter_context(patch.object(base, 'up', side_effect=self.switch))
        self.stack.enter_context(patch.object(base, 'run', side_effect=AssertionError('No real Docker or external command in isolation')))
        self.stack.enter_context(patch.object(base, 'lock', side_effect=self.lock))
        self.prompt = self.stack.enter_context(patch.object(u.getpass, 'getpass', return_value='isolated-test-only'))
        self.credentials = self.stack.enter_context(patch.object(u, 'credentials', return_value=100))
        self.model_report = {'verified_files':14, 'weight_sha256':u.models.WEIGHT_SHA, 'legacy_outputs_equal':True}
        self.prepare = self.stack.enter_context(patch.object(u,'prepare_model',return_value=self.model_report))
        self.stack.enter_context(patch.object(u,'verify_installed_model',return_value='/data/real28'))
        self.stack.enter_context(patch.object(u.models,'runtime_check',return_value=self.model_report))
        self.stack.enter_context(patch.object(u,'live_pressure',return_value={'status':'unpowered','pressure':None}))
        self.stack.enter_context(patch.object(u.booth,'prepare',return_value={'passed':True}))
        self.stack.enter_context(patch.object(u.booth,'run_check',return_value={'passed':True}))
        self.stack.enter_context(patch.object(u.booth,'verify_mount',return_value=True))
        self.stack.enter_context(patch.object(u.booth,'live',return_value={'status':'unpowered'}))
        self.page = self.stack.enter_context(patch.object(u, 'verify_page', return_value={
            'overview_pressure_card': True, 'overview_bundle_sha256':'a'*64,
            'realtime_pressure_card':True, 'overview_style_sha256':self.m['portal_bundles']['css']}))
        self.stack.enter_context(patch.object(auth, 'verify_live', return_value={'events_before': 100, 'events_after': 130}))
        self.watch = self.stack.enter_context(patch.object(u, 'watch'))
        self.detach = self.stack.enter_context(patch.object(bg, 'detached', side_effect=lambda job, fn: (fn(), 123)[1]))
        self.recovery = self.stack.enter_context(patch.object(a, 'verify_recovery', return_value={'healthy_checks': 50, 'distinct_prediction_times': 22}))
        return self

    def switch(self, path):
        self.current = self.after if path.name == 'compose.json' and path.parent == self.state else self.before
        self.files = self.m['after'] if self.current == self.after else self.m['baselines'][self.version]

    @contextmanager
    def lock(self):
        with (self.root / 'lock').open('a') as stream:
            if os.name == 'posix':
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                try: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error: raise BlockingIOError('test lock held') from error
            yield

    def __exit__(self, *args):
        self.stack.close()


class InstallerChecks(unittest.TestCase):
    def test_authenticated_bundles_and_pressure_card(self):
        manifest, _ = u.load()
        bodies = {'js': b'launch JavaScript', 'css': b'launch stylesheet'}
        manifest['portal_bundles'] = {k:a.digest(v) for k,v in bodies.items()}
        links = {'/static/portal-assets/'+manifest['portal_bundles'][k][:20]+'.'+k:v for k,v in bodies.items()}
        home = b'<script id="auth-state"></script><body data-field-live="true"><div id="modelLaunch"><div id="equipmentEta">'
        home += ' '.join(links).encode()
        field = b'<script id="auth-state"></script><div id="pressureTimeTitle"><script src="/static/js/shared/pressure_time.js">'
        field += b'<section id="booth2Results"><dl class="booth2-times"></dl><dl class="booth2-record"></dl></section><script src="/static/js/components/booth2_view.js"></script>'
        routes = {'/api/auth/login':{'csrf':'test'},'/api/auth/logout':{},'/':home,'/workbench/realtime-ann':field, **links}
        with patch.object(auth,'request',side_effect=lambda _,path,*args: routes[path]):
            self.assertTrue(u.verify_page('test',manifest)['realtime_pressure_card'])
            for key in ['/', '/workbench/realtime-ann', *links]:
                with self.subTest(key=key), patch.dict(routes,{key:b'wrong'}), self.assertRaises(RuntimeError):
                    u.verify_page('test',manifest)

    def test_existing_booth2_mount_is_reused_for_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory)
            source = (baseline / "booth2").resolve()
            target = {"Mounts":[{"Destination":u.booth.MOUNT,"Type":"bind","RW":False,"Source":str(source)}]}
            bind = {"target":u.booth.MOUNT,"type":"bind","source":str(source),"read_only":True}
            service = {"volumes":[bind]}
            with patch.object(u.booth,"run_check",return_value="verified") as run:
                self.assertEqual(u.booth.prepare(None,Path("release"),baseline,service,target,"image","/app"),"verified")
                self.assertEqual(run.call_args.kwargs["source"],source)
                self.assertEqual(service["volumes"],[bind])
                for key,value in [("read_only",False),("source",str(baseline/"other"))]:
                    with self.subTest(key=key), patch.dict(bind,{key:value}), self.assertRaises(ValueError):
                        u.booth.prepare(None,Path("release"),baseline,service,target,"image","/app")
                with patch.dict(target["Mounts"][0],{"RW":True}), self.assertRaises(ValueError):
                    u.booth.prepare(None,Path("release"),baseline,service,target,"image","/app")

    def test_label_deployment_reuses_the_verified_model_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)/u.RELEASE
            source = Path(tmp)/'company-launch-pressure-20261211'/'real28'
            bind = {'type':'bind','source':str(source),'target':'/data/real28','read_only':True}
            cfg = {'services':{base.SERVICE:{'volumes':[bind]}}}
            target = {'Config':{'Cmd':['serve','--real28','/data/real28']},
                      'Mounts':[{'Destination':'/data/real28','Source':str(source),'Type':'bind','RW':False}]}
            m, _ = u.load()
            with patch.object(u,'STATE',state), patch.object(u.models,'verify_directory') as verify:
                with patch.object(u.models,'runtime_check',return_value='verified') as check:
                    self.assertEqual(u.prepare_model(cfg,target,m,'candidate-image','/app'),'verified')
                    self.assertEqual(check.call_args.kwargs['source'],str(source))
                verify.assert_called_once_with(source,u.models.manifest_for(m['base_model_manifest']))
                self.assertEqual(cfg['services'][base.SERVICE]['volumes'][0]['source'],str(source))
                with patch.object(u,'STATE',Path(tmp)/'different-root'/u.RELEASE), self.assertRaises(RuntimeError):
                    u.existing_model(cfg,target,m)

    def test_only_read_only_matching_model_mount_is_accepted(self):
        bind={'type':'bind','target':'/data/real28','source':'/models/base','read_only':True}
        cfg={'services':{'suite':{'volumes':[bind]}}}
        mount={'Type':'bind','Destination':'/data/real28','Source':'/models/base','RW':False}
        target={'Config':{'Cmd':['--real28','/data/real28']},'Mounts':[mount]}
        self.assertIs(u.models.volume(cfg,target,'suite'),bind)
        for key, value in [('RW',True), ('Source','/different'), ('Destination','/different')]:
            with self.subTest(key=key), patch.dict(mount,{key:value}), self.assertRaises(ValueError):
                u.models.volume(cfg,target,'suite')

    def test_failed_model_preflight_leaves_baseline_running(self):
        with Fixture() as h:
            h.prepare.side_effect = RuntimeError('model failed')
            with self.assertRaisesRegex(RuntimeError,'model failed'):
                u.start(h.m,h.payload)
            h.up.assert_not_called()
            self.assertEqual(h.current,h.before)

    def test_only_js_and_css_are_compared_without_a_login(self):
        manifest, payload = u.load()
        paths = []
        def request(client,path):
            paths.append(path)
            return {'authentication':True} if path=='/auth/health' else payload[path.lstrip('/')]
        with patch.object(a,'ALLOWED',u.ALLOWED), patch.object(auth,'request',side_effect=request):
            a.assets(manifest,'after')
        self.assertEqual(set(paths),{'/auth/health'} | {'/'+n for n in u.ALLOWED if n.endswith(('.js','.css'))})

    def test_frozen_package_and_only_reviewed_changes(self):
        manifest, payload = u.load()
        self.assertEqual(len(manifest['after']), 177)
        self.assertEqual(set(payload), u.ALLOWED)
        self.assertEqual({n for n in manifest['after'] if manifest['after'][n] != manifest['baselines'][u.PREVIOUS].get(n)}, u.ALLOWED)

    def test_known_baseline_deploys_once_and_saves_full_receipt(self):
        for version in sorted(u.BASELINES):
            with self.subTest(version=version), Fixture(version) as h:
                u.start(h.m, h.payload)
                receipt = base.read(h.output)
                self.assertEqual(receipt['status'], 'ready')
                self.assertEqual(receipt['previous'], version)
                self.assertEqual(receipt['application_files'], h.m['after'])
                self.assertTrue(receipt['pages']['realtime_pressure_card'])
                self.assertEqual(receipt['model_runtime'], h.model_report)
                self.assertTrue(receipt['pages']['overview_pressure_card'])
                self.assertEqual(receipt['container'], 'after')
                self.assertTrue(receipt['accounts_preserved'])
                h.up.assert_called_once_with(h.state / 'compose.json')
                self.assertTrue((h.state / 'previous-compose.json').exists())

    def test_export_directory_failure_happens_before_build_or_switch(self):
        with Fixture() as h, patch.object(a, 'prepare_export', side_effect=OSError('isolated disk failure')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                u.start(h.m, h.payload)
            h.build.assert_not_called()
            h.up.assert_not_called()
            h.prompt.assert_not_called()

    def test_export_failure_keeps_verified_service_then_only_reexports(self):
        with Fixture() as h:
            with patch.object(a, 'export_receipt', side_effect=OSError('isolated export failure')):
                with self.assertRaisesRegex(OSError, 'export failure'):
                    u.start(h.m, h.payload)
            self.assertEqual(h.current['Id'], 'after')
            self.assertEqual(base.read(h.state / 'activation.json')['status'], 'ready')
            h.build.reset_mock(); h.up.reset_mock(); h.prompt.reset_mock(); h.recovery.reset_mock()
            u.start(h.m, h.payload)
            self.assertEqual(base.read(h.output)['status'], 'ready')
            h.build.assert_not_called(); h.up.assert_not_called(); h.prompt.assert_not_called(); h.recovery.assert_not_called()

    def test_runtime_failure_restores_the_exact_previous_release(self):
        with Fixture() as h:
            h.recovery.side_effect = RuntimeError('isolated stale inference')
            with self.assertRaisesRegex(RuntimeError, 'stale inference'):
                u.start(h.m, h.payload)
            self.assertEqual(h.current['Id'], 'before')
            self.assertEqual(h.up.call_count, 2)
            self.assertEqual(h.up.call_args.args[0], h.state / 'previous-compose.json')
            self.assertEqual(base.read(h.state / 'activation.json')['status'], 'rolled_back')
            self.assertFalse(h.output.exists())

    def test_unknown_source_refuses_update(self):
        with Fixture() as h:
            h.files = {**h.files, 'unexpected': 'hash'}
            with self.assertRaises(RuntimeError): u.start(h.m, h.payload)
            h.up.assert_not_called(); h.build.assert_not_called(); h.prompt.assert_not_called()

    def test_preserve_the_services_present_when_this_update_starts(self):
        with Fixture() as h:
            h.protection = {'containers': {'collector': 'current'}, 'collector': 'same'}
            u.start(h.m,h.payload)
            self.assertEqual(base.read(h.state/'transaction.json')['protected'],h.protection)

    def test_verified_rollback_can_be_retried_from_running_baseline(self):
        with Fixture() as h:
            u.start(h.m,h.payload)
            u.rollback(base.read(h.state/'transaction.json'),h.m)
            self.assertEqual(h.current['Image'],h.before['Image'])
            u.start(h.m,h.payload)
            self.assertEqual(h.current['Image'],h.after['Image'])

    def test_drift_during_build_prevents_container_switch(self):
        with Fixture() as h:
            def change(*args):
                h.protection = {'containers': {}, 'collector': 'changed'}
                return h.after['Image']
            h.build.side_effect = change
            with self.assertRaises(RuntimeError): u.start(h.m, h.payload)
            h.up.assert_not_called()

    def test_invalid_credentials_prevent_background_deploy(self):
        with Fixture() as h:
            h.credentials.side_effect = RuntimeError('isolated authentication failure')
            with self.assertRaisesRegex(RuntimeError, 'authentication failure'): u.start(h.m, h.payload)
            h.detach.assert_not_called(); h.up.assert_not_called(); h.build.assert_not_called()

    def test_running_job_reconnects_and_does_not_launch_another_worker(self):
        with Fixture() as h:
            job = h.state / 'jobs' / ('a' * 32)
            job.mkdir(parents=True)
            base.save(h.state / 'job-current.json', {'job': job.name})
            with patch.object(bg, 'job_alive', return_value=True): u.start(h.m, h.payload)
            h.watch.assert_called_once_with(job)
            h.detach.assert_not_called(); h.prompt.assert_not_called(); h.up.assert_not_called()

    def test_incomplete_current_candidate_is_observed_without_restart(self):
        with Fixture() as h:
            u.start(h.m, h.payload)
            (h.state / 'activation.json').unlink()
            h.up.reset_mock(); h.build.reset_mock()
            u.start(h.m, h.payload)
            self.assertFalse(base.read(h.output)['deployment_or_restart_performed'])
            h.up.assert_not_called(); h.build.assert_not_called()

    def test_incorrect_served_overview_restores_previous_dashboard(self):
        with Fixture() as h:
            h.page.side_effect = RuntimeError('overview bundle mismatch')
            with self.assertRaisesRegex(RuntimeError, 'overview bundle mismatch'):
                u.start(h.m,h.payload)
            self.assertEqual(h.current['Id'], 'before')
            self.assertFalse(h.output.exists())

    def test_existing_deployment_lock_prevents_any_new_work(self):
        with Fixture() as h, h.lock():
            with self.assertRaises(BlockingIOError): u.start(h.m, h.payload)
            h.up.assert_not_called(); h.build.assert_not_called(); h.prompt.assert_not_called()

    @unittest.skipUnless(os.name=='posix','Requires POSIX fork, SIGHUP and flock')
    def test_actual_child_survives_parent_hangup_and_retains_flock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'job').mkdir()
            source = '''import sys,time,fcntl
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import background as bg
root=Path(sys.argv[2])
def work():
 end=time.monotonic()+10
 while not (root/'continue').exists():
  if time.monotonic()>end:raise RuntimeError('test gate timeout')
  time.sleep(.05)
 (root/'child-finished').write_text('done')
with (root/'lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 pid=bg.detached(root/'job',work)
 (root/'parent-ready').write_text(str(pid))
 time.sleep(20)
'''
            script = root / 'parent.py'
            script.write_text(source)
            parent = subprocess.Popen([sys.executable, '-B', str(script), str(ARCHIVE), str(root)], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                end = time.monotonic() + 5
                while time.monotonic() < end and not (root / 'parent-ready').exists(): time.sleep(.05)
                self.assertTrue((root / 'parent-ready').exists())
                pid = int((root / 'parent-ready').read_text())
                os.kill(parent.pid, signal.SIGHUP)
                parent.wait(timeout=3)
                self.assertEqual(parent.returncode, -signal.SIGHUP)
                self.assertNotEqual(os.getsid(pid), os.getsid(0))
                with (root / 'lock').open('a') as lock:
                    with self.assertRaises(BlockingIOError): fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                (root / 'continue').write_text('go')
                end = time.monotonic() + 5
                while time.monotonic() < end and bg.read_status(root / 'job')['status'] != 'ready': time.sleep(.05)
                self.assertEqual(bg.read_status(root / 'job')['status'], 'ready')
                self.assertEqual((root / 'child-finished').read_text(), 'done')
            finally:
                (root / 'continue').write_text('go')
                if parent.poll() is None: parent.terminate(); parent.wait(timeout=3)


def run():
    u.ARCHIVE = ARCHIVE
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InstallerChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
