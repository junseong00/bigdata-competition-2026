# 최소 CDP 클라이언트: headless Chrome을 --remote-debugging-pipe(fd 3/4)로 조종한다. 외부 패키지 없음.
import os, json, time, select, signal, subprocess, shutil, fcntl, base64
from pathlib import Path

CHROME = '/usr/bin/google-chrome'


class Chrome:
    def __init__(self, workdir, extra_args=()):
        self.workdir = Path(workdir)
        self.profile = self.workdir / 'chrome_profile'
        if self.profile.exists():
            shutil.rmtree(self.profile)
        self.profile.mkdir(parents=True)
        r1, w1 = os.pipe()   # 우리 -> chrome(fd 3)
        r2, w2 = os.pipe()   # chrome(fd 4) -> 우리
        # 자식에서 3·4번과 겹치지 않게 높은 번호로 옮긴다
        hr1 = fcntl.fcntl(r1, fcntl.F_DUPFD_CLOEXEC, 20)
        hw2 = fcntl.fcntl(w2, fcntl.F_DUPFD_CLOEXEC, 20)
        os.close(r1); os.close(w2)

        def pre():
            os.dup2(hr1, 3)   # dup2는 새 fd의 CLOEXEC를 지운다
            os.dup2(hw2, 4)

        args = [CHROME, '--headless=new', '--remote-debugging-pipe', f'--user-data-dir={self.profile}',
                '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-background-networking',
                '--disable-sync', '--disable-component-update', '--disable-default-apps', '--mute-audio',
                '--disable-features=Translate,MediaRouter,OptimizationHints', '--metrics-recording-only',
                '--password-store=basic', '--use-mock-keychain', *extra_args, 'about:blank']
        self.log = open(self.workdir / 'chrome_stderr.log', 'ab')
        self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log,
                                     preexec_fn=pre, close_fds=False, start_new_session=True)
        os.close(hr1); os.close(hw2)
        self.w = w1
        self.r = r2
        self.buf = b''
        self.mid = 0
        self.events = []
        self.session = None

    # -------------------------------------------------- 저수준
    def _send(self, method, params=None, session=True):
        self.mid += 1
        msg = {'id': self.mid, 'method': method, 'params': params or {}}
        if session and self.session:
            msg['sessionId'] = self.session
        data = json.dumps(msg).encode() + b'\0'
        while data:
            n = os.write(self.w, data)
            data = data[n:]
        return self.mid

    def _read_msgs(self, timeout):
        rl, _, _ = select.select([self.r], [], [], timeout)
        if not rl:
            return []
        chunk = os.read(self.r, 1 << 20)
        if not chunk:
            raise RuntimeError('chrome pipe closed')
        self.buf += chunk
        out = []
        while b'\0' in self.buf:
            m, self.buf = self.buf.split(b'\0', 1)
            out.append(json.loads(m))
        return out

    def call(self, method, params=None, session=True, timeout=60):
        mid = self._send(method, params, session)
        t0 = time.time()
        while time.time() - t0 < timeout:
            for m in self._read_msgs(0.5):
                if m.get('id') == mid:
                    if 'error' in m:
                        raise RuntimeError(f'{method}: {m["error"]}')
                    return m.get('result', {})
                if 'method' in m:
                    self.events.append(m)
        raise TimeoutError(method)

    def wait_event(self, name, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            for i, e in enumerate(self.events):
                if e['method'] == name:
                    return self.events.pop(i)
            for m in self._read_msgs(0.5):
                if 'method' in m:
                    self.events.append(m)
        raise TimeoutError(name)

    def drain(self, t=0.3):
        t0 = time.time()
        while time.time() - t0 < t:
            for m in self._read_msgs(0.1):
                if 'method' in m:
                    self.events.append(m)

    # -------------------------------------------------- 고수준
    def open_page(self, width, height, offline=False):
        tid = self.call('Target.createTarget', {'url': 'about:blank'}, session=False)['targetId']
        self.session = self.call('Target.attachToTarget', {'targetId': tid, 'flatten': True}, session=False)['sessionId']
        self.target = tid
        for d in ('Page.enable', 'Runtime.enable', 'Network.enable', 'Log.enable'):
            self.call(d)
        self.set_viewport(width, height)
        if offline:
            self.call('Network.emulateNetworkConditions', {'offline': True, 'latency': 0, 'downloadThroughput': -1, 'uploadThroughput': -1})
        return tid

    def set_viewport(self, width, height):
        self.call('Emulation.setDeviceMetricsOverride', {'width': width, 'height': height, 'deviceScaleFactor': 1, 'mobile': False,
                                                         'screenWidth': width, 'screenHeight': height})

    def navigate(self, url, wait=True):
        self.events = [e for e in self.events if e['method'] != 'Page.loadEventFired']
        self.call('Page.navigate', {'url': url})
        if wait:
            self.wait_event('Page.loadEventFired')
            self.drain(0.3)

    def eval(self, expr, timeout=120):
        r = self.call('Runtime.evaluate', {'expression': expr, 'returnByValue': True, 'awaitPromise': True}, timeout=timeout)
        if 'exceptionDetails' in r:
            raise RuntimeError('JS 예외: ' + json.dumps(r['exceptionDetails'], ensure_ascii=False)[:2000])
        return r['result'].get('value')

    def screenshot(self, path):
        d = self.call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': False})
        Path(path).write_bytes(base64.b64decode(d['data']))

    def click_at(self, x, y):
        for t in ('mouseMoved', 'mousePressed', 'mouseReleased'):
            p = {'type': t, 'x': x, 'y': y, 'button': 'left' if t != 'mouseMoved' else 'none', 'clickCount': 1 if t != 'mouseMoved' else 0}
            self.call('Input.dispatchMouseEvent', p)

    def problems(self):
        """콘솔 오류·경고, JS 예외, 로그 오류"""
        out = []
        for e in self.events:
            m, p = e['method'], e.get('params', {})
            if m == 'Runtime.exceptionThrown':
                out.append(('exception', json.dumps(p.get('exceptionDetails', {}), ensure_ascii=False)[:500]))
            elif m == 'Runtime.consoleAPICalled' and p.get('type') in ('error', 'warning', 'assert'):
                out.append(('console.' + p['type'], json.dumps(p.get('args', []), ensure_ascii=False)[:500]))
            elif m == 'Log.entryAdded' and p.get('entry', {}).get('level') in ('error', 'warning'):
                out.append(('log.' + p['entry']['level'], p['entry'].get('text', '')[:500] + ' ' + p['entry'].get('url', '')))
        return out

    def requests(self):
        return [e['params']['request']['url'] for e in self.events if e['method'] == 'Network.requestWillBeSent']

    def close(self):
        try:
            self.call('Browser.close', session=False, timeout=5)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            pass
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            pass
        for fd in (self.w, self.r):
            try:
                os.close(fd)
            except OSError:
                pass
        self.log.close()
        shutil.rmtree(self.profile, ignore_errors=True)
