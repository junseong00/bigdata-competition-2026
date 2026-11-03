# -*- coding: utf-8 -*-
"""headless Chrome 도우미(검증·캡처 공용).

- 실행마다 임시 user-data-dir를 만들고 끝나면 지운다(STAGE5_TMP 환경 변수가 있으면 그 아래, 없으면 시스템 임시 폴더).
- 새 프로세스 그룹으로 띄우고, 끝나거나 시간이 넘으면 그룹 전체를 정리해 Chrome 프로세스를 남기지 않는다.
- sandbox 오류가 날 때만 --no-sandbox로 한 번 더 시도한다(이 로컬 파일을 열 때만 쓴다).
- 새 headless 모드는 창 높이에서 브라우저 틀 높이만큼 뺀 크기를 뷰포트로 쓴다. viewport_offset()으로 그 차이를 재서
  원하는 뷰포트(예: 1920×1080)를 정확히 맞추고, 캡처는 뷰포트 크기로 잘라 저장한다.
"""
import html as _html
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

CHROME = "/usr/bin/google-chrome"
BASE_FLAGS = ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
              "--disable-background-networking", "--disable-component-update", "--disable-sync", "--disable-default-apps",
              "--mute-audio", "--hide-scrollbars"]
_LOG = []          # (명령 요약, 반환 코드, no-sandbox 여부)
_OFFSET = None


def _kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run(args, timeout=120):
    tmp_base = os.environ.get("STAGE5_TMP") or None
    ud = tempfile.mkdtemp(prefix="chrome_ud_", dir=tmp_base)
    try:
        for no_sandbox in (False, True):
            cmd = [CHROME] + BASE_FLAGS + [f"--user-data-dir={ud}"] + (["--no-sandbox"] if no_sandbox else []) + list(args)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                out, err = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_group(p.pid)
                p.communicate()
                raise RuntimeError("Chrome 시간 초과: " + " ".join(args)[:200])
            finally:
                _kill_group(p.pid)
            _LOG.append((" ".join(a for a in args if not a.startswith("file:"))[:160], p.returncode, no_sandbox))
            if p.returncode == 0 or no_sandbox or b"sandbox" not in err.lower():
                if p.returncode != 0:
                    raise RuntimeError(f"Chrome 실패({p.returncode}): {err.decode('utf-8', 'replace')[-800:]}")
                return out, err
    finally:
        shutil.rmtree(ud, ignore_errors=True)


def selftest(url_base, width, height, spec=None, offset=None):
    """#selftest 모드로 열어 DOM을 덤프하고 자체 시험 결과(JSON)를 돌려준다. height는 원하는 뷰포트 높이."""
    off = viewport_offset(url_base) if offset is None else offset
    frag = "#selftest=" + (json.dumps(spec or {}, ensure_ascii=False, separators=(",", ":")) if spec else "{}")
    from urllib.parse import quote
    url = url_base + quote(frag, safe="#=")
    out, _ = run([f"--window-size={width},{height + off}", "--virtual-time-budget=10000", "--dump-dom", url])
    t = out.decode("utf-8")
    m = re.search(r'<pre id="selftest-out">(.*?)</pre>', t, re.S)
    if not m or not m.group(1).strip():
        raise RuntimeError("자체 시험 결과가 DOM에 없다")
    res = json.loads(_html.unescape(m.group(1)))
    res["_dom_text_len"] = len(t)
    res["_dom"] = t
    return res


def viewport_offset(url_base):
    """창 높이 − 뷰포트 높이(새 headless 모드의 틀 높이)를 한 번 재서 기억한다."""
    global _OFFSET
    if _OFFSET is None:
        r = selftest(url_base, 1000, 900, offset=0)
        _OFFSET = 900 - r["viewport"][1]
    return _OFFSET


def page_json(url, width, height, url_base=None):
    """주소(조각 포함)를 뷰포트 width×height로 열고, 페이지가 #selftest-out에 적은 JSON을 읽는다(그림 모드 측정용)."""
    from urllib.parse import quote
    base, _, frag = url.partition("#")
    off = viewport_offset(url_base or base)
    out, _ = run([f"--window-size={width},{height + off}", "--virtual-time-budget=5000", "--dump-dom",
                  base + ("#" + quote(frag, safe="=&,") if frag else "")])
    m = re.search(r'<pre id="selftest-out">(.*?)</pre>', out.decode("utf-8"), re.S)
    if not m or not m.group(1).strip():
        raise RuntimeError("페이지가 측정 결과를 적지 않았다: " + url[-60:])
    return json.loads(_html.unescape(m.group(1)))


def screenshot(url, width, height, out_png, url_base=None, dsf=1):
    """뷰포트 width×height(CSS px)로 연 화면을 PNG로 저장한다. 창 틀 차이만큼 키워 찍고 뷰포트 크기로 자른다.
    dsf(deviceScaleFactor)가 2면 픽셀 수가 가로·세로 2배인 선명한 그림이 된다."""
    from PIL import Image
    from urllib.parse import quote
    base, _, frag = url.partition("#")
    off = viewport_offset(url_base or base)
    tmp_base = os.environ.get("STAGE5_TMP") or None
    fd, tmp_png = tempfile.mkstemp(suffix=".png", dir=tmp_base)
    os.close(fd)
    try:
        args = [f"--window-size={width},{height + off}", "--virtual-time-budget=5000", f"--screenshot={tmp_png}"]
        if dsf != 1:
            args.insert(0, f"--force-device-scale-factor={dsf}")
        run(args + [base + ("#" + quote(frag, safe="=&,") if frag else "")])
        im = Image.open(tmp_png)
        im.load()
        if im.size[0] != width * dsf or im.size[1] < height * dsf:
            raise RuntimeError(f"캡처 크기가 예상과 다르다: {im.size}")
        im.crop((0, 0, width * dsf, height * dsf)).save(out_png, optimize=True)
    finally:
        os.remove(tmp_png)
    return Path(out_png)


def leftover_chrome(wait_s=5.0):
    """이 사용자 소유로 남은 Chrome 프로세스(이 도우미가 쓴 임시 프로필)를 찾는다.
    방금 끝낸 Chrome의 하위 프로세스가 정리되는 데 잠깐 걸릴 수 있어, wait_s초 동안 다시 확인한 뒤 남은 것을 돌려준다."""
    import time
    deadline = time.time() + wait_s
    while True:
        r = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,stat=,args="], capture_output=True, text=True)
        left = []
        for ln in r.stdout.splitlines():
            parts = ln.split(None, 2)
            args = parts[2] if len(parts) > 2 else ""
            exe = args.split(" ", 1)[0]
            # 실행 파일이 Chrome인 것만 센다(명령줄에 같은 글자가 들어 있는 셸 등은 빼기 위해)
            is_chrome = "/opt/google/chrome/" in exe or exe.endswith("google-chrome") or exe.endswith("/chrome")
            if is_chrome and ("chrome_ud_" in args or "--headless" in args):
                left.append(ln)
        if not left or time.time() > deadline:
            return left
        time.sleep(0.2)


def log():
    return list(_LOG)
