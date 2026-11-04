# -*- coding: utf-8 -*-
"""그림 HTML → PNG (headless Chrome, 배율 2). _build/도식/capture.py와 같은 방식에
React 렌더 시간을 주는 --virtual-time-budget만 더했다. 아래쪽 흰 여백은 잘라 낸다.

사용: python -I capture_fig2.py <html> <png> [css폭=820]
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SCRATCH = "/tmp/claude-1004/-home-junseong-work----------/590107dd-d260-4a96-b0dd-6be94f756332/scratchpad"
html, png = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
width = int(sys.argv[3]) if len(sys.argv) > 3 else 820
Path(SCRATCH).mkdir(parents=True, exist_ok=True)
tmp = Path(tempfile.mkdtemp(prefix="cap_", dir=SCRATCH))
raw = tmp / "raw.png"
try:
    cmd = ["/usr/bin/google-chrome", "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={width},1600",
           "--virtual-time-budget=4000", f"--user-data-dir={tmp / 'prof'}", f"--screenshot={raw}", html.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    im = Image.open(raw).convert("RGB")
    a = np.asarray(im).astype(int)
    rows = np.where((a.sum(axis=2) < 750).any(axis=1))[0]
    bottom = min(im.height, int(rows.max()) + 24) if len(rows) else im.height
    im.crop((0, 0, im.width, bottom)).save(png)
    print("saved:", png, im.width, bottom)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
