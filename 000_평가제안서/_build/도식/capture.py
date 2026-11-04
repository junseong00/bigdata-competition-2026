# -*- coding: utf-8 -*-
"""도식 HTML → PNG (headless Chrome, 배율 2). 아래쪽 흰 여백은 잘라 낸다.

사용: PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python -B capture.py <html> <png> [css폭=940]
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

html, png = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
width = int(sys.argv[3]) if len(sys.argv) > 3 else 940
tmp = Path(tempfile.mkdtemp(prefix="cap_", dir="/tmp/claude-1004/-home-junseong-work----------/ed58cdea-7de7-4e74-93e7-87e98ffe42bd/scratchpad"))
raw = tmp / "raw.png"
try:
    cmd = ["/usr/bin/google-chrome", "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={width},1800",
           f"--user-data-dir={tmp / 'prof'}", f"--screenshot={raw}", html.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    im = Image.open(raw).convert("RGB")
    a = np.asarray(im).astype(int)
    rows = np.where((a.sum(axis=2) < 750).any(axis=1))[0]
    bottom = min(im.height, int(rows.max()) + 24) if len(rows) else im.height
    im.crop((0, 0, im.width, bottom)).save(png)
    print("saved:", png, im.width, bottom)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
