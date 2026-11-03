"""4단계 노트북 생성·실행 도우미 (빌드용, 결과물에는 포함되지 않음)."""
import os
import sys
import time
from pathlib import Path

for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "8"                      # 공용 서버: 커널의 행렬 계산 스레드 제한
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import nbformat
from nbclient import NotebookClient

OUT_DIR = Path("/home/junseong/work/빅데이터_경진대회/경진대회_메인/4_머신러닝")
BUILD = OUT_DIR / "_build"
sys.path.insert(0, str(BUILD))
from common4 import SETUP  # noqa: E402


def build(cells, filename, setup=True):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "fire-eda", "display_name": "Python (fire-eda)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    if setup:
        cells = [("md", "### 0. 공통 설정\n경로·스레드 제한(8개)·그림 설정·자료 읽기·표본(D, D1, D_main, C1, C_main) 정의. 모든 노트북의 첫 코드 셀이 같다."),
                 ("code", SETUP)] + list(cells)
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src))
    path = OUT_DIR / filename
    nbformat.write(nb, path)
    return path


def execute(path, timeout=14400):
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, kernel_name="fire-eda", timeout=timeout, resources={"metadata": {"path": str(OUT_DIR)}})
    t0 = time.time()
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
    errors = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                errors.append(o)
                print("ERROR:", o.get("ename"), o.get("evalue"))
                print("\n".join(o.get("traceback", []))[-4000:])
    print(f"{Path(path).name}: 실행 완료 {time.time() - t0:.0f}s, 오류 {len(errors)}개", flush=True)
    return nb, errors


def dump(path, maxlen=6000):
    import re
    skip = re.compile(r"findfont|Glyph \d+|fig\.savefig|print_figure|UserWarning|FutureWarning|warnings\.warn")
    nb = nbformat.read(path, as_version=4)
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        for o in c.get("outputs", []):
            txt = o.get("text") or o.get("data", {}).get("text/plain", "")
            if isinstance(txt, list):
                txt = "".join(txt)
            txt = "\n".join(l for l in txt.splitlines() if not skip.search(l))
            if txt.strip() and "Figure size" not in txt:
                print(f"--- [셀 {i}]")
                print(txt[:maxlen])


if __name__ == "__main__":
    mode = sys.argv[1]
    for name in sys.argv[2:]:
        if mode == "run":
            execute(OUT_DIR / name)
        elif mode == "dump":
            dump(OUT_DIR / name)
