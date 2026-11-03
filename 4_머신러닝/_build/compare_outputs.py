"""재현성 확인: 두 결과_표 폴더의 CSV를 같은 이름의 열끼리 비교한다(실행 시간 열 '초'는 뺀다). 새로 생기거나 빠진 열은 따로 적는다.
사용: python compare_outputs.py <이전 폴더> <새 폴더>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A, B = Path(sys.argv[1]), Path(sys.argv[2])
SKIP = {"초"}
bad, n, col_changes = [], 0, []
for f in sorted(A.glob("*.csv")):
    n += 1
    g = B / f.name
    if not g.exists():
        bad.append((f.name, "새 폴더에 없음"))
        continue
    a = pd.read_csv(f, encoding="utf-8-sig")
    b = pd.read_csv(g, encoding="utf-8-sig")
    if len(a) != len(b):
        bad.append((f.name, "행 수 다름", a.shape, b.shape))
        continue
    added, removed = [c for c in b.columns if c not in a.columns], [c for c in a.columns if c not in b.columns]
    if added or removed:
        col_changes.append((f.name, "새 열", added, "빠진 열", removed))
    for c in [c for c in a.columns if c in b.columns]:              # 같은 이름의 열끼리 비교(열 순서는 무시)
        if c in SKIP:
            continue
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                bad.append((f.name, c, f"최대 차이 {np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float))):.3g}"))
        elif not ((x.astype(object) == y.astype(object)) | (x.isna() & y.isna())).all():   # 빈칸(NaN)끼리는 같은 값으로 본다
            bad.append((f.name, c, "문자 값 다름"))
new_only = sorted({p.name for p in B.glob("*.csv")} - {p.name for p in A.glob("*.csv")})
print(f"CSV {n}개 비교, 값 차이 {len(bad)}건, 열이 바뀐 파일 {len(col_changes)}개, 새 폴더에만 있는 파일 {len(new_only)}개 {new_only}")
for x in bad:
    print("값 차이:", x)
for x in col_changes:
    print("열 변경:", x)
