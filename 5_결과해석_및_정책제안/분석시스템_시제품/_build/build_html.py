#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5단계 분석 시스템 시제품(조회 화면) 빌드 스크립트.

1. V0 목록 파일 자체의 SHA-256을 이 스크립트에 고정한 값과 대조한다(검증 ① 지적 15). 틀리면 멈춘다.
2. V0 목록에 적힌 입력 파일의 SHA-256과 행 수를 대조한다. 틀리면 멈춘다.
3. V0에 없는 보조 입력(3단계 T33·T33c, 4단계 T04a·T01a)은 이 스크립트에 고정한 SHA-256과 대조한다. 틀리면 멈춘다.
4. 화면에 쓰는 수치의 일관성을 점검한다(기준선, 유성구 합계, 점수표, 성능 문구 수치, T33 등급 매핑). 틀리면 멈춘다.
5. 자료를 JSON으로 템플릿(template.html)에 넣어 단일 HTML을 만든다. 외부 요청·금지 문장이 없는지 확인한다.

원본 폴더는 읽기만 한다. 실행:
  PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python _build/build_html.py
"""
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import NormalDist

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent            # .../분석시스템_시제품/_build
OUT_DIR = HERE.parent                              # .../분석시스템_시제품
BASE = HERE.parents[2]                             # .../경진대회_메인
V0_REL = "4_머신러닝/설정/V0_화면용_자료_목록.json"
# V0 목록 파일 자체의 SHA-256(2026-11-04 01:57:05 작성본). V0와 자료를 함께 바꾸면 통과하던 빈틈을 막는다.
V0_SHA_PIN = "db48932cdcbde46399df33ac08c180f39afb670e0a1835f7998bd5e1855abb62"
TEMPLATE = HERE / "template.html"
OUT_HTML = OUT_DIR / "화재확대위험_조회_시제품.html"
HASH_OUT = HERE / "입력_해시.json"

# V0 목록에 없는 보조 입력. 2026-11-04 빌드 때 확인한 SHA-256을 고정한다(파일이 바뀌면 멈춘다).
EXTRA = {
    "T33_최종요인목록": ("3_상관관계_및_통계_분석/결과_표/T33_최종요인목록.csv",
                      "852178fd96433f9a263aed2cfd5a5c93ca66c74090ecfd07537c8774200944c0",
                      "3단계 최종 요인 목록과 판정 등급(근거 화면)"),
    "T33c_A보충요인": ("3_상관관계_및_통계_분석/결과_표/T33c_A보충요인.csv",
                    "25a1c64cb5ef3aefed44b4b2eef726d251d0c8dd77562dd404e74e40da5e57c5",
                    "3단계 A 자료 보충 요인(근거 화면)"),
    "T04a_시험지표_2024": ("4_머신러닝/결과_표/T04a_시험지표_2024.csv",
                       "9303af08dab134cdd17b54d2c2bf2e98b75de842e087d296b4de99665fb326d9",
                       "2024 시험 상위 20% 포착(성능 문구)"),
    "T01a_분할_표본": ("4_머신러닝/결과_표/T01a_분할_표본.csv",
                   "78ac066bedee1fb4b99f0d88fa14896c6c42d6920a0e42af9b6a10a408bd9c7b",
                   "분할별 화재·번진 건수(기준선·시험 표본 대조)"),
}

# 허용된 성능 문구(사용자 지시). 수치는 T04a에서 채우고, 지시 문구의 수치와 같은지 확인한다.
PERF_EXPECT = {"m1": "47.7", "m0": "39.3"}

# 기준선(메인 결정, 검증 ① 반영): 같은 40,271건(전국(대전 제외) 2021–24 D1)에 대한 최종 M1(2023 보정) 예측 확률의 평균.
# V2의 '전국 2021–24(대전 제외) 건수' × '예측확률_최종M1(2023 보정)'의 합 ÷ 건수 합. 아래 두 조건이 맞아야 빌드한다.
BASELINE_EXPECT = {"화재": 40271, "비율_소수넷째": 0.2478}

# 모형–관측 차이 표시 규칙(검증 ① 지적 3). 검정이 아니라 표시 규칙이다. 네 조건을 모두 만족할 때만 표시한다.
#   1. 전국 2021–24(대전 제외) 관측 건수 ≥ 30
#   2. 관측 확대율의 Wilson 95% 구간이 모형 확률(최종 M1, 2023 보정)을 벗어남
#   3. 관측 오즈 ÷ 모형 오즈 ≥ 1.25 또는 ≤ 0.80
#   4. |관측 확대율 − 모형 확률| ≥ 2%p
# 조건 1·2는 메인이 처음 정한 규칙(18조합)이다. 큰 칸에서 1~1.5%p 차이에도 붙어, 결과를 본 뒤 메인 결정으로
# 3단계 보고서가 미리 정한 실질 크기 기준("OR ≥ 1.25 또는 ≤ 0.80, 그리고 |위험차| ≥ 2%p")을 조건 3·4로 더했다(새 기준값 아님).
MISFIT_RULE = {"최소건수": 30, "신뢰수준": 0.95, "z": NormalDist().inv_cdf(0.975),
               "오즈비_상한": 1.25, "오즈비_하한": 0.80, "최소차이": 0.02}
MISFIT_EXPECT = {"처음 규칙(조건 1·2)": 18, "새 규칙(조건 1~4)": 13}   # 빌드 확인: 조합 수가 다르면 멈춘다

# 화면 문구 전체에서 쓰지 않는 문장(인용 예시로도 넣지 않는다). 글자 그대로 비교하므로 바꿔 쓴 문장은 사람 검토로 본다.
FORBIDDEN = [
    "상위 20%를 점검하면", "번진 화재의 절반을 막", "절반을 막는다", "개별 건물 위험 예측", "아파트가 다가구보다 위험",
    "15층이 8층보다 위험", "번째로 안전", "단독주택 거주자가 가장 위험", "설비가 있는 건물은 번지지 않는다",
    "설비 기록이 있으면 더 번진다", "야간 발견 지연이 확대의 원인", "확대를 막으면 사망이 준다", "덜 번진",
]
T33_GRADES = ("강건", "대체로 유지", "작음", "불분명")   # 화면 행렬의 네 열. 주거유형은 '층수와 분리 불가'로 따로 보인다.


def die(msg):
    print("[멈춤] " + msg, file=sys.stderr)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    """utf-8-sig CSV를 문자열 그대로 읽는다(수치 변환은 따로: 원 문자열의 float()는 정확히 반올림된다)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r]
    for row in rows:
        if len(row) != len(header):
            die(f"{path.name}: 열 수가 다른 행이 있다")
    return header, rows


def conv(s, kind):
    if kind == "str":
        return s
    if kind == "str_or_none":
        return s if s != "" else None
    if kind == "int":
        return int(s)
    if kind == "float":
        v = float(s)
        if not math.isfinite(v):
            die(f"유한하지 않은 수: {s}")
        return v
    if kind == "bool":
        if s not in ("True", "False"):
            die(f"참/거짓이 아닌 값: {s}")
        return s == "True"
    raise ValueError(kind)


def table(path, kinds, drop=()):
    """kinds: 열 이름 → 'str'|'int'|'float'|'str_or_none'|'bool'. 모든 열의 종류를 지정해야 한다."""
    header, rows = read_csv(path)
    missing = [c for c in header if c not in kinds and c not in drop]
    if missing:
        die(f"{path.name}: 종류를 지정하지 않은 열 {missing}")
    cols = [c for c in header if c not in drop]
    idx = [header.index(c) for c in cols]
    out = [[conv(row[i], kinds[c]) for i, c in zip(idx, cols)] for row in rows]
    return cols, out, header, rows


def fmt_pct1(x):
    """화면(JS)의 (x*100).toFixed(1)과 같은 반올림(정확한 이진값 기준, 동점이면 올림)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(x * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def main():
    build_time = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ---------------------------------------------------------------- 1. V0 대조
    v0_path = BASE / V0_REL
    if not v0_path.exists():
        die(f"V0 목록이 없다: {v0_path}")
    if sha256(v0_path) != V0_SHA_PIN:
        die(f"V0 목록 파일의 SHA-256이 빌드 스크립트에 고정한 값과 다르다\n  고정 {V0_SHA_PIN}\n  파일 {sha256(v0_path)}")
    print(f"  고정 일치 V0 목록 자체             {V0_SHA_PIN[:12]}  {V0_REL}")
    V0 = json.loads(v0_path.read_text(encoding="utf-8"))
    sources = []
    for key, ent in V0["파일"].items():
        p = BASE / ent["경로"]
        if not p.exists():
            die(f"V0 항목 {key}: 파일이 없다 {p}")
        got = sha256(p)
        if got != ent["SHA256"]:
            die(f"V0 항목 {key}: SHA-256 불일치\n  V0  {ent['SHA256']}\n  파일 {got}\n  ({p})")
        nrows = None
        if p.suffix == ".csv":
            _, rows = read_csv(p)
            nrows = len(rows)
            if ent.get("행수") is not None and nrows != ent["행수"]:
                die(f"V0 항목 {key}: 행 수 불일치 V0 {ent['행수']} / 파일 {nrows}")
        sources.append({"이름": key, "경로": ent["경로"], "SHA256": got, "대조": "V0 목록과 일치",
                        "행수": nrows, "내용": ent["내용"], "출처": "4_머신러닝/" + ent["출처 노트북"]})
        print(f"  V0 일치  {key:22s} {got[:12]}  {ent['경로']}")
    for key, (rel, want, use) in EXTRA.items():
        p = BASE / rel
        if not p.exists():
            die(f"보조 입력 {key}: 파일이 없다 {p}")
        got = sha256(p)
        if got != want:
            die(f"보조 입력 {key}: SHA-256이 빌드 스크립트에 고정한 값과 다르다\n  고정 {want}\n  파일 {got}")
        _, rows = read_csv(p)
        sources.append({"이름": key, "경로": rel, "SHA256": got, "대조": "빌드 스크립트 고정값과 일치(V0 목록 밖)",
                        "행수": len(rows), "내용": use, "출처": "결과 표"})
        print(f"  고정 일치 {key:22s} {got[:12]}  {rel}")
    v0_sha = sha256(v0_path)

    ML = BASE / "4_머신러닝"
    ST3 = BASE / "3_상관관계_및_통계_분석"

    # ---------------------------------------------------------------- 2. 읽기
    V1 = json.loads((ML / "설정/V1_M1점수표.json").read_text(encoding="utf-8"))
    V3M1 = json.loads((ML / "설정/V3_M1_로지스틱계수.json").read_text(encoding="utf-8"))
    V3M2 = json.loads((ML / "설정/V3_M2_로지스틱계수.json").read_text(encoding="utf-8"))

    v2b_kinds = {
        "주의": "str", "주거유형": "str", "층수3": "str", "구조군": "str", "지하층": "str",
        "예측확률_최종M1(2023 보정)": "float", "예측확률_최종M1(원)": "float", "가중 기준": "str",
        "학습(2021–22 전국, 대전 제외) 건수": "int", "학습(2021–22 전국, 대전 제외) 번진 건수": "int",
        "전국 2021–24(대전 제외) 건수": "int", "전국 2021–24(대전 제외) 번진 건수": "int",
        "대전 2021–24 건수": "int", "대전 2021–24 번진 건수": "int",
        "유성구 2021–24 건수": "int", "유성구 2021–24 번진 건수": "int",
        "외삽 표시": "str_or_none", "점수표 총점": "int", "점수표 예측확률(2023 보정)": "float", "점수표 등급": "str",
    }
    # '주의'(모든 행 같은 긴 문구, 쓰지 않는 문장의 인용 예시 포함)와 '가중 기준'(모든 행 같음)은 행마다 넣지 않는다.
    v2b_cols, v2b_rows, v2b_header, v2b_raw = table(ML / "결과_표/V2b_M1_층수3구간_예측확률.csv", v2b_kinds,
                                                    drop=("주의", "가중 기준"))
    hi = {c: i for i, c in enumerate(v2b_header)}
    weight_basis = sorted({r[hi["가중 기준"]] for r in v2b_raw})
    if len(weight_basis) != 1:
        die("V2b '가중 기준'이 행마다 다르다")
    if len({r[hi["주의"]] for r in v2b_raw}) != 1:
        die("V2b '주의'가 행마다 다르다")

    s1_kinds = {"변수": "str", "범주": "str", "계수(기준 대비 로그 오즈)": "float", "오즈비(기준 대비)": "float",
                "기준 범주": "str", "점수": "int", "학습 건수": "int", "학습 확대율": "float"}
    s1_cols, s1_rows, _, _ = table(ML / "결과_표/V1_M1점수표_범주별점수.csv", s1_kinds)
    s2_kinds = {"총점": "int", "예측 확대 확률(2023 보정, 주)": "float", "예측 확대 확률(학습 적합)": "float",
                "위험 등급": "str", "학습 건수": "int", "학습 관측 확대율": "float", "2023 건수": "int",
                "2023 관측 확대율": "float"}
    s2_cols, s2_rows, _, _ = table(ML / "결과_표/V1_M1점수표_점수별확률.csv", s2_kinds)

    v4_kinds = {
        "주의": "str", "구조군": "str", "층수3": "str", "주거유형": "str", "유성구 화재(2021–2024)": "int",
        "관측 번진 화재": "int", "유성구 관측 확대율(참고, 건수 작음)": "float",
        "평균 예측 확대 확률(전국 M1, 2023 보정)": "float", "건당 위험 순위(평균 예측 확률)": "int",
        "기대 확대 건수(전국 기준)": "float", "부담 순위(기대 확대 건수)": "int", "E 비중(%)": "float",
        "E 누적(%)": "float", "순위 5%": "int", "순위 95%": "int", "작은 반복 화재 행(순서보정·동일내용)": "int",
        "기대 확대 건수(작은 반복 제외, 참고)": "float", "기대 확대 건수(대전 보정, 참고·표본 안 값)": "float",
        "기대 확대 건수(최종 부스팅, 참고)": "float", "점수표 총점": "int", "점수표 예측(2023 보정)": "float",
        "점수표 등급": "str", "비고": "str",
    }
    v4_cols, v4_rows, v4_header, v4_raw = table(ML / "결과_표/V4_유성구_유형별_우선순위.csv", v4_kinds, drop=("주의",))
    v4_notes = sorted({r[v4_header.index("주의")] for r in v4_raw})
    if len(v4_notes) != 1:
        die("V4 '주의'가 행마다 다르다")

    t33_kinds_keep = {"정보시점": "str", "변수": "str", "범주": "str", "기준": "str", "판정 모형": "str", "OR": "float",
                      "OR_하한": "float", "OR_상한": "float", "표준화 위험차(%p)": "float", "위험차_하한": "float",
                      "위험차_상한": "float", "등급": "str"}
    t33_header, _ = read_csv(ST3 / "결과_표/T33_최종요인목록.csv")
    t33_drop = tuple(c for c in t33_header if c not in t33_kinds_keep)
    t33_cols, t33_rows, _, _ = table(ST3 / "결과_표/T33_최종요인목록.csv", t33_kinds_keep, drop=t33_drop)
    t33c_kinds = {"변수": "str", "범주": "str", "OR": "float", "OR_하한": "float", "OR_상한": "float",
                  "조정 위험차(%p)": "float", "위험차_하한": "float", "위험차_상한": "float", "실질 크기 충족": "bool"}
    t33c_header, _ = read_csv(ST3 / "결과_표/T33c_A보충요인.csv")
    t33c_cols, t33c_rows, _, _ = table(ST3 / "결과_표/T33c_A보충요인.csv", t33c_kinds,
                                       drop=tuple(c for c in t33c_header if c not in t33c_kinds))

    t04_kinds = {"시험자료": "str", "표본": "str", "확률": "str", "모형": "str", "이름": "str", "지표": "str",
                 "값": "float", "하한": "float", "상한": "float"}
    _, t04_rows, t04_header, _ = table(ML / "결과_표/T04a_시험지표_2024.csv", t04_kinds)
    t01_kinds = {"분할": "str", "부분": "str", "기간": "str", "화재": "int", "번진 화재": "int", "확대율(%)": "float",
                 "대전 행": "int", "작은반복 행": "int", "시군구 수": "int"}
    t01_cols, t01_rows, _, _ = table(ML / "결과_표/T01a_분할_표본.csv", t01_kinds)

    # ---------------------------------------------------------------- 3. 일관성 점검
    c = {k: i for i, k in enumerate(v2b_cols)}
    if len(v2b_rows) != 378:
        die("V2b 행 수가 378이 아니다")
    cats = {
        "주거유형": V3M1["범주"]["주거유형"],
        "층수3": list(V1["점수"]["층수3"].keys()),
        "구조군": V3M1["범주"]["구조군"],
        "지하층": ["없음", "있음", "모름"],
    }
    for k, lst in cats.items():
        got = sorted({r[c[k]] for r in v2b_rows})
        if got != sorted(lst):
            die(f"V2b '{k}' 범주가 기대와 다르다: {got} / {lst}")
    keys = {(r[c["주거유형"]], r[c["층수3"]], r[c["구조군"]], r[c["지하층"]]) for r in v2b_rows}
    if len(keys) != 6 * 3 * 7 * 3:
        die("V2b 조합이 6×3×7×3 = 378개로 겹치지 않게 있지 않다")
    if set(V1["점수"]["구조군"]) != set(cats["구조군"]) or set(V1["점수"]["주거유형"]) != set(cats["주거유형"]):
        die("V1 점수표 범주가 V2b와 다르다")

    # 위험 등급 기준(V1 문자열에서 수치를 읽고 형식을 확인)
    g = V1["위험등급"]
    nums = {k: [float(x) for x in re.findall(r"\d+\.\d+", v)] for k, v in g.items()}
    if not (nums["낮음"] == nums["보통"][:1] and nums["보통"][1:] == nums["높음"][:1] and nums["높음"][1:] == nums["매우 높음"]):
        die(f"V1 위험 등급 기준을 해석할 수 없다: {g}")
    grades = [{"등급": "낮음", "하한": 0.0, "상한": nums["낮음"][0]},
              {"등급": "보통", "하한": nums["보통"][0], "상한": nums["보통"][1]},
              {"등급": "높음", "하한": nums["높음"][0], "상한": nums["높음"][1]},
              {"등급": "매우 높음", "하한": nums["매우 높음"][0], "상한": None}]

    def grade_of(p):
        for gg in grades:
            if gg["상한"] is None or p < gg["상한"]:
                return gg["등급"]

    ab = V1["총점→확률"]["주(2023 검증 연도 보정)"]
    pts = V1["점수"]
    n_train = c["학습(2021–22 전국, 대전 제외) 건수"]
    for r in v2b_rows:
        tot = pts["구조군"][r[c["구조군"]]] + pts["층수3"][r[c["층수3"]]] + pts["주거유형"][r[c["주거유형"]]]
        if tot != r[c["점수표 총점"]]:
            die(f"V2b 점수표 총점이 V1 점수와 다르다: {r[:4]}")
        pz = 1 / (1 + math.exp(-(ab["a"] + ab["b"] * tot)))
        if abs(pz - r[c["점수표 예측확률(2023 보정)"]]) > 1e-12:
            die(f"V2b 점수표 확률이 V1 식과 다르다: {r[:4]}")
        if grade_of(pz) != r[c["점수표 등급"]]:
            die(f"V2b 점수표 등급이 V1 기준과 다르다: {r[:4]}")
        n = r[n_train]
        flag = "학습 자료 없음(외삽)" if n == 0 else ("드묾(학습 10건 미만)" if n < 10 else None)
        if flag != r[c["외삽 표시"]]:
            die(f"V2b 외삽 표시가 학습 건수 규칙과 다르다: {r[:4]}")
    for row in s2_rows:   # 점수별확률 표 = V1 식
        tot, p = row[0], row[1]
        if abs(1 / (1 + math.exp(-(ab["a"] + ab["b"] * tot))) - p) > 1e-12 or grade_of(p) != row[3]:
            die(f"V1 점수별확률 표가 V1 식·등급과 다르다: 총점 {tot}")

    # 기준선: '모름' 행(지하층 기록과 관계없이 그 유형 전체)의 전국 2021–24(대전 제외) 건수 합
    mo = [r for r in v2b_rows if r[c["지하층"]] == "모름"]
    nat_n = sum(r[c["전국 2021–24(대전 제외) 건수"]] for r in mo)
    nat_k = sum(r[c["전국 2021–24(대전 제외) 번진 건수"]] for r in mo)
    tr_n = sum(r[n_train] for r in mo)
    tr_k = sum(r[c["학습(2021–22 전국, 대전 제외) 번진 건수"]] for r in mo)
    dj_n = sum(r[c["대전 2021–24 건수"]] for r in mo)
    dj_k = sum(r[c["대전 2021–24 번진 건수"]] for r in mo)
    ys_n = sum(r[c["유성구 2021–24 건수"]] for r in mo)
    ys_k = sum(r[c["유성구 2021–24 번진 건수"]] for r in mo)
    # '없음'+'있음' ≤ '모름' (모름 = 없음 + 있음 + 미상)
    for r in mo:
        k3 = (r[c["주거유형"]], r[c["층수3"]], r[c["구조군"]])
        sub = [x for x in v2b_rows if (x[c["주거유형"]], x[c["층수3"]], x[c["구조군"]]) == k3 and x[c["지하층"]] != "모름"]
        for col in ("학습(2021–22 전국, 대전 제외) 건수", "전국 2021–24(대전 제외) 건수", "유성구 2021–24 건수"):
            if sum(x[c[col]] for x in sub) > r[c[col]]:
                die(f"V2b '모름' 건수가 없음+있음보다 작다: {k3} {col}")
    t01 = {(r[0], r[1]): r for r in t01_rows}
    a_parts = [t01[("a_D1", p)] for p in ("학습", "검증", "시험")]
    if (sum(r[3] for r in a_parts), sum(r[4] for r in a_parts)) != (nat_n, nat_k):
        die(f"기준선 건수(V2b 합 {nat_n}/{nat_k})가 T01a a_D1 학습+검증+시험과 다르다")
    if (t01[("a_D1", "학습")][3], t01[("a_D1", "학습")][4]) != (tr_n, tr_k):
        die("V2b 학습 건수 합이 T01a a_D1 학습과 다르다")
    if (t01[("a_D1", "대전")][3], t01[("a_D1", "대전")][4]) != (dj_n, dj_k):
        die("V2b 대전 건수 합이 T01a a_D1 대전과 다르다")
    if not str(tr_n) in V3M1["학습자료"].replace(",", ""):
        die("V3 M1 학습자료 문구의 건수가 V2b 학습 건수 합과 다르다")

    # 기준선(검증 ① 반영, 메인 결정): 같은 40,271건에 대한 최종 M1(2023 보정) 예측 확률의 평균 = Σ(V2 건수 × 확률) / Σ 건수.
    v2_header, v2_raw = read_csv(ML / "결과_표/V2_M1_범주조합별_예측확률.csv")
    i_n, i_p = v2_header.index("전국 2021–24(대전 제외) 건수"), v2_header.index("예측확률_최종M1(2023 보정)")
    v2_n = sum(int(r[i_n]) for r in v2_raw)
    v2_s = math.fsum(int(r[i_n]) * float(r[i_p]) for r in v2_raw)
    if v2_n != BASELINE_EXPECT["화재"] or v2_n != nat_n:
        die(f"기준선 건수 합(V2 {v2_n}, V2b '모름' {nat_n})이 {BASELINE_EXPECT['화재']}와 다르다")
    if round(v2_s / v2_n, 4) != BASELINE_EXPECT["비율_소수넷째"]:
        die(f"기준선 {v2_s / v2_n:.6f}이 확인값 {BASELINE_EXPECT['비율_소수넷째']}(소수 넷째 자리)와 다르다")
    baseline = {"비율": v2_s / v2_n, "예측합": v2_s, "화재": v2_n,
                "정의": "같은 40,271건(전국(대전 제외) 2021–24 주거화재, D1: 지역·층수 기록이 있는 화재, 원인 '미상' 포함)에 대한 "
                        "최종 M1(2023 보정) 예측 확률의 평균",
                "출처": "V2 '전국 2021–24(대전 제외) 건수' × '예측확률_최종M1(2023 보정)'의 합 ÷ 건수 합. 건수 합은 V2b '모름' 행 합·"
                        "4단계 T01a a_D1 학습·검증·시험 합과 같다",
                "관측": {"번진": nat_k, "화재": nat_n, "비율": nat_k / nat_n,
                         "정의": "같은 40,271건의 관측 확대율(참고, 측정값)"}}

    # 모형–관측 차이 표시 규칙 적용 결과(기록·빌드 확인용. 화면은 같은 규칙을 JS로 계산하고 verify.py가 대조한다)
    z = MISFIT_RULE["z"]
    misfit_first, misfit = [], []
    for r in v2b_rows:
        n, k, p = r[c["전국 2021–24(대전 제외) 건수"]], r[c["전국 2021–24(대전 제외) 번진 건수"]], r[c["예측확률_최종M1(2023 보정)"]]
        if n >= MISFIT_RULE["최소건수"]:
            ctr = (k + z * z / 2) / (n + z * z)
            hw = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
            if p < ctr - hw or p > ctr + hw:
                o_obs = k / (n - k) if n > k else math.inf
                orr = o_obs / (p / (1 - p))
                diff = k / n - p
                big = (orr >= MISFIT_RULE["오즈비_상한"] or orr <= MISFIT_RULE["오즈비_하한"]) and abs(diff) >= MISFIT_RULE["최소차이"]
                ent = {"조합": [r[c["주거유형"]], r[c["층수3"]], r[c["구조군"]], r[c["지하층"]]], "화재": n, "번진": k,
                       "관측": k / n, "모형": p, "Wilson_하한": ctr - hw, "Wilson_상한": ctr + hw,
                       "오즈비(관측/모형)": orr if math.isfinite(orr) else "inf", "차이(관측-모형)": diff, "새 규칙 표시": big}
                misfit_first.append(ent)
                if big:
                    misfit.append(ent)
    if len(misfit_first) != MISFIT_EXPECT["처음 규칙(조건 1·2)"] or len(misfit) != MISFIT_EXPECT["새 규칙(조건 1~4)"]:
        die(f"모형–관측 차이 표시 조합 수가 고정값과 다르다: 처음 규칙 {len(misfit_first)}, 새 규칙 {len(misfit)} / 고정 {MISFIT_EXPECT}")

    # T33 등급 매핑: 화면 행렬의 네 열(또는 주거유형의 '층수와 분리 불가')로 모두 들어가야 한다(검증 ① 지적 15)
    t = {k: i for i, k in enumerate(t33_cols)}
    for r in t33_rows:
        gr = r[t["등급"]]
        if r[t["변수"]] == "주거유형":
            if not gr.startswith("층수와 분리 불가"):
                die(f"T33 주거유형 등급이 '층수와 분리 불가'가 아니다: {gr}")
        elif not any(gr == x or gr.startswith(x) for x in T33_GRADES):
            die(f"T33 등급을 화면 열에 넣을 수 없다: {r[t['변수']]} {r[t['범주']]} '{gr}'")

    # 유성구: V4 합계 = V2b 유성구 합계
    v = {k: i for i, k in enumerate(v4_cols)}
    if len(v4_rows) != 17:
        die("V4 행 수가 17이 아니다")
    v4_n = sum(r[v["유성구 화재(2021–2024)"]] for r in v4_rows)
    v4_k = sum(r[v["관측 번진 화재"]] for r in v4_rows)
    if (v4_n, v4_k) != (ys_n, ys_k):
        die(f"V4 유성구 합계 {v4_n}/{v4_k}가 V2b 유성구 합계 {ys_n}/{ys_k}와 다르다")
    m = re.search(r"(\d+)건\(번진 (\d+)건\)", v4_notes[0])
    if not m or (int(m.group(1)), int(m.group(2))) != (v4_n, v4_k):
        die("V4 '주의' 문구의 건수가 V4 합계와 다르다")
    # 순위 일관성
    E = [r[v["기대 확대 건수(전국 기준)"]] for r in v4_rows]
    order = sorted(range(17), key=lambda i: -E[i])
    for rank, i in enumerate(order, 1):
        if v4_rows[i][v["부담 순위(기대 확대 건수)"]] != rank:
            die("V4 부담 순위가 기대 확대 건수 순서와 다르다")
    P = [r[v["평균 예측 확대 확률(전국 M1, 2023 보정)"]] for r in v4_rows]
    for i in range(17):
        if v4_rows[i][v["건당 위험 순위(평균 예측 확률)"]] != 1 + sum(1 for x in P if x > P[i]):
            die("V4 건당 위험 순위가 평균 예측 확률 순서와 다르다")
        n_i = v4_rows[i][v["유성구 화재(2021–2024)"]]
        if abs(P[i] * n_i - E[i]) > 1e-9:
            die("V4 E가 화재 수 × 평균 예측 확률과 다르다")
        if v4_rows[i][v["순위 5%"]] > v4_rows[i][v["부담 순위(기대 확대 건수)"]] or v4_rows[i][v["순위 95%"]] < v4_rows[i][v["부담 순위(기대 확대 건수)"]]:
            print(f"  참고: V4 {i}행 부담 순위가 5~95% 범위 밖")
        # V4 칸의 유성구 건수 = V2b(같은 칸, 지하층 '모름') 유성구 건수
        k3 = (v4_rows[i][v["주거유형"]], v4_rows[i][v["층수3"]], v4_rows[i][v["구조군"]])
        rr = [x for x in mo if (x[c["주거유형"]], x[c["층수3"]], x[c["구조군"]]) == k3]
        if len(rr) != 1 or (rr[0][c["유성구 2021–24 건수"]], rr[0][c["유성구 2021–24 번진 건수"]]) != (n_i, v4_rows[i][v["관측 번진 화재"]]):
            die(f"V4 칸 {k3}의 유성구 건수가 V2b와 다르다")

    # 성능 문구: T04a(2024 시험 전체, D1, 보정 확률)의 상위 20% 포착
    def t04(model):
        rows = [r for r in t04_rows if r[0] == "전체" and r[1] == "D1" and r[2] == "보정" and r[3] == model and r[5] == "포착20"]
        if len(rows) != 1:
            die(f"T04a에서 {model} 포착20을 찾을 수 없다")
        return {"값": rows[0][6], "하한": rows[0][7], "상한": rows[0][8]}
    perf = {"M1": t04("D1/M1/logit"), "M0": t04("D1/M0/m0"),
            "시험": {"화재": t01[("a_D1", "시험")][3], "번진": t01[("a_D1", "시험")][4], "기간": t01[("a_D1", "시험")][2]},
            "출처": "4단계 결과_요약.md 1절 · T04a_시험지표_2024.csv(전체·D1·보정·포착20) · 시험 건수 T01a_분할_표본.csv"}
    if fmt_pct1(perf["M1"]["값"]) != PERF_EXPECT["m1"] or fmt_pct1(perf["M0"]["값"]) != PERF_EXPECT["m0"]:
        die(f"성능 수치가 허용 문구와 다르다: M1 {fmt_pct1(perf['M1']['값'])}, M0 {fmt_pct1(perf['M0']['값'])}")
    if V1["변수"] != ["구조군", "층수3", "주거유형"]:
        die("V1 점수표 변수가 예상과 다르다")
    if V0["최종M1"] != V3M1["모형"]:
        die("V0 최종 M1과 V3 M1 모형 이름이 다르다")

    # 주거유형 '기타'의 정의(V3 M1 범주정의 문구에서 꺼냄)
    m = re.search(r"([^,(]+?)\s*→\s*기타\)", V3M1["범주정의"]["주거유형"])
    if not m:
        die("V3 M1 범주정의에서 주거유형 '기타'의 정의를 찾을 수 없다")
    labels = {"기타": m.group(1).strip()}
    if V3M2["범주"]["주거유형"] != V3M1["범주"]["주거유형"] or V3M2["범주"]["구조군"] != V3M1["범주"]["구조군"]:
        die("M1·M2 건물 범주가 다르다")
    for var in ("발화요인", "착화물", "시간대", "계절"):
        if set(V3M2["범주"][var]) != set(V3M2["계수"][var]) or V3M2["계수"][var][V3M2["기준범주"][var]] != 0.0:
            die(f"V3 M2 '{var}' 범주·계수·기준 범주가 맞지 않다")

    # ---------------------------------------------------------------- 4. 자료 묶기
    m2 = {k: V3M2[k] for k in ("설명", "모형", "학습자료", "특성", "범주", "기준범주", "절편", "계수",
                               "확률보정(2023 검증 연도 Platt)", "예측식", "범주정의", "출처")}
    DATA = {
        "meta": {
            "빌드": build_time,
            "V0_작성": V0["작성"], "V0_경로": V0_REL, "V0_SHA256": v0_sha,
            "예측대상": V0["예측대상"], "확률보정": V0["확률보정"], "최종M1": V0["최종M1"],
            "자료기간": "화재 2021–2024(학습 2021–22, 보정 2023, 시험 2024; 대전은 모형 적합에 쓰지 않음)",
            "sources": sources,
        },
        "categories": cats,
        "labels": labels,
        "category_def": {k: V3M1["범주정의"][k] for k in ("주거유형", "구조군", "지하층")},
        "m1": {"모형": V3M1["모형"], "알고리즘": V3M1["알고리즘"], "학습자료": V3M1["학습자료"]},
        "v2b": {"cols": v2b_cols, "rows": v2b_rows, "가중기준": weight_basis[0]},
        "baseline": baseline,
        "totals": {"학습": [tr_n, tr_k], "전국": [nat_n, nat_k], "대전": [dj_n, dj_k], "유성구": [ys_n, ys_k]},
        "v1": {"설명": V1["설명"], "학습자료": V1["학습자료"], "변수": V1["변수"], "기준범주": V1["기준범주(계수 0)"],
               "1점": V1["1점"], "점수": V1["점수"], "ab": ab, "ab_학습": V1["총점→확률"]["학습 적합(2021–22)"],
               "식": V1["총점→확률"]["식"], "위험등급": grades, "위험등급_원문": V1["위험등급"],
               "범주별": {"cols": s1_cols, "rows": s1_rows}, "점수별": {"cols": s2_cols, "rows": s2_rows}},
        "v4": {"cols": v4_cols, "rows": v4_rows, "주의": v4_notes[0]},
        "t33": {"cols": t33_cols, "rows": t33_rows},
        "t33c": {"cols": t33c_cols, "rows": t33c_rows},
        "perf": perf,
        "m2": m2,
        "misfit_rule": {"최소건수": MISFIT_RULE["최소건수"], "신뢰수준": MISFIT_RULE["신뢰수준"], "z": MISFIT_RULE["z"],
                        "오즈비_상한": MISFIT_RULE["오즈비_상한"], "오즈비_하한": MISFIT_RULE["오즈비_하한"], "최소차이": MISFIT_RULE["최소차이"],
                        "설명": "전국 2021–24(대전 제외) 관측 건수가 최소건수 이상이고, 관측 확대율의 Wilson 구간이 모형 확률을 벗어나며, "
                                "3단계 실질 크기 기준(관측/모형 오즈비 ≥ 상한 또는 ≤ 하한, 차이 ≥ 최소차이)을 넘을 때만 표시한다. "
                                "관측에 학습 연도(2021–22)가 들어 있어 검정이 아니라 표시 규칙이다."},
    }

    tpl = TEMPLATE.read_text(encoding="utf-8")
    if tpl.count("/*__DATA__*/") != 1:
        die("템플릿에 자료 자리표시가 하나가 아니다")
    js = json.dumps(DATA, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/", js)

    # 외부 요청·금지 문장 점검
    low = html.lower()
    for pat in ("http://", "https://", "<link", "@import", "src=", "url(", "//cdn", "fetch(", "xmlhttprequest"):
        if pat in low:
            die(f"HTML에 외부 요청이 될 수 있는 문자열이 있다: {pat}")
    for f in FORBIDDEN:
        if f in html:
            die(f"HTML에 쓰지 않는 문장이 있다: {f}")

    OUT_HTML.write_text(html, encoding="utf-8")
    HASH_OUT.write_text(json.dumps({
        "빌드": build_time, "V0": {"경로": V0_REL, "SHA256": v0_sha, "작성": V0["작성"], "대조": "빌드 스크립트 고정값과 일치"},
        "입력": sources, "출력": {"경로": str(OUT_HTML.relative_to(BASE)), "SHA256": sha256(OUT_HTML),
                                "크기(바이트)": OUT_HTML.stat().st_size},
        "기준선": {"예측합": v2_s, "화재": v2_n, "비율": v2_s / v2_n, "확인": BASELINE_EXPECT,
                  "참고_관측": {"번진": nat_k, "화재": nat_n, "비율": nat_k / nat_n}},
        "모형관측차이_표시": {"규칙": MISFIT_RULE, "고정 조합 수": MISFIT_EXPECT,
                          "경위": "처음 규칙(조건 1·2)은 큰 칸에서 1~1.5%p 차이에도 붙어(18조합), 결과를 본 뒤 메인 결정으로 "
                                  "3단계 실질 크기 기준(조건 3·4)을 더했다(13조합).",
                          "처음 규칙 목록(조건 1·2)": misfit_first, "새 규칙 목록(조건 1~4)": misfit},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"기준선 {v2_s:.4f}/{v2_n} = {v2_s / v2_n:.6f}(소수 넷째 {round(v2_s / v2_n, 4)}) | 참고 관측 {nat_k}/{nat_n} = {nat_k / nat_n:.6f}")
    print(f"모형–관측 차이 표시: 처음 규칙 {len(misfit_first)}조합 → 새 규칙 {len(misfit)}조합(고정값과 일치) | 유성구 {ys_n}/{ys_k} | "
          f"성능 M1 {fmt_pct1(perf['M1']['값'])}% M0 {fmt_pct1(perf['M0']['값'])}%")
    print(f"출력: {OUT_HTML} ({OUT_HTML.stat().st_size:,} 바이트)")


if __name__ == "__main__":
    main()
