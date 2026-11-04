#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5단계 시제품 자체 검증(검증 ① 반영판).

A. HTML 속 자료(JSON) = 원 입력 파일: V2b 378조합 전부, V4 17칸, V1 점수표, T33·T33c, M2 계수, 표시 규칙 값, 성능 수치, 기준선
B. 화면 JS가 실제로 내는 값 = 원 파일·파이썬 독립 계산(headless Chrome '#selftest'):
   378조합 전부의 계산값(모형–관측 차이 표시 판정 포함), 대표 조합은 버튼을 눌러 화면에 그려진 글자,
   유성구 표 세 가지 정렬, M2 1,600 상황, 화면 문구·주소 동작, 뷰포트 5가지 × (네 탭 + ① 378조합 + ③ 1,600상황) 넘침
C. 모형 파일 대조(읽기만): M2 JSON 예측식 = joblib D_main/M2/logit, V2 1,134행 = joblib D1/M1/logit + 2023 Platt,
   V2b 378행 = V3 M1 식 + V2 학습 분포 가중(노트북 08 방식)
D. Chrome 프로세스 남김 없음

출력: 검증/계산_대조.csv, 검증/검증_요약.md, 검증/자체시험_원자료_1920x1080.json
실행: STAGE5_TMP=<임시 폴더> PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python _build/verify.py
"""
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import NormalDist

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
BASE = HERE.parents[2]
ML = BASE / "4_머신러닝"
ST3 = BASE / "3_상관관계_및_통계_분석"
HTML_PATH = OUT_DIR / "화재확대위험_조회_시제품.html"
VDIR = OUT_DIR / "검증"
sys.path.insert(0, str(HERE))
import chrome_util as cu  # noqa: E402

ALLOWED_PERF = "2024년 화재를 건물 정보만으로 위험순으로 줄 세웠을 때 위험 상위 20% 화재에서 번진 화재의 47.7%가 나왔다(주거유형 평균만 쓰면 39.3%)."
FIXED = ["분모는 화재 건수다. 결과는 '화재가 났을 때 번질 가능성'과의 연관이며 원인이 아니다.",
         "개별 건물이 아니라 유형 단위다.", "지역 기록 관행 차이가 섞일 수 있다."]
FORBIDDEN = ["상위 20%를 점검하면", "절반을 막", "개별 건물 위험 예측", "아파트가 다가구보다 위험", "15층이 8층보다 위험",
             "번째로 안전", "단독주택 거주자가 가장 위험", "설비가 있는 건물은 번지지 않는다", "설비 기록이 있으면 더 번진다",
             "야간 발견 지연이 확대의 원인", "확대를 막으면 사망이 준다", "덜 번진", "덜 번지"]
# 글자 그대로 비교의 한계를 보완하는 핵심어 조합 검사(같은 문장 안에 둘 다 있으면 걸림). 걸린 문장은 아래 허용 목록과 대조한다.
KEYWORD_PAIRS = [("절반", "막"), ("보다", "위험"), ("번째", "안전"), ("가장", "위험"), ("번지지", "않"), ("더", "번진다"),
                 ("덜", "번"), ("원인", "확대의"), ("사망", "준다"), ("설비", "번지"), ("야간", "원인"), ("상위", "점검하면")]
KEYWORD_ALLOW = []   # 사람이 확인해 문제없다고 본 문장(지금은 없음)
BASELINE_EXPECT = (40271, 0.2478)        # 메인 지시: 건수 합, 소수 넷째 자리
MISFIT_MIN_N = 30                        # 메인 지시: 표시 규칙 조건 1(전국 관측 30건 이상)
Z95 = NormalDist().inv_cdf(0.975)        # 조건 2(Wilson 95%)
MISFIT_OR = (1.25, 0.80)                 # 조건 3(3단계 실질 크기 기준: 관측/모형 오즈비 ≥ 1.25 또는 ≤ 0.80)
MISFIT_DIFF = 0.02                       # 조건 4(3단계 실질 크기 기준: |차이| ≥ 2%p)
MISFIT_COUNTS = (18, 13)                 # 메인 지시로 고정: 처음 규칙(조건 1·2) 18조합, 새 규칙(조건 1~4) 13조합
VIEWPORTS = [(1920, 1080, "발표 전체 화면 1920×1080"), (1366, 768, "발표 전체 화면 1366×768"), (1600, 1000, "캡처 크기"),
             (1366, 643, "1366×768 노트북 창 모드(브라우저 틀 제외 추정)"), (1280, 720, "참고 1280×720")]

REC = []          # [묶음, 대상, 항목, 기대값, 화면·HTML 값, 차이, 일치, 대조 수, 불일치 수]


def rec(group, target, item, expected, shown, tol=0.0):
    num_ = (isinstance(expected, (int, float)) and isinstance(shown, (int, float))
            and not isinstance(expected, bool) and not isinstance(shown, bool))
    if num_:
        diff = abs(float(expected) - float(shown))
        ok = diff <= tol
        REC.append([group, target, item, repr(expected), repr(shown), diff, ok, 1, 0 if ok else 1])
    else:
        ok = expected == shown
        REC.append([group, target, item, "" if expected is None else str(expected), "" if shown is None else str(shown), "", ok, 1, 0 if ok else 1])
    return ok


def rec_many(group, target, item, expected, shown, tol):
    """같은 종류의 수치 대조 여러 개를 한 행으로 묶어 기록한다(대조 수·불일치 수·최대 차이)."""
    d = [abs(float(e) - float(s)) for e, s in zip(expected, shown)]
    if len(d) != len(expected) or len(d) != len(shown):
        raise RuntimeError("묶음 대조의 길이가 다르다")
    bad = sum(1 for x in d if not x <= tol)
    REC.append([group, target, item, f"{len(d):,}개 값", f"{len(d):,}개 값", max(d), bad == 0, len(d), bad])
    return bad == 0


def js_fixed(x, d):
    """JS Number.prototype.toFixed와 같은 결과(정확한 이진값 기준, 동점이면 큰 쪽)."""
    return format(Decimal(x).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP), "f")


def pct1(x):
    return js_fixed(x * 100, 1) + "%"


def ratio_txt(x):
    return js_fixed(x, 2)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        return h, [dict(zip(h, row)) for row in r]


def num(s):
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        return float(s)


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def wilson(k, n, z=Z95):
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


def main():
    t0 = dt.datetime.now()
    VDIR.mkdir(exist_ok=True)
    html_text = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html_text, re.S)
    D = json.loads(m.group(1).replace("<\\/", "</"))

    # ------------------------------------------------------------------ A. HTML 자료 = 원 파일
    _, v2b = read_csv(ML / "결과_표/V2b_M1_층수3구간_예측확률.csv")
    K = ("주거유형", "층수3", "구조군", "지하층")
    csv_by = {tuple(r[k] for k in K): r for r in v2b}
    emb = D["v2b"]
    ec = emb["cols"]
    g = "A1 HTML 자료 = V2b 원본(378조합 × 18열)"
    rec(g, "전체", "행 수", len(v2b), len(emb["rows"]))
    for row in emb["rows"]:
        key = tuple(row[ec.index(k)] for k in K)
        src = csv_by[key]
        for c, val in zip(ec, row):
            if c in K or c in ("점수표 등급",):
                rec(g, "|".join(key), c, src[c], val)
            elif c == "외삽 표시":
                rec(g, "|".join(key), c, src[c] if src[c] != "" else None, val)
            else:
                rec(g, "|".join(key), c, num(src[c]), val)
    rec(g, "전체", "가중 기준(모든 행 같음)", sorted({r["가중 기준"] for r in v2b}), [emb["가중기준"]])

    _, v4 = read_csv(ML / "결과_표/V4_유성구_유형별_우선순위.csv")
    g = "A2 HTML 자료 = V4 원본(17칸 × 22열)"
    yc = D["v4"]["cols"]
    rec(g, "전체", "행 수", len(v4), len(D["v4"]["rows"]))
    for src, row in zip(v4, D["v4"]["rows"]):
        name = f"{src['구조군']}|{src['층수3']}|{src['주거유형']}"
        for c, val in zip(yc, row):
            if c in ("구조군", "층수3", "주거유형", "점수표 등급", "비고"):
                rec(g, name, c, src[c], val)
            else:
                rec(g, name, c, num(src[c]), val)
    rec(g, "전체", "주의(모든 행 같음)", sorted({r["주의"] for r in v4}), [D["v4"]["주의"]])

    V1 = json.loads((ML / "설정/V1_M1점수표.json").read_text(encoding="utf-8"))
    g = "A3 HTML 자료 = V1 점수표 JSON"
    for var, d in V1["점수"].items():
        for cat_, pt in d.items():
            rec(g, var, cat_, pt, D["v1"]["점수"][var][cat_])
    for k in ("a", "b"):
        rec(g, "총점→확률(2023 보정)", k, V1["총점→확률"]["주(2023 검증 연도 보정)"][k], D["v1"]["ab"][k])
    thr = {"낮음": "p < 0.10", "보통": "0.10 ≤ p < 0.25", "높음": "0.25 ≤ p < 0.50", "매우 높음": "p ≥ 0.50"}
    rec(g, "위험등급", "원문", V1["위험등급"], D["v1"]["위험등급_원문"])
    rec(g, "위험등급", "원문 형식(빌드가 해석한 기준)", thr, V1["위험등급"])
    rec(g, "위험등급", "해석한 경계", [0.10, 0.25, 0.50], [x["상한"] for x in D["v1"]["위험등급"][:3]])

    g = "A4 HTML 자료 = 3단계 T33·T33c"
    _, t33 = read_csv(ST3 / "결과_표/T33_최종요인목록.csv")
    tc = D["t33"]["cols"]
    rec(g, "T33", "행 수", len(t33), len(D["t33"]["rows"]))
    for src, row in zip(t33, D["t33"]["rows"]):
        for c, val in zip(tc, row):
            rec(g, f"T33 {src['변수']}|{src['범주']}", c, src[c] if isinstance(val, str) else num(src[c]), val)
    _, t33c = read_csv(ST3 / "결과_표/T33c_A보충요인.csv")
    tcc = D["t33c"]["cols"]
    for src, row in zip(t33c, D["t33c"]["rows"]):
        for c, val in zip(tcc, row):
            exp = (src[c] == "True") if isinstance(val, bool) else (src[c] if isinstance(val, str) else num(src[c]))
            rec(g, f"T33c {src['변수']}|{src['범주']}", c, exp, val)

    M2J = json.loads((ML / "설정/V3_M2_로지스틱계수.json").read_text(encoding="utf-8"))
    g = "A5 HTML 자료 = V3 M2 계수 JSON · 표시 규칙 값"
    rec(g, "M2", "절편", M2J["절편"], D["m2"]["절편"])
    for var, d in M2J["계수"].items():
        for cat_, cf in d.items():
            rec(g, var, cat_, cf, D["m2"]["계수"][var][cat_])
    for k in ("a", "b"):
        rec(g, "Platt", k, M2J["확률보정(2023 검증 연도 Platt)"][k], D["m2"]["확률보정(2023 검증 연도 Platt)"][k])
    rec(g, "M2", "범주", M2J["범주"], D["m2"]["범주"])
    rec(g, "M2", "기준범주", M2J["기준범주"], D["m2"]["기준범주"])
    rec(g, "모형–관측 차이 표시 규칙", "조건 1 최소 건수(메인 지시 30)", MISFIT_MIN_N, D["misfit_rule"]["최소건수"])
    rec(g, "모형–관측 차이 표시 규칙", "조건 2 z(95%, 표준정규 0.975 분위수)", Z95, D["misfit_rule"]["z"])
    rec(g, "모형–관측 차이 표시 규칙", "조건 3 오즈비 상한(3단계 실질 크기 1.25)", MISFIT_OR[0], D["misfit_rule"]["오즈비_상한"])
    rec(g, "모형–관측 차이 표시 규칙", "조건 3 오즈비 하한(3단계 실질 크기 0.80)", MISFIT_OR[1], D["misfit_rule"]["오즈비_하한"])
    rec(g, "모형–관측 차이 표시 규칙", "조건 4 최소 차이(3단계 실질 크기 2%p)", MISFIT_DIFF, D["misfit_rule"]["최소차이"])

    g = "A6 HTML 자료 = 성능·기준선 원 파일"
    _, t04 = read_csv(ML / "결과_표/T04a_시험지표_2024.csv")
    for model, key in (("D1/M1/logit", "M1"), ("D1/M0/m0", "M0")):
        r = [x for x in t04 if x["시험자료"] == "전체" and x["표본"] == "D1" and x["확률"] == "보정" and x["모형"] == model and x["지표"] == "포착20"]
        rec(g, f"T04a {model} 포착20", "값", float(r[0]["값"]), D["perf"][key]["값"])
    _, t01 = read_csv(ML / "결과_표/T01a_분할_표본.csv")
    t01d = {(r["분할"], r["부분"]): r for r in t01}
    rec(g, "T01a a_D1 시험", "화재", int(t01d[("a_D1", "시험")]["화재"]), D["perf"]["시험"]["화재"])
    # 새 기준선(메인 결정): V2 전국 건수 × 최종 M1(2023 보정) 확률의 합 ÷ 건수 합
    _, v2 = read_csv(ML / "결과_표/V2_M1_범주조합별_예측확률.csv")
    bn = sum(int(r["전국 2021–24(대전 제외) 건수"]) for r in v2)
    bs = math.fsum(int(r["전국 2021–24(대전 제외) 건수"]) * float(r["예측확률_최종M1(2023 보정)"]) for r in v2)
    base_rate = bs / bn
    rec(g, "기준선", "화재 수 합(V2) = 40,271(메인 확인 조건)", BASELINE_EXPECT[0], bn)
    rec(g, "기준선", "예측 평균 소수 넷째 자리 = 0.2478(메인 확인 조건)", BASELINE_EXPECT[1], round(base_rate, 4))
    rec(g, "기준선", "화재 수(HTML)", bn, D["baseline"]["화재"])
    rec(g, "기준선", "예측 확률 합 Σn·p(HTML vs 파이썬)", bs, D["baseline"]["예측합"], tol=1e-9)
    rec(g, "기준선", "비율(HTML vs 파이썬)", base_rate, D["baseline"]["비율"], tol=1e-15)
    mo = [r for r in v2b if r["지하층"] == "모름"]
    on = sum(int(r["전국 2021–24(대전 제외) 건수"]) for r in mo)
    ok_ = sum(int(r["전국 2021–24(대전 제외) 번진 건수"]) for r in mo)
    rec(g, "기준선", "화재 수 합 V2 = V2b '모름' 행 합", on, bn)
    tn = sum(int(t01d[("a_D1", p)]["화재"]) for p in ("학습", "검증", "시험"))
    tk = sum(int(t01d[("a_D1", p)]["번진 화재"]) for p in ("학습", "검증", "시험"))
    rec(g, "기준선", "화재 수 합 V2 = T01a a_D1 학습+검증+시험", tn, bn)
    rec(g, "참고 관측 확대율", "번진(V2b '모름' 합 = T01a 합)", tk, ok_)
    rec(g, "참고 관측 확대율", "번진(HTML)", ok_, D["baseline"]["관측"]["번진"])
    rec(g, "참고 관측 확대율", "화재(HTML)", on, D["baseline"]["관측"]["화재"])
    rec(g, "참고 관측 확대율", "비율(HTML)", ok_ / on, D["baseline"]["관측"]["비율"])

    # ------------------------------------------------------------------ B. 화면 JS (headless Chrome)
    cats = D["categories"]
    ci = {k: {v: i for i, v in enumerate(cats[k])} for k in cats}
    pts = V1["점수"]
    ab = V1["총점→확률"]["주(2023 검증 연도 보정)"]

    def misfit_py(r):
        """반환: (표시, Wilson 하한, 상한, 오즈비(관측/모형), 차이(관측−모형), 조건 2, 조건 3·4)."""
        n, k, p = int(r["전국 2021–24(대전 제외) 건수"]), int(r["전국 2021–24(대전 제외) 번진 건수"]), float(r["예측확률_최종M1(2023 보정)"])
        if n < MISFIT_MIN_N:
            return False, None, None, None, None, None, None
        lo, hi = wilson(k, n)
        out = p < lo or p > hi
        orr = (k / (n - k) if n > k else math.inf) / (p / (1 - p))
        diff = k / n - p
        big = (orr >= MISFIT_OR[0] or orr <= MISFIT_OR[1]) and abs(diff) >= MISFIT_DIFF
        return out and big, lo, hi, orr, diff, out, big

    def signed_pp(d):
        return ("+" if d >= 0 else "−") + js_fixed(abs(d * 100), 1) + "%p"
    misfit_first = [tuple(r[k] for k in K) for r in v2b if misfit_py(r)[5]]      # 처음 규칙(조건 1·2)
    misfit_list = [tuple(r[k] for k in K) for r in v2b if misfit_py(r)[0]]       # 새 규칙(조건 1~4)

    def idx4(t, f, s, b):
        return [ci["주거유형"][t], ci["층수3"][f], ci["구조군"][s], ci["지하층"][b]]
    named = [("다가구·다중", "2~5층", "철근콘크리트계", "모름"), ("다가구·다중", "2~5층", "철근콘크리트계", "없음"),
             ("다가구·다중", "2~5층", "철근콘크리트계", "있음"), ("아파트", "6층 이상", "철근콘크리트계", "모름"),
             ("아파트", "6층 이상", "철근콘크리트계", "있음"), ("단독", "1층", "조적계", "모름"), ("단독", "1층", "조적계", "없음"),
             ("단독", "2~5층", "철근콘크리트계", "모름"), ("기타", "1층", "가설·경량", "모름"), ("단독", "1층", "목조계", "모름"),
             ("아파트", "1층", "철근콘크리트계", "모름"), ("아파트", "2~5층", "목조계", "없음"), ("아파트", "2~5층", "목조계", "모름")]
    flagged_x = [tuple(r[k] for k in K) for r in v2b if r["외삽 표시"] == "학습 자료 없음(외삽)"]
    flagged_r = [tuple(r[k] for k in K) for r in v2b if r["외삽 표시"] == "드묾(학습 10건 미만)"]
    pmin = min(v2b, key=lambda r: float(r["예측확률_최종M1(2023 보정)"]))
    pmax = max(v2b, key=lambda r: float(r["예측확률_최종M1(2023 보정)"]))
    combos = (named + misfit_first + flagged_x[:3] + flagged_x[-2:] + flagged_r[:3] + flagged_r[-2:]
              + [tuple(pmin[k] for k in K), tuple(pmax[k] for k in K)])
    seen = set()
    combos = [c for c in combos if not (c in seen or seen.add(c))]
    S_VARS = ["발화요인", "착화물", "시간대", "계절"]
    bP = M2J["확률보정(2023 검증 연도 Platt)"]["b"]

    def m2_or(sel):
        dz = sum(M2J["계수"][v][sel[i]] - M2J["계수"][v][M2J["기준범주"][v]] for i, v in enumerate(S_VARS))
        return math.exp(bP * dz), [math.exp(bP * (M2J["계수"][v][sel[i]] - M2J["계수"][v][M2J["기준범주"][v]])) for i, v in enumerate(S_VARS)]
    allsit = [(a, b_, c, d) for a in M2J["범주"]["발화요인"] for b_ in M2J["범주"]["착화물"] for c in M2J["범주"]["시간대"] for d in M2J["범주"]["계절"]]
    smin = min(allsit, key=lambda s: m2_or(s)[0])
    smax = max(allsit, key=lambda s: m2_or(s)[0])
    sidx = lambda s: [M2J["범주"][v].index(s[i]) for i, v in enumerate(S_VARS)]  # noqa: E731
    scen_t = [tuple(M2J["기준범주"][v] for v in S_VARS), ("방화의심", "침구,직물류", "0~5시", "겨울"), ("부주의", "식품", "18~23시", "여름"),
              smin, smax, ("전기적 요인", "위험물등", "6~11시", "봄"), ("화학적 요인", "가연성가스", "0~5시", "겨울"),
              ("전기적 요인", "침구,직물류", "0~5시", "겨울")]
    scen = [sidx(s) for s in scen_t]
    spec = {"combos": [idx4(*c) for c in combos], "scen": scen}

    url_base = HTML_PATH.as_uri()
    offset = cu.viewport_offset(url_base)
    runs = {}
    for (w, h, label) in VIEWPORTS:
        runs[(w, h)] = cu.selftest(url_base, w, h, spec=spec, offset=offset)
        la = runs[(w, h)]["layoutAll"]
        print(f"  자체 시험 {w}×{h}: 뷰포트 {runs[(w, h)]['viewport']}, rem {runs[(w, h)]['rem']:.2f}px, "
              f"① 넘침 {la['lookupOverCount']}/{la['lookupStates']} ③ 넘침 {la['scenarioOverCount']}/{la['scenarioStates']}")
    P = runs[(1920, 1080)]

    g = "B1 화면 JS 계산 = V2b 원본·파이썬 독립 계산(378조합 전부)"
    rec(g, "전체", "조합 수", 378, len(P["all"]))
    js_misfit = []
    for row in P["all"]:
        t, f, s, b, p, ratio, total, ps, grade, flag, trn, natn, natk, mflag, mlo, mhi, mor, mdiff, mout, mbig = row
        src = csv_by[(t, f, s, b)]
        name = f"{t}|{f}|{s}|{b}"
        pc = float(src["예측확률_최종M1(2023 보정)"])
        rec(g, name, "번질 확률(M1, 2023 보정)", pc, p)
        rec(g, name, "기준선 대비 배수(= 확률 ÷ 기준선 24.8%, 파이썬 독립 계산)", pc / base_rate, ratio, tol=1e-12)
        tot_py = pts["구조군"][s] + pts["층수3"][f] + pts["주거유형"][t]
        rec(g, name, "점수표 총점(V2b 열)", int(src["점수표 총점"]), total)
        rec(g, name, "점수표 총점(V1 점수 합, 파이썬)", tot_py, total)
        rec(g, name, "점수표 확률(V2b 열)", float(src["점수표 예측확률(2023 보정)"]), ps, tol=1e-12)
        rec(g, name, "점수표 확률(V1 식, 파이썬)", sigmoid(ab["a"] + ab["b"] * tot_py), ps, tol=1e-12)
        rec(g, name, "점수표 등급", src["점수표 등급"], grade)
        rec(g, name, "외삽 표시", src["외삽 표시"] if src["외삽 표시"] != "" else None, flag)
        rec(g, name, "학습 건수", int(src["학습(2021–22 전국, 대전 제외) 건수"]), trn)
        rec(g, name, "전국 2021–24 건수", int(src["전국 2021–24(대전 제외) 건수"]), natn)
        rec(g, name, "전국 2021–24 번진 건수", int(src["전국 2021–24(대전 제외) 번진 건수"]), natk)
        pf, plo, phi, por, pdiff, pout, pbig = misfit_py(src)
        rec(g, name, "모형–관측 차이 표시 판정(조건 1~4, 파이썬 독립 계산)", pf, mflag)
        if plo is not None:
            rec(g, name, "조건 2 판정(Wilson 구간 밖)", pout, mout)
            rec(g, name, "조건 3·4 판정(3단계 실질 크기)", pbig, mbig)
            rec(g, name, "Wilson 95% 하한", plo, mlo, tol=1e-12)
            rec(g, name, "Wilson 95% 상한", phi, mhi, tol=1e-12)
            if math.isfinite(por):
                rec(g, name, "오즈비(관측/모형)", por, mor, tol=1e-12)
            rec(g, name, "차이(관측−모형)", pdiff, mdiff, tol=1e-15)
        if mflag:
            js_misfit.append((t, f, s, b))
    rec(g, "전체", "모형–관측 차이 표시 조합 수(JS = 파이썬)", len(misfit_list), len(js_misfit))
    rec(g, "전체", "표시 조합 목록(JS = 파이썬)", misfit_list, js_misfit)
    rec(g, "전체", "처음 규칙(조건 1·2) 조합 수 = 고정값 18", MISFIT_COUNTS[0], len(misfit_first))
    rec(g, "전체", "새 규칙(조건 1~4) 조합 수 = 고정값 13", MISFIT_COUNTS[1], len(misfit_list))
    rec(g, "전체", "빌드 기록(입력_해시.json)의 새 규칙 목록 = 파이썬", [list(c) for c in misfit_list],
        [e["조합"] for e in json.loads((HERE / "입력_해시.json").read_text(encoding="utf-8"))["모형관측차이_표시"]["새 규칙 목록(조건 1~4)"]])

    g = "B2 화면 글자 = 원본(대표 조합, 버튼을 눌러 표시된 값)"
    rec(g, "① 주거유형 버튼", "점수 없이 범주 이름만(검증 ① 지적 7)", cats["주거유형"], P["typeButtons"])
    gb = [r for r in t33 if r["변수"] == "지하층" and r["범주"] == "있음"][0]
    rec(g, "① 표시 규칙 안내", "네 조건과 값(30건, 95%, 오즈비 1.25·0.80, 2%p)", True,
        f"관측 {MISFIT_MIN_N}건 이상, 관측 95% 구간이 모형 확률을 벗어나고 3단계 실질 크기 기준(오즈비 ≥{js_fixed(MISFIT_OR[0], 2)} 또는 ≤{js_fixed(MISFIT_OR[1], 2)}, "
        f"차이 ≥{round(MISFIT_DIFF * 100)}%p)을 넘을 때만" in P["lkNotes"] and "검정이 아닌 표시 규칙" in P["lkNotes"])
    rec(g, "① 지하층 단서", "3단계 등급·OR 포함(T33 값)", True,
        f"3단계 '{gb['등급']}', OR {js_fixed(float(gb['OR']), 2)}" in P["baseNote"] and "요인으로 제시하지 않는다" in P["baseNote"])
    for c, u in zip(combos, P["ui"]):
        src = csv_by[c]
        t, f, s, b = c
        name = "|".join(c)
        pc = float(src["예측확률_최종M1(2023 보정)"])
        psc = float(src["점수표 예측확률(2023 보정)"])
        n_tr, n_nat, k_nat = int(src["학습(2021–22 전국, 대전 제외) 건수"]), int(src["전국 2021–24(대전 제외) 건수"]), int(src["전국 2021–24(대전 제외) 번진 건수"])
        rec(g, name, "선택 표시", f"{t} · {f} · {s} · 지하층 {b}", u["title"])
        rec(g, name, "번질 확률 글자", pct1(pc), u["p"])
        rec(g, name, "기준선 대비 배수 글자(소수 둘째 자리)", ratio_txt(pc / base_rate), u["ratio"])
        rec(g, name, "구조 점수", f"{pts['구조군'][s]}점", u["s"])
        rec(g, name, "층수 점수", f"{pts['층수3'][f]}점", u["f"])
        rec(g, name, "주거유형 점수(점수표 카드)", f"{pts['주거유형'][t]}점", u["t"])
        rec(g, name, "총점", f"{src['점수표 총점']}점", u["total"])
        rec(g, name, "점수표 확률 글자", pct1(psc), u["pscore"])
        rec(g, name, "점수표 등급", src["점수표 등급"], u["grade"])
        rec(g, name, "등급 이름표 '점수표 등급'(검증 ① 지적 5)", True, "점수표 등급" in u["scres"])
        for lab, key_n, key_k, uk in (("학습 2021–22(전국, 대전 제외)", "학습(2021–22 전국, 대전 제외) 건수", "학습(2021–22 전국, 대전 제외) 번진 건수", "tr"),
                                      ("전국 2021–24(대전 제외)", "전국 2021–24(대전 제외) 건수", "전국 2021–24(대전 제외) 번진 건수", "nat"),
                                      ("대전 2021–24", "대전 2021–24 건수", "대전 2021–24 번진 건수", "dj"),
                                      ("유성구 2021–24", "유성구 2021–24 건수", "유성구 2021–24 번진 건수", "ys")):
            n_, k_ = int(src[key_n]), int(src[key_k])
            rec(g, name, f"근거 건수 행: {lab}", [lab, f"{n_:,}", f"{k_:,}", pct1(k_ / n_) if n_ >= 10 else "–"], u[uk])
        fl = src["외삽 표시"]
        rec(g, name, "근거 카드 표시", f"주의 · {fl} (위 경고 참고)" if fl else f"학습 자료(2021–22)에 이 조합이 {n_tr:,}건 있다(외삽·드묾 표시 없음).", u["flag"])
        # 헤드라인 꼬리표·흐림·경고(검증 ① 지적 2)
        exp_tag = ("" if not fl else (f"외삽: 학습 0건, 전국 화재 {n_nat:,}건" if "외삽" in fl else f"드묾: 학습 {n_tr:,}건"))
        rec(g, name, "헤드라인 외삽·드묾 꼬리표", exp_tag, u["tagFlag"])
        rec(g, name, "헤드라인 숫자 흐림(외삽·드묾일 때만)", [bool(fl), bool(fl)], [u["dimP"], u["dimR"]])
        rec(g, name, "헤드라인 근처 외삽·드묾 경고", ("" if not fl else ("외삽 값:" if "외삽" in fl else "드문 조합:")),
            u["alertFlag"][:len("외삽 값:")] if fl and "외삽" in fl else (u["alertFlag"][:len("드문 조합:")] if fl else u["alertFlag"]))
        # 모형–관측 차이 꼬리표(검증 ① 지적 3, 조건 1~4)
        mf, mlo, mhi, mor, mdiff, _, _ = misfit_py(src)
        rec(g, name, "모형–관측 차이 꼬리표", (f"모형과 관측이 다름: 관측 {pct1(k_nat / n_nat)}({k_nat:,}/{n_nat:,}건)" if mf else ""), u["tagMisfit"])
        rec(g, name, "모형–관측 차이 경고(구간·모형 확률·오즈비·차이)", True,
            (f"({pct1(mlo)}~{pct1(mhi)})" in u["alertMisfit"] and f"모형 확률 {pct1(pc)}" in u["alertMisfit"]
             and f"관측/모형 오즈비 {js_fixed(mor, 2)}, 차이 {signed_pp(mdiff)}" in u["alertMisfit"]) if mf else u["alertMisfit"] == "")
        rec(g, name, "게이지 M1 글자", True, f"M1 {pct1(pc)}" in u["gaugeText"])
        rec(g, name, "게이지 점수표 글자", True, f"점수표 {pct1(psc)}" in u["gaugeText"])

    g = "B3 유성구 표 글자 = V4 원본(세 가지 정렬)"
    order_cat = {k: {v: i for i, v in enumerate(cats[k])} for k in ("구조군", "층수3", "주거유형")}

    def cell_name(r):
        return f"{r['구조군']} · {r['층수3']} · {'기타 주거' if r['주거유형'] == '기타' else r['주거유형']}"
    exp_orders = {
        "cell": sorted(v4, key=lambda r: (order_cat["구조군"][r["구조군"]], order_cat["층수3"][r["층수3"]], order_cat["주거유형"][r["주거유형"]])),
        "risk": sorted(v4, key=lambda r: (int(r["건당 위험 순위(평균 예측 확률)"]), int(r["부담 순위(기대 확대 건수)"]))),
        "burden": sorted(v4, key=lambda r: int(r["부담 순위(기대 확대 건수)"])),
    }
    for mode, rows in exp_orders.items():
        shown = P["ys"][mode]
        rec(g, f"정렬={mode}", "행 수", len(rows), len(shown))
        rec(g, f"정렬={mode}", "행 순서(칸 이름)", [cell_name(r) for r in rows], [x[0] for x in shown])
        for r, x in zip(rows, shown):
            n_, k_ = int(r["유성구 화재(2021–2024)"]), int(r["관측 번진 화재"])
            E, Ex = float(r["기대 확대 건수(전국 기준)"]), float(r["기대 확대 건수(작은 반복 제외, 참고)"])
            sm = int(r["작은 반복 화재 행(순서보정·동일내용)"])
            exp = [cell_name(r), f"{n_:,}", f"{k_:,}" + (f" ({pct1(k_ / n_)})" if n_ >= 10 else ""),
                   pct1(float(r["평균 예측 확대 확률(전국 M1, 2023 보정)"])), f"{r['건당 위험 순위(평균 예측 확률)']}위",
                   js_fixed(E, 1), f"{r['부담 순위(기대 확대 건수)']}위 ({r['순위 5%']}~{r['순위 95%']})",
                   (f"{sm:,} ({js_fixed(E - Ex, 1)})" if sm > 0 else "0"), r["비고"]]
            for lab, e_, s_ in zip(["칸", "화재", "번진(관측 확대율)", "평균 예측 확률", "건당 위험 순위", "기대 확대 건수 E",
                                    "부담 순위(흔들림)", "작은 반복(E 중 몫)", "비고"], exp, x):
                rec(g, f"정렬={mode} {cell_name(r)}", lab, e_, s_)
        Tn = sum(int(r["유성구 화재(2021–2024)"]) for r in v4)
        Tk = sum(int(r["관측 번진 화재"]) for r in v4)
        TE = sum(float(r["기대 확대 건수(전국 기준)"]) for r in v4)
        TEx = sum(float(r["기대 확대 건수(작은 반복 제외, 참고)"]) for r in v4)
        Ts = sum(int(r["작은 반복 화재 행(순서보정·동일내용)"]) for r in v4)
        rec(g, f"정렬={mode}", "합계 행", [f"합계 ({len(v4)}칸)", f"{Tn:,}", f"{Tk:,}", "", "", js_fixed(TE, 1), "", f"{Ts:,} ({js_fixed(TE - TEx, 1)})", ""],
            P["ys"][mode + "_total"])
    Tdj = sum(float(r["기대 확대 건수(대전 보정, 참고·표본 안 값)"]) for r in v4)
    for frag in (f"{Tn:,}건(번진 {Tk:,}건)", f"E 합 {js_fixed(TE, 1)}건", f"관측 번진 {Tk:,}건", f"대전 보정 E {js_fixed(Tdj, 1)}건",
                 "2021–2024년 확대로 기록된 비율이 전국 기대보다 낮았다(화재 단위)", "흩어짐을 넣으면 구간이 1을 포함한다"):   # 2026-11-04 저녁: README 오후 메모대로 문구 교체
        rec(g, "요약 줄", f"포함: {frag}", True, frag in P["ysFacts"])
    rec(g, "표 머리", "작은 반복 열: 건수 측정값 · E 중 몫 모형 계산값(검증 ① 지적 17)", True,
        "작은 반복 화재건수 측정값(E 중 몫) 모형 계산값" in P["ysHead"])

    g = "B4 화면 JS M2 오즈 배수 = V3 M2 JSON 식(1,600 상황 전부)"
    rec(g, "전체", "상황 수", len(allsit), len(P["sc"]))
    for row in P["sc"]:
        sel = tuple(row[:4])
        rec(g, "|".join(sel), "오즈 배수(기준 상황 대비)", m2_or(sel)[0], row[4], tol=1e-12)

    g = "B5 화면 글자 = M2 JSON 식(대표 상황, 버튼을 눌러 표시된 값)"
    grades_bd = [x["상한"] for x in D["v1"]["위험등급"] if x["상한"] is not None]
    rec(g, "환산 예", "예시 기준 확률 = V1 등급 경계값", [0.10, 0.25, 0.50], grades_bd)
    t33g = {(r["변수"], r["범주"]): r for r in t33}
    for sel, u in zip(scen_t, P["scUi"]):
        tot, parts = m2_or(sel)
        nm = "|".join(sel)
        rec(g, nm, "합계 오즈 배수 글자", js_fixed(tot, 2), u["or"])
        rec(g, nm, "큰 글자 옆 이름표(검증 ① 지적 1)", "오즈 배수(확률 배수 아님)", u["oddslab"])
        rec(g, nm, "확률 환산 예 p′ = OR·p/(1−p+OR·p)(파이썬 독립 계산)", " / ".join(pct1(tot * p / (1 - p + tot * p)) for p in grades_bd), u["convVal"])
        rec(g, nm, "환산 예 문장 머리", "기준 상황에서 번질 확률이 10% / 25% / 50%인 건물이라면 이 상황에서는", u["conv"][:len("기준 상황에서 번질 확률이 10% / 25% / 50%인 건물이라면 이 상황에서는")])
        for v, c_, pv in zip(S_VARS, sel, parts):
            rec(g, nm, f"막대 글자 {v} {c_}", True, ("×" + js_fixed(pv, 2)) in u["bars"])
        rec(g, nm, "막대 글자 합계", True, ("×" + js_fixed(tot, 2)) in u["bars"])
        # 3단계 칩과 단서(검증 ① 지적 9)
        exp_chips = []
        for v, c_ in zip(S_VARS, sel):
            if (v, c_) not in t33g:
                exp_chips.append(f"{v} {c_}: 기준 범주")
            else:
                cav = " (기상 미조정)" if v == "계절" else (" (경계 사례)" if v == "시간대" and c_ == "0~5시" else "")
                exp_chips.append(f"{v} {c_}: 3단계 {t33g[(v, c_)]['등급']}{cav}")
        rec(g, nm, "3단계 칩(단서 포함)", exp_chips, u["chips"])
        # 같은 계수로 묶인 범주 각주(검증 ① 지적 8)
        ties = [f"{v} " + "·".join([c_] + [c for c in M2J["범주"][v] if c != c_ and M2J["계수"][v][c] == M2J["계수"][v][c_]])
                for v, c_ in zip(S_VARS, sel) if any(c != c_ and M2J["계수"][v][c] == M2J["계수"][v][c_] for c in M2J["범주"][v])]
        rec(g, nm, "같은 계수 범주 각주", ("* 모형이 구분하지 않는 범주(벌점으로 같은 계수): " + " / ".join(ties)) if ties else "", u["ties"])

    g = "B6 화면 문구"
    rec(g, "④ 성능", "허용 문구와 글자까지 같음", ALLOWED_PERF, P["perf"])
    rec(g, "④ 성능", "표본·출처 포함", True, ("2024 시험 10,163건(대전 제외, D1)" in P["perfSrc"]) and ("T04a_시험지표_2024.csv" in P["perfSrc"]))
    for fx in FIXED:
        rec(g, "바닥 고정 문구", fx, True, fx in P["footer"])
    rec(g, "① 기준선", "정의·값·건수 글자(새 기준선 + 참고 관측)",
        f"기준선 = 전국(대전 제외) 2021–24 주거화재 {bn:,}건의 M1 예측 확률 평균 {pct1(base_rate)}(같은 모형·같은 보정, 모형 계산값). "
        f"참고: 같은 화재의 관측 확대율 {pct1(ok_ / on)}(번진 {ok_:,} / {on:,}건, 측정값)", P["baseText"])
    rec(g, "④ 출처", "기준선 계산식 글자(예측 합 / 건수)", True,
        f"{bs:,.1f} / {bn:,} = {pct1(base_rate)}" in P["srcDate"] and f"{ok_:,} / {on:,} = {pct1(ok_ / on)}" in P["srcDate"])
    rec(g, "④ 출처", "V0 목록 SHA(빌드 스크립트 고정) 표시", True, f"SHA {D['meta']['V0_SHA256'][:12]}, 고정" in P["srcDate"])
    rec(g, "④ T33 제목", "'3단계 추정값' 꼬리표(검증 ① 지적 17)", True, "3단계 추정값" in P["evTitle"])
    for frag in ("건물상태 공가(빈집) 1.94", "소방서 거리 5~10km 1.32", "10km 초과 1.58"):
        rec(g, "④ A 보충 문구(검증 ① 지적 11)", f"포함: {frag}", True, frag in P["t33Notes"])
    sent = "예측 모형이라 3단계(연도·시도 보정)와 크기가 다르고, 일부 범주(예: 착화물 '기타')는 방향도 다르다. 요인의 크기와 판정은 3단계 값을 따른다"
    rec(g, "③ 주석(메인 지시 문장)", "포함", True, sent in P["scNotes"])
    m2_etc = math.exp(bP * M2J["계수"]["착화물"]["기타"])
    t3_etc = float(t33g[("착화물", "기타")]["OR"])
    rec(g, "③ 주석의 사실 확인", "착화물 '기타': M2 오즈 배수와 3단계 OR의 방향이 반대", True, (m2_etc - 1) * (t3_etc - 1) < 0)
    rec(g, "주소(#) 동작(검증 ① 지적 10)", "④를 누르면 #evidence", "#evidence", P["hashAfterEvidence"])
    rec(g, "주소(#) 동작(검증 ① 지적 10)", "'#yuseong'으로 열면 '칸 순서'가 눌린 상태", ["cell"], P["ysPressedOnPlainHash"])
    rec(g, "주소(#) 동작(검증 ① 지적 10)", "'#yuseong'으로 열면 주소가 #yuseong=cell", "#yuseong=cell", P["hashAfterYuseong"])
    dom_texts = [re.sub(r"<[^>]+>", " ", runs[k]["_dom"]) for k in runs]
    ui_texts = [x for u in P["ui"] for x in (u["alertFlag"], u["alertMisfit"], u["tagFlag"], u["tagMisfit"], u["flag"])] + \
               [x for u in P["scUi"] for x in (u["conv"], u["ties"], " ".join(u["chips"]))]
    for fb in FORBIDDEN:
        rec(g, "쓰지 않는 문장(글자 그대로)", fb, False, fb in html_text or any(fb in t for t in dom_texts) or any(fb in t for t in ui_texts))
    hits = set()
    for t in dom_texts + ui_texts:
        for s_ in re.split(r"[.!?\n]", t):
            for a, b in KEYWORD_PAIRS:
                if a in s_ and b in s_ and s_.strip() not in KEYWORD_ALLOW:
                    hits.add((a, b, s_.strip()[:120]))
    rec(g, "핵심어 조합 검사(검증 ① 지적 15 보완)", "걸린 문장(허용 목록 밖)", [], sorted(hits))
    t33_rows = {x[0]: x for x in P["t33"]}
    rec(g, "④ T33 행렬", "변수 행 수(주거유형 포함 8)", 8, len(t33_rows))

    g = "B7 배치(스크롤 없이 보이는지)"
    for (w, h, label) in VIEWPORTS:
        R = runs[(w, h)]
        rec(g, f"{w}×{h} {label}", "뷰포트 크기", [w, h], R["viewport"])
        for L in R["layout"]:
            rec(g, f"{w}×{h} {label}", f"탭 {L['tab']}: 본문 세로 넘침 없음(scrollH {L['mainScrollH']} ≤ clientH {L['mainClientH']})", True, L["mainScrollH"] <= L["mainClientH"])
            rec(g, f"{w}×{h} {label}", f"탭 {L['tab']}: 본문 가로 넘침 없음", True, L["mainScrollW"] <= L["mainClientW"])
            rec(g, f"{w}×{h} {label}", f"탭 {L['tab']}: 문서 스크롤 없음", True, L["docScrollH"] <= L["innerH"] and L["docScrollW"] <= L["innerW"])
            rec(g, f"{w}×{h} {label}", f"탭 {L['tab']}: 칸·패널 밖으로 넘친 요소 없음", [], L["overflow"])
        la = R["layoutAll"]
        REC.append([g, f"{w}×{h} {label}", f"① 378조합 전부 그려 넘침 없음(최대 초과 {la['lookupMaxExcess']}px)", "0건", f"{la['lookupOverCount']}건",
                    "", la["lookupOverCount"] == 0, la["lookupStates"], la["lookupOverCount"]])
        REC.append([g, f"{w}×{h} {label}", f"③ 1,600상황 전부 그려 넘침 없음(최대 초과 {la['scenarioMaxExcess']}px)", "0건", f"{la['scenarioOverCount']}건",
                    "", la["scenarioOverCount"] == 0, la["scenarioStates"], la["scenarioOverCount"]])
        if (w, h) != (1920, 1080):   # 계산 결과는 뷰포트와 무관해야 한다
            rec("B1 화면 JS 계산 = V2b 원본·파이썬 독립 계산(378조합 전부)", f"{w}×{h}", "378조합 계산값이 1920×1080 실행과 같음", True, R["all"] == P["all"])
            rec("B4 화면 JS M2 오즈 배수 = V3 M2 JSON 식(1,600 상황 전부)", f"{w}×{h}", "1,600 상황 값이 1920×1080 실행과 같음", True, R["sc"] == P["sc"])

    g = "B8 외부 요청 0"
    for (w, h, label) in VIEWPORTS:
        rec(g, f"{w}×{h}", "브라우저가 불러온 외부 자원(performance resource)", [], runs[(w, h)]["resources"])
    low = html_text.lower()
    for pat in ("http://", "https://", "<link", "@import", "src=", "url(", "//cdn", "fetch(", "xmlhttprequest", "<iframe", "<img"):
        rec(g, "HTML 원문", f"'{pat}' 없음", False, pat in low)

    # ------------------------------------------------------------------ C. 모형 파일(joblib)·근거끼리 재계산
    import joblib
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ML))
    m2 = joblib.load(ML / "모형/분할a/D_main__M2__logit.joblib")
    g = "C1 M2 JSON 식 = joblib D_main/M2/logit"
    rec(g, "모형", "특성 순서", M2J["특성"], list(m2.cols))
    buildings = [("아파트", "6~10층", "철근콘크리트계", "없음"), ("단독", "1층", "조적계", "미상"),
                 ("다가구·다중", "3층", "철근콘크리트계", "있음"), ("기타", "1층", "가설·경량", "없음"), ("연립·다세대", "21층 이상", "목조계", "있음")]
    rows = [b_ + s_ for b_ in buildings for s_ in allsit]
    dfm = pd.DataFrame(rows, columns=["주거유형", "층수9", "구조군", "지하층"] + S_VARS)
    p_model = m2.predict(dfm)
    zj = np.array([M2J["절편"] + sum(M2J["계수"][v][r[i]] for i, v in enumerate(M2J["특성"])) for r in rows])
    p_json = 1 / (1 + np.exp(-zj))
    zm = np.log(p_model / (1 - p_model))
    nS = len(allsit)
    ref_i = allsit.index(tuple(M2J["기준범주"][v] for v in S_VARS))
    for bi in range(len(buildings)):
        sl = slice(bi * nS, (bi + 1) * nS)
        rec_many(g, "|".join(buildings[bi]) + " × 상황 1,600개", "원 확률(JSON 식 vs 모형)", p_json[sl], p_model[sl], tol=1e-9)
        z0 = zm[bi * nS + ref_i]
        or_model = [math.exp(bP * (zm[bi * nS + si] - z0)) for si in range(nS)]
        or_json = [m2_or(s_)[0] for s_ in allsit]
        rec_many(g, "|".join(buildings[bi]) + " × 상황 1,600개", "같은 건물 오즈 배수(JSON 식 vs 모형, 기준 상황 대비)", or_json, or_model, tol=1e-9)

    m1 = joblib.load(ML / "모형/분할a/D1__M1__logit.joblib")
    M1J = json.loads((ML / "설정/V3_M1_로지스틱계수.json").read_text(encoding="utf-8"))
    a1, b1 = M1J["확률보정(2023 검증 연도 Platt)"]["a"], M1J["확률보정(2023 검증 연도 Platt)"]["b"]
    g = "C2 V2 1,134행 = joblib D1/M1/logit(+2023 Platt) = V3 M1 식"
    rec(g, "모형", "특성 순서", M1J["특성"], list(m1.cols))
    F9 = "층수 범주(9구간)"
    df1 = pd.DataFrame([(r["주거유형"], r[F9], r["구조군"], r["지하층"]) for r in v2], columns=["주거유형", "층수9", "구조군", "지하층"])
    p1 = m1.predict(df1)
    cal1 = [sigmoid(a1 + b1 * math.log(x / (1 - x))) for x in p1]
    rec_many(g, "V2 1,134행", "원 확률(V2 vs 모형)", [float(r["예측확률_최종M1(원)"]) for r in v2], p1, tol=1e-9)
    rec_many(g, "V2 1,134행", "2023 보정 확률(V2 vs 모형+Platt)", [float(r["예측확률_최종M1(2023 보정)"]) for r in v2], cal1, tol=1e-9)

    def m1_json(t, f9, s, b):
        z = M1J["절편"] + M1J["계수"]["주거유형"][t] + M1J["계수"]["층수9"][f9] + M1J["계수"]["구조군"][s] + M1J["계수"]["지하층"][b]
        return sigmoid(z), sigmoid(a1 + b1 * z)
    pj = [m1_json(r["주거유형"], r[F9], r["구조군"], r["지하층"]) for r in v2]
    rec_many(g, "V2 1,134행", "원 확률(V2 vs V3 M1 식)", [float(r["예측확률_최종M1(원)"]) for r in v2], [x[0] for x in pj], tol=1e-12)
    rec_many(g, "V2 1,134행", "2023 보정 확률(V2 vs V3 M1 식)", [float(r["예측확률_최종M1(2023 보정)"]) for r in v2], [x[1] for x in pj], tol=1e-12)

    # C3: V2b 378행을 V3 M1 식과 V2 학습 건수만으로 다시 계산(노트북 08 방식: (주거유형·층수3) 안 학습 분포로 층수 9구간을 가중,
    #     학습 화재 10건 미만이면 층수3 전체 분포로 대신, '모름'은 같은 방식의 지하층(없음·있음·미상) 분포로 다시 가중)
    g = "C3 V2b 378행 = V3 M1 식 + V2 학습 분포 가중(노트북 08 방식)"
    F3 = {"1층": ["1층"], "2~5층": ["2층", "3층", "4층", "5층"], "6층 이상": ["6~10층", "11~15층", "16~20층", "21층 이상"]}
    BS = ["없음", "있음", "미상"]
    ntr = {}
    for r in v2:
        k3 = (r["주거유형"], r[F9], r["지하층"])
        ntr[k3] = ntr.get(k3, 0) + int(r["학습(2021–22 전국, 대전 제외) 건수"])
    types = M1J["범주"]["주거유형"]

    def weights(t, f3):
        n_tf = sum(ntr.get((t, f, b), 0) for f in F3[f3] for b in BS)
        use = [t] if n_tf >= 10 else types
        tot = sum(ntr.get((tt, f, b), 0) for tt in use for f in F3[f3] for b in BS)
        w9 = {f: sum(ntr.get((tt, f, b), 0) for tt in use for b in BS) / tot for f in F3[f3]}
        wb = {b: sum(ntr.get((tt, f, b), 0) for tt in use for f in F3[f3]) / tot for b in BS}
        return w9, wb
    e_cal, e_raw, s_cal, s_raw = [], [], [], []
    for r in v2b:
        t, f3, s, b = r["주거유형"], r["층수3"], r["구조군"], r["지하층"]
        w9, wb = weights(t, f3)
        pb = {bb: (sum(w * m1_json(t, f, s, bb)[1] for f, w in w9.items()), sum(w * m1_json(t, f, s, bb)[0] for f, w in w9.items())) for bb in BS}
        if b == "모름":
            pc_, pr_ = sum(wb[bb] * pb[bb][0] for bb in BS), sum(wb[bb] * pb[bb][1] for bb in BS)
        else:
            pc_, pr_ = pb[b]
        e_cal.append(float(r["예측확률_최종M1(2023 보정)"]))
        e_raw.append(float(r["예측확률_최종M1(원)"]))
        s_cal.append(pc_)
        s_raw.append(pr_)
    rec_many(g, "V2b 378행", "2023 보정 확률(V2b vs 다시 계산)", e_cal, s_cal, tol=1e-12)
    rec_many(g, "V2b 378행", "원 확률(V2b vs 다시 계산)", e_raw, s_raw, tol=1e-12)

    # ------------------------------------------------------------------ D. Chrome 프로세스 남김
    left = cu.leftover_chrome()
    rec("D1 Chrome 프로세스 정리", "실행 뒤", "남은 headless Chrome 프로세스 수", 0, len(left))
    sandbox_used = any(x[2] for x in cu.log())
    rec("D1 Chrome 프로세스 정리", "실행", "--no-sandbox 사용 여부", False, sandbox_used)

    # ------------------------------------------------------------------ 저장
    with open(VDIR / "계산_대조.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["묶음", "대상", "항목", "기대값(원 파일·독립 계산)", "화면·HTML 값", "차이(절댓값, 묶은 행은 최대)", "일치", "대조 수", "불일치 수"])
        for r in REC:
            w.writerow(r[:5] + ["" if r[5] == "" else f"{r[5]:.3e}", "예" if r[6] else "아니오", r[7], r[8]])
    raw = {k: v for k, v in P.items() if k != "_dom"}
    raw["spec"] = spec
    (VDIR / "자체시험_원자료_1920x1080.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    groups = {}
    for r in REC:
        G = groups.setdefault(r[0], {"n": 0, "bad": 0, "maxdiff": None})
        G["n"] += r[7]
        G["bad"] += r[8]
        if r[5] != "":
            G["maxdiff"] = r[5] if G["maxdiff"] is None else max(G["maxdiff"], r[5])
    total_bad = sum(G["bad"] for G in groups.values())
    lines = ["# 5단계 시제품 자체 검증 요약(검증 ① 반영 뒤)\n",
             f"- 실행: {t0:%Y-%m-%d %H:%M:%S} ~ {dt.datetime.now():%H:%M:%S}, `_build/verify.py` (AI 에이전트 작성·실행, 사람 검토 전)",
             f"- 대상: `화재확대위험_조회_시제품.html` (SHA-256 `{hashlib.sha256(HTML_PATH.read_bytes()).hexdigest()}`)",
             f"- Chrome: `{cu.CHROME}` headless(new), 뷰포트 {len(VIEWPORTS)}가지, 실행 {len(cu.log())}회, --no-sandbox {'사용' if sandbox_used else '사용 안 함'}, 임시 프로필은 실행마다 만들고 지움",
             f"- 상세: `검증/계산_대조.csv` ({len(REC):,}행; 같은 종류의 수치 대조를 묶은 행은 '대조 수' 열에 개수를 적음), 1920×1080 자체 시험 원자료 `검증/자체시험_원자료_1920x1080.json`\n",
             "| 묶음 | 대조 수 | 불일치 | 최대 차이(수치 항목) |", "|---|---:|---:|---:|"]
    for k in sorted(groups):
        G = groups[k]
        lines.append(f"| {k} | {G['n']:,} | {G['bad']} | {'' if G['maxdiff'] is None else f'{G['maxdiff']:.2e}'} |")
    lines.append(f"| **합계** | **{sum(G['n'] for G in groups.values()):,}** | **{total_bad}** | |\n")
    lines.append("## 기준선(메인 결정, 검증 ① 반영)\n")
    lines.append(f"- 같은 40,271건(전국(대전 제외) 2021–24 D1)에 대한 최종 M1(2023 보정) 예측 확률의 평균 = Σ(V2 건수 × 확률) / Σ 건수 = "
                 f"{bs:,.4f} / {bn:,} = **{base_rate:.6f}**(소수 넷째 자리 {round(base_rate, 4)}). 확인 조건(건수 {BASELINE_EXPECT[0]:,}, {BASELINE_EXPECT[1]}) 일치.")
    lines.append(f"- 참고 관측 확대율 {ok_:,} / {on:,} = {ok_ / on:.6f}(측정값).\n")
    lines.append(f"## 모형–관측 차이 표시: 처음 규칙 {len(misfit_first)}조합 → 새 규칙 {len(misfit_list)}조합\n")
    lines.append(f"- 새 규칙(네 조건을 모두 만족할 때만): ① 전국 2021–24(대전 제외) 관측 {MISFIT_MIN_N}건 이상 ② 관측 확대율의 Wilson 95% 구간이 모형 확률(최종 M1, 2023 보정)을 벗어남 "
                 f"③ 관측 오즈 ÷ 모형 오즈 ≥ {MISFIT_OR[0]} 또는 ≤ {MISFIT_OR[1]:.2f} ④ |관측 확대율 − 모형 확률| ≥ {MISFIT_DIFF * 100:.0f}%p.")
    lines.append("- 경위: 처음 규칙(① ②, 메인이 정함)은 건수가 큰 칸에서 1~1.5%p 차이에도 꼬리표가 붙었다(18조합). 관측에 확대율이 높던 2021–22가 들어 있어 "
                 "기간 차이(같은 40,271건 전체에서 관측/예측 1.02)만으로도 생길 수 있다. 그래서 메인 결정으로 3단계 보고서가 미리 정한 실질 크기 기준"
                 "(\"OR ≥ 1.25 또는 ≤ 0.80, 그리고 |위험차| ≥ 2%p\")을 ③ ④로 더했다(새 기준값을 만든 것이 아님). **이 변경은 결과를 본 뒤에 했다.**")
    lines.append("- 검정이 아니라 표시 규칙이다(관측에 학습 연도가 들어 있고 다중 비교 보정을 하지 않음). 화면 JS와 파이썬 독립 계산의 판정이 378조합 모두 같다.\n")

    def misfit_table(lst, with_new):
        out = ["| 조합 | 전국 화재 | 번진 | 관측 | M1(2023 보정) | Wilson 95% | 오즈비(관측/모형) | 차이(관측−모형) |" + (" 새 규칙 |" if with_new else ""),
               "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---|" if with_new else "")]
        for c in lst:
            r = csv_by[c]
            n_, k_ = int(r["전국 2021–24(대전 제외) 건수"]), int(r["전국 2021–24(대전 제외) 번진 건수"])
            _, lo, hi, orr, diff, _, big = misfit_py(r)
            out.append(f"| {' · '.join(c)} | {n_:,} | {k_:,} | {pct1(k_ / n_)} | {pct1(float(r['예측확률_최종M1(2023 보정)']))} | {pct1(lo)}~{pct1(hi)} | "
                       f"{orr:.4f} | {signed_pp(diff)} |" + ((" 표시 |" if big else " 빠짐 |") if with_new else ""))
        return out
    lines.append(f"### 처음 규칙(① ②) 목록: {len(misfit_first)}조합\n")
    lines += misfit_table(misfit_first, True)
    lines.append(f"\n### 새 규칙(① ~ ④) 최종 목록: {len(misfit_list)}조합\n")
    lines += misfit_table(misfit_list, False)
    lines.append("\n## 뷰포트별 배치\n")
    lines.append("| 뷰포트 | rem(px) | ① 조회 | ② 유성구 | ③ 상황 | ④ 근거 | ① 378조합 넘침 | ③ 1,600상황 넘침 |")
    lines.append("|---|---:|---|---|---|---|---:|---:|")
    for (w, h, label) in VIEWPORTS:
        R = runs[(w, h)]
        cells = {L["tab"]: f"{L['mainScrollH']}/{L['mainClientH']}" for L in R["layout"]}
        la = R["layoutAll"]
        lines.append(f"| {w}×{h} ({label}) | {R['rem']:.1f} | {cells['lookup']} | {cells['yuseong']} | {cells['scenario']} | {cells['evidence']} | "
                     f"{la['lookupOverCount']} | {la['scenarioOverCount']} |")
    lines.append("\n(탭 칸의 값은 본문 scrollHeight / clientHeight(px). 넘침 칸은 그린 상태 가운데 본문·칸·패널이 넘친 상태 수.)\n")
    lines.append(f"## 대표 조합(버튼으로 누른 {len(combos)}조합)\n")
    for c in combos:
        src = csv_by[c]
        lines.append(f"- {' · '.join(c)}: M1 {pct1(float(src['예측확률_최종M1(2023 보정)']))}, 학습 {src['학습(2021–22 전국, 대전 제외) 건수']}건"
                     + (f", {src['외삽 표시']}" if src["외삽 표시"] else "") + (", 모형–관측 차이 표시" if c in misfit_list else "")
                     + f", 유성구 {src['유성구 2021–24 건수']}건")
    lines.append("\n## 읽는 법\n")
    lines.append("- A: 빌드가 HTML에 넣은 자료를 다시 꺼내 원 CSV·JSON과 값 하나하나를 비교했다(수치는 같은 배정밀도 값인지, 차이 0이어야 일치). 기준선은 V2로 따로 계산해 대조했다.")
    lines.append("- B: headless Chrome으로 `#selftest`를 열어 화면 JS가 계산·표시한 값을 DOM에서 읽고, 원 파일과 파이썬 독립 계산값(배수, Wilson 구간, 오즈 배수, 확률 환산)에 대조했다. "
                 "B2·B3·B5는 화면에 그려진 글자(반올림 포함)를 비교했다.")
    lines.append("- C: 4단계 모형 파일(joblib)을 읽기만 해 예측값을 다시 계산했다. C3은 V2b 378행 전부를 V3 M1 식과 V2 학습 건수만으로 노트북 08 방식대로 다시 계산했다.")
    lines.append("- 허용 오차: 원 값 그대로 옮긴 값은 0, JS `Math.exp`와 파이썬 `math.exp` 차이가 들 수 있는 식 계산은 1e-12, 모형 파일 대조는 1e-9.")
    lines.append("- B7은 뷰포트마다 네 탭과 ① 378조합·③ 1,600상황 전부를 실제로 그려 본문·문서 스크롤과 칸·패널 단위 넘침(2px 초과)을 확인했다. "
                 "1366×643은 1366×768 노트북에서 전체 화면이 아닌 창 모드일 때의 뷰포트를 가정한 값이다.")
    lines.append("- 쓰지 않는 문장은 글자 그대로 비교하고, 핵심어 조합(같은 문장에 '절반'+'막', '보다'+'위험' 등)도 따로 찾았다. 바꿔 쓴 문장을 모두 잡지는 못하므로 사람 검토로 보완한다.")
    (VDIR / "검증_요약.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8 + len(groups)]))
    print(f"전체 대조 {sum(G['n'] for G in groups.values()):,}개(기록 {len(REC):,}행), 불일치 {total_bad}개, 모형–관측 차이 표시 {len(misfit_list)}조합")
    if total_bad:
        for r in REC:
            if not r[6]:
                print("  불일치:", r[:6])
        sys.exit(1)


if __name__ == "__main__":
    main()
