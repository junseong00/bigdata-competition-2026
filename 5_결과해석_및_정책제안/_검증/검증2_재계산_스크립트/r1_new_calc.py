# -*- coding: utf-8 -*-
"""독립 재계산 1: 5단계 '새 계산' 값을 4단계 원 결과 표(V4, T07d, T07e, T05j, V1)에서 다시 계산.
문서 작성 에이전트의 스크립트(_build/새계산_유성구.py)는 읽거나 import 하지 않는다.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import math
import pandas as pd
import numpy as np
from scipy import stats

BASE = "/home/junseong/work/빅데이터_경진대회/경진대회_메인/4_머신러닝/결과_표"
v4 = pd.read_csv(f"{BASE}/V4_유성구_유형별_우선순위.csv")
t7d = pd.read_csv(f"{BASE}/T07d_유성구_유형별_기대확대.csv")
t7e = pd.read_csv(f"{BASE}/T07e_유성구_변수별_기대확대.csv")
t5j = pd.read_csv(f"{BASE}/T05j_점수표_등급별_2024.csv")
v1c = pd.read_csv(f"{BASE}/V1_M1점수표_범주별점수.csv")
v1p = pd.read_csv(f"{BASE}/V1_M1점수표_점수별확률.csv")

out = []
def rec(key, val, note=""):
    out.append((key, val, note))
    print(f"{key}: {val}  {note}")

# ---- 0. V4 vs T07d 일치 (같은 표라고 4단계 README가 말함)
cols_v4 = ["구조군", "층수3", "주거유형", "유성구 화재(2021–2024)", "관측 번진 화재", "기대 확대 건수(전국 기준)", "점수표 총점", "점수표 등급"]
cols_7d = ["구조군", "층수3", "주거유형", "화재", "관측_번진", "E", "점수", "점수표 등급"]
a = v4[cols_v4].copy(); a.columns = ["s", "f", "t", "n", "o", "e", "sc", "g"]
b = t7d[cols_7d].copy(); b.columns = ["s", "f", "t", "n", "o", "e", "sc", "g"]
m = a.merge(b, on=["s", "f", "t"], suffixes=("_v4", "_7d"))
assert len(m) == 17 == len(a) == len(b)
for c in ["n", "o", "sc"]:
    assert (m[c + "_v4"] == m[c + "_7d"]).all(), c
assert np.allclose(m["e_v4"], m["e_7d"])
assert (m["g_v4"] == m["g_7d"]).all()
rec("V4=T07d 일치", "17칸 모두 같음")

# ---- 1. 점수표 총점을 V1 범주 점수로 다시 계산해 V4의 총점·등급과 대조
pts = {(r["변수"], r["범주"]): int(r["점수"]) for _, r in v1c.iterrows()}
def score(s, f, t):
    return pts[("구조군", s)] + pts[("층수3", f)] + pts[("주거유형", t)]
def grade(sc):
    return "낮음" if sc <= 2 else ("보통" if sc <= 6 else ("높음" if sc <= 10 else "매우 높음"))
a["sc_re"] = [score(s, f, t) for s, f, t in zip(a.s, a.f, a.t)]
a["g_re"] = a.sc_re.map(grade)
assert (a.sc_re == a.sc).all(), a[a.sc_re != a.sc]
assert (a.g_re == a.g).all()
rec("V4 총점·등급 재계산", "17칸 모두 V1 점수와 일치")

# 총점 -> 확률 식 확인 (V1 점수별 확률 열과 대조)
A, B = -2.847, 0.259
v1p["p_re"] = 1 / (1 + np.exp(-(A + B * v1p["총점"])))
mx = (v1p["p_re"] - v1p["예측 확대 확률(2023 보정, 주)"]).abs().max()
rec("총점→확률 식 최대 오차(반올림 계수 사용)", round(float(mx), 4))
for sc in (2, 3, 7, 10):
    rec(f"  {sc}점 확률", round(float(1 / (1 + math.exp(-(A + B * sc)))) * 100, 1))

# ---- 2. 등급 묶음 합
N = int(a.n.sum()); O = int(a.o.sum()); E = float(a.e.sum())
rec("유성구 화재 합", N); rec("관측 번진 합", O); rec("E 합", round(E, 2))
hi = a[a.sc >= 7]; lo = a[a.sc < 7]
for name, d in [("7점 이상", hi), ("7점 미만", lo)]:
    rec(f"{name}: 칸 수", len(d))
    rec(f"{name}: 화재", int(d.n.sum()), f"({d.n.sum()/N*100:.2f}%)")
    rec(f"{name}: 관측 번진", int(d.o.sum()))
    rec(f"{name}: E", round(float(d.e.sum()), 3), f"(E 비중 {d.e.sum()/E*100:.2f}%)")
for g in ["낮음", "보통", "높음", "매우 높음"]:
    d = a[a.g == g]
    rec(f"등급 {g}", f"칸 {len(d)}, 화재 {d.n.sum()} ({d.n.sum()/N*100:.2f}%), 번진 {d.o.sum()} ({d.o.sum()/O*100:.2f}%), E {d.e.sum():.3f} ({d.e.sum()/E*100:.2f}%)")

def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
def exact_pois(o, alpha=0.05):
    lo_ = 0.0 if o == 0 else stats.chi2.ppf(alpha / 2, 2 * o) / 2
    hi_ = stats.chi2.ppf(1 - alpha / 2, 2 * (o + 1)) / 2
    return lo_, hi_

Oh, Nh, Eh = int(hi.o.sum()), int(hi.n.sum()), float(hi.e.sum())
Ol, Nl, El = int(lo.o.sum()), int(lo.n.sum()), float(lo.e.sum())
w = wilson(Oh, O); rec("번진 22건 중 7점 이상 11건 비중 Wilson", f"{Oh/O*100:.1f}% ({w[0]*100:.1f}~{w[1]*100:.1f})")
w = wilson(Oh, Nh); rec("7점 이상 관측 확대율 Wilson", f"{Oh/Nh*100:.1f}% ({w[0]*100:.1f}~{w[1]*100:.1f})")
w = wilson(Ol, Nl); rec("7점 미만 관측 확대율 Wilson", f"{Ol/Nl*100:.2f}% ({w[0]*100:.1f}~{w[1]*100:.1f})")
lo_, hi_ = exact_pois(Oh); rec("7점 이상 O/E 정확 포아송", f"{Oh/Eh:.3f} ({lo_/Eh:.3f}~{hi_/Eh:.3f})")
lo_, hi_ = exact_pois(Ol); rec("7점 미만 O/E 정확 포아송", f"{Ol/El:.3f} ({lo_/El:.3f}~{hi_/El:.3f})")
lo_, hi_ = exact_pois(O); rec("유성구 전체 O/E 정확 포아송(검산)", f"{O/E:.3f} ({lo_/E:.3f}~{hi_/E:.3f})")

# ---- 3. 두 묶음 O/E 차이 검정 (조건부 이항: 총 O=22 고정, H0: 같은 O/E)
p0 = Eh / (Eh + El)
pg = stats.binom.sf(Oh - 1, O, p0)  # P(X>=11)
pl = stats.binom.cdf(Oh, O, p0)
two = min(1.0, 2 * min(pg, pl))
rec("O/E 이질성: 조건부 이항 기대 7점 이상 몫", f"{p0:.3f} -> 기대 {O*p0:.2f}건, 관측 {Oh}건")
rec("O/E 이질성: 단측 P(X>=11)", round(float(pg), 4))
rec("O/E 이질성: 양측 p(2×단측)", round(float(two), 4))
# 비의 정확 구간: O_h/(O_h+O_l) 의 Clopper-Pearson -> 상대 O/E
cp_lo, cp_hi = stats.beta.ppf(0.025, Oh, O - Oh + 1), stats.beta.ppf(0.975, Oh + 1, O - Oh)
rr = lambda q: (q / (1 - q)) * (El / Eh)
rec("O/E 비(7점 이상 / 미만) 점추정·정확 구간", f"{(Oh/Eh)/(Ol/El):.2f} ({rr(cp_lo):.2f}~{rr(cp_hi):.2f})")

# Fisher: 7점 이상 vs 미만 관측 확대율 차이 (참고: 순위 정의가 같은 자료에서 나온 것이 아니라 전국 모형이므로 '외부' 기준)
tab = [[Oh, Nh - Oh], [Ol, Nl - Ol]]
orf, pf = stats.fisher_exact(tab)
rec("관측 확대율 7점 이상 vs 미만 Fisher", f"OR {orf:.1f}, p={pf:.2e}")

# ---- 4. 1층 칸과의 겹침 (같은 11건인지)
one = a[a.f == "1층"]
rec("1층 칸: 화재·번진", f"{one.n.sum()}건, {one.o.sum()}건")
hi_non1 = hi[hi.f != "1층"]
rec("7점 이상 중 1층이 아닌 칸의 번진", int(hi_non1.o.sum()), f"(화재 {hi_non1.n.sum()}건)")
rec("7점 이상 번진 11건 = 1층 번진 11건?", bool(hi.o.sum() == one.o.sum() and hi_non1.o.sum() == 0 and (one.sc >= 7).all()))
# T07e 대조
r1 = t7e[(t7e["변수"] == "층수3") & (t7e["범주"] == "1층")].iloc[0]
rec("T07e 1층", f"화재 {int(r1['화재'])}, 번진 {int(r1['관측_번진'])}, 비중 {r1['화재']/242*100:.2f}%")

# ---- 5. 부담 1·2위 비중
top2 = a.sort_values("e", ascending=False).head(2)
rec("부담 1·2위 칸", list(zip(top2.s, top2.f, top2.t, top2.n, top2.o)))
rec("부담 1·2위 화재 비중", f"{top2.n.sum()}/{N} = {top2.n.sum()/N*100:.2f}%")
rec("부담 1·2위 E 비중", f"{top2.e.sum()/E*100:.2f}%")
rec("부담 1·2위 관측 번진 / 22", f"{top2.o.sum()} ({top2.o.sum()/O*100:.1f}%)")

# ---- 6. 주택용소방시설 대상 유형
tt = t7e[t7e["변수"] == "주거유형"].set_index("범주")
k = int(tt.loc[["단독", "다가구·다중", "연립·다세대"], "화재"].sum())
rec("주택용소방시설 대상 유형(단독+다가구·다중+연립·다세대)", f"{k}건 = {k/242*100:.2f}%", str(tt["화재"].to_dict()))
rec("  같은 유형의 관측 번진", int(tt.loc[["단독", "다가구·다중", "연립·다세대"], "관측_번진"].sum()))
# V4 로도 계산 (교차 확인)
k2 = int(a[a.t.isin(["단독", "다가구·다중", "연립·다세대"])].n.sum())
rec("  V4로 다시 계산", k2)
rec("다가구·다중 비중", f"{tt.loc['다가구·다중','화재']}/242 = {tt.loc['다가구·다중','화재']/242*100:.2f}%")

# ---- 7. 2024 등급
tot_n = int(t5j["화재"].sum()); tot_o = int(t5j["번진"].sum())
hh = t5j[t5j["등급"].isin(["높음", "매우 높음"])]
rec("T05j 합", f"화재 {tot_n}, 번진 {tot_o}, 확대율 {tot_o/tot_n*100:.2f}%")
rec("2024 높음 이상 화재 비중", f"{hh['화재'].sum()}/{tot_n} = {hh['화재'].sum()/tot_n*100:.2f}%")
rec("2024 높음 이상 번진 비중", f"{hh['번진'].sum()}/{tot_o} = {hh['번진'].sum()/tot_o*100:.2f}%")
rec("반올림값끼리 더하면", f"{round(20.279445*1,1)+round(13.4606,1):.1f} / {round(32.744,1)+round(34.806,1):.1f}")
for _, r in t5j.iterrows():
    rec(f"  2024 {r['등급']} 관측 확대율", f"{r['번진']/r['화재']*100:.2f}%")

# ---- 8. 연평균
rec("유성구 번진 연평균", O / 4)

# ---- 9. 비철근콘크리트 (새계산 CSV에 있는 값, 본문 사용 여부는 따로 확인)
nr = t7e[(t7e["변수"] == "구조군") & (t7e["범주"] != "철근콘크리트계")]
rec("비철근콘크리트 구조 화재·번진·E", f"{int(nr['화재'].sum())}, {int(nr['관측_번진'].sum())}, {nr['E'].sum():.2f} ({nr['E'].sum()/E*100:.1f}%)")

# ---- 10. 7점 이상 칸 목록 (본문 '주로 1층·비철근콘크리트 저층' 서술 확인)
print(hi[["s", "f", "t", "n", "o", "e", "sc", "g"]].to_string())
print(lo[["s", "f", "t", "n", "o", "e", "sc", "g"]].to_string())

# ---- 11. 점수표 7점 경계의 예외 조합 (전체 조합 열거)
S = {k[1]: v for k, v in pts.items() if k[0] == "구조군"}
F = {k[1]: v for k, v in pts.items() if k[0] == "층수3"}
T = {k[1]: v for k, v in pts.items() if k[0] == "주거유형"}
exc = []
for s_, sv in S.items():
    for f_, fv in F.items():
        if f_ == "6층 이상":
            continue
        for t_, tv in T.items():
            tot = sv + fv + tv
            lowrise_nonrc = (f_ == "1층") or (s_ != "철근콘크리트계")
            if lowrise_nonrc and tot < 7:
                exc.append((s_, f_, t_, tot))
rec("'1층 또는 비철근콘크리트 저층(1~5층)'인데 7점 미만인 조합", exc)
rc1 = [(t_, F["1층"] + tv) for t_, tv in T.items()]
rec("철근콘크리트 1층 조합 점수", rc1)

pd.DataFrame(out, columns=["항목", "값", "비고"]).to_csv(
    "/tmp/claude-1004/-home-junseong-work----------/ed58cdea-7de7-4e74-93e7-87e98ffe42bd/scratchpad/verify2/r1_new_calc_out.csv",
    index=False, encoding="utf-8-sig")
