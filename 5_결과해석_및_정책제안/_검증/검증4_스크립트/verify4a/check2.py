# 검증 4a 2부: 다른 4단계 결과와의 대조, V3 계수식 대조, 검정력, 해석 문장 점검용 값
import os, json, math
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/home/junseong/work/빅데이터_경진대회/경진대회_메인/4_머신러닝"
OUT = os.path.dirname(os.path.abspath(__file__))
V2 = pd.read_csv(f"{BASE}/결과_표/V2_M1_범주조합별_예측확률.csv", encoding="utf-8-sig")
V4 = pd.read_csv(f"{BASE}/결과_표/V4_유성구_유형별_우선순위.csv", encoding="utf-8-sig")
g = pd.read_csv(f"{OUT}/r2_칸별.csv", encoding="utf-8-sig")
P = "예측확률_최종M1(2023 보정)"

print("=== A. V2 최종M1 = 로지스틱 열인지 ===")
print("최대 |최종M1 - 로지스틱| (보정):", float((V2[P] - V2["예측확률_로지스틱(2023 보정)"]).abs().max()),
      " (원):", float((V2["예측확률_최종M1(원)"] - V2["예측확률_로지스틱(원)"]).abs().max()))

print("\n=== B. V3 계수 JSON 식으로 다시 계산 ===")
J = json.load(open(f"{BASE}/설정/V3_M1_로지스틱계수.json", encoding="utf-8"))
z = (J["절편"] + V2["주거유형"].map(J["계수"]["주거유형"]) + V2["층수 범주(9구간)"].map(J["계수"]["층수9"])
     + V2["구조군"].map(J["계수"]["구조군"]) + V2["지하층"].map(J["계수"]["지하층"]))
assert z.notna().all()
p_raw = 1 / (1 + np.exp(-z))
a, b = J["확률보정(2023 검증 연도 Platt)"]["a"], J["확률보정(2023 검증 연도 Platt)"]["b"]
p_cal = 1 / (1 + np.exp(-(a + b * z)))
d_raw = (p_raw - V2["예측확률_로지스틱(원)"]).abs(); d_cal = (p_cal - V2[P]).abs()
m_dj = V2["대전 2021–24 건수"] > 0
print(f"전체 1,134 조합: 최대 차이 원 {d_raw.max():.2e}, 보정 {d_cal.max():.2e}")
print(f"대전 화재가 있는 조합 {int(m_dj.sum())}개: 최대 차이 원 {d_raw[m_dj].max():.2e}, 보정 {d_cal[m_dj].max():.2e}")
E_json = float((V2['대전 2021–24 건수'] * p_cal).sum()); E_v2 = float((V2['대전 2021–24 건수'] * V2[P]).sum())
print(f"대전 기대 확대 건수: JSON 식 {E_json:.6f}, V2 {E_v2:.6f}")

print("\n=== C. 점수표 총점 다시 계산(V1 JSON) ===")
S = json.load(open(f"{BASE}/설정/V1_M1점수표.json", encoding="utf-8"))
sc = (V2["구조군"].map(S["점수"]["구조군"]) + V2["층수3"].map(S["점수"]["층수3"]) + V2["주거유형"].map(S["점수"]["주거유형"]))
print("총점 불일치 행:", int((sc != V2["점수표 총점"]).sum()))
fl = {"1층": "1층", "2층": "2~5층", "3층": "2~5층", "4층": "2~5층", "5층": "2~5층"}
f3 = V2["층수 범주(9구간)"].map(lambda s: fl.get(s, "6층 이상"))
print("층수3 불일치 행:", int((f3 != V2["층수3"]).sum()))
aa, bb = S["총점→확률"]["주(2023 검증 연도 보정)"]["a"], S["총점→확률"]["주(2023 검증 연도 보정)"]["b"]
for t in [6, 7]:
    print(f"총점 {t}: p = {1/(1+math.exp(-(aa+bb*t))):.4f}")

print("\n=== D. V4(유성구 17칸)와 대조 ===")
k = ["구조군", "층수3", "주거유형"]
gy = g[g.ys_n > 0][k + ["ys_n", "ys_o", "ys_e", "ys_meanp", "score"]]
m = gy.merge(V4, on=k, how="outer", indicator=True)
print("칸 일치:", m["_merge"].value_counts().to_dict())
print("화재 차이 최대", int((m.ys_n - m["유성구 화재(2021–2024)"]).abs().max()),
      "번진 차이 최대", int((m.ys_o - m["관측 번진 화재"]).abs().max()),
      "E 차이 최대", float((m.ys_e - m["기대 확대 건수(전국 기준)"]).abs().max()),
      "평균예측 차이 최대", float((m.ys_meanp - m["평균 예측 확대 확률(전국 M1, 2023 보정)"]).abs().max()),
      "점수 차이 최대", int((m.score - m["점수표 총점"]).abs().max()))
print("V4 합: 화재", int(V4["유성구 화재(2021–2024)"].sum()), "번진", int(V4["관측 번진 화재"].sum()),
      "E", round(float(V4["기대 확대 건수(전국 기준)"].sum()), 4))

print("\n=== E. 7점 이상 묶음의 구성(대전) ===")
dj = g[g.dj_n > 0].copy()
hi = dj[dj.score >= 7]
print("7점 이상 칸 수", len(hi), "화재", int(hi.dj_n.sum()), "번진", int(hi.dj_o.sum()))
print(hi.sort_values("dj_n", ascending=False)[k + ["score", "dj_n", "dj_o", "ys_n", "ys_o"]].to_string())
t = hi.dj_n.sum()
print(f"  1층(단층) 비중: {hi.loc[hi.층수3=='1층','dj_n'].sum()/t:.3f}")
print(f"  철근콘크리트계 아닌 구조 비중: {hi.loc[hi.구조군!='철근콘크리트계','dj_n'].sum()/t:.3f}")
print(f"  주거유형 '기타' 비중: {hi.loc[hi.주거유형=='기타','dj_n'].sum()/t:.3f}")
print(f"  조적·목조·가설 구조 + 1층 비중: {hi.loc[hi.구조군.isin(['조적계','목조계','가설·경량']) & (hi.층수3=='1층'),'dj_n'].sum()/t:.3f}")
print(f"  (조적·목조·가설 구조의 1층) 또는 기타 주거: {hi.loc[(hi.구조군.isin(['조적계','목조계','가설·경량']) & (hi.층수3=='1층')) | (hi.주거유형=='기타'),'dj_n'].sum()/t:.3f}")
print(f"  목조계 비중: {hi.loc[hi.구조군=='목조계','dj_n'].sum()/t:.3f}, 가설·경량 비중: {hi.loc[hi.구조군=='가설·경량','dj_n'].sum()/t:.3f}, 조적 {hi.loc[hi.구조군=='조적계','dj_n'].sum()/t:.3f}")
# 대전 전체에서 7점 미만인데 1층 또는 비철근콘크리트인 칸
lo = dj[dj.score < 7]
print("7점 미만 칸 중 1층 또는 철근콘크리트 아닌 칸:")
print(lo[(lo.층수3 == '1층') | (lo.구조군 != '철근콘크리트계')][k + ["score", "dj_n", "dj_o"]].to_string())

print("\n=== F. 철근콘크리트 다가구·아파트(층수 구분 없음) 비중 ===")
for kk, nm in [("ys", "유성구"), ("dj", "대전"), ("ot", "대전(유성구 외)")]:
    tot = g[f"{kk}_n"].sum()
    rc = g[g.구조군 == "철근콘크리트계"]
    a1 = rc.loc[rc.주거유형 == "다가구·다중", f"{kk}_n"].sum(); a2 = rc.loc[rc.주거유형 == "아파트", f"{kk}_n"].sum()
    print(f"{nm}: RC 다가구 전체 {a1}, RC 아파트 전체 {a2}, 합 {(a1+a2)/tot:.4f}")

print("\n=== G. 유성구 vs 대전 다른 구 차이의 검정(참고) ===")
# 7점 이상 화재 비중 10.3% vs 17.6%
tab = [[25, 242 - 25], [158, 900 - 158]]
print("7점 이상 화재 비중 Fisher:", stats.fisher_exact(tab))
tab2 = [[191, 242 - 191], [549, 900 - 549]]
print("RC 다가구(2~5층)·아파트(6층+) 비중 Fisher:", stats.fisher_exact(tab2))
# 7점 이상/미만의 O/E 비가 같은가: 조건부 이항 검정
for nm, (o1, e1, o2, e2) in {"대전": (62, 75.43098508726524, 93, 111.77977472550977),
                              "유성구": (11, 11.23315371915762, 11, 24.185457201199306),
                              "대전(유성구 외)": (51, 64.19783136810761, 82, 87.59431752431045)}.items():
    n = o1 + o2; p0 = e1 / (e1 + e2)
    r = stats.binomtest(o1, n, p0, alternative="two-sided")
    ci = r.proportion_ci(method="exact")
    # O/E 비(7점 이상/미만)와 정확 구간: pi = R*e1/(R*e1+e2) → R = pi*e2/((1-pi)*e1)
    R = (o1 / e1) / (o2 / e2)
    Rlo = ci.low * e2 / ((1 - ci.low) * e1); Rhi = ci.high * e2 / ((1 - ci.high) * e1)
    print(f"{nm}: O/E(7+)/O/E(7-) = {R:.3f} ({Rlo:.3f}~{Rhi:.3f}), 조건부 이항 양측 p = {r.pvalue:.4f}")
# 관측 확대율 비(7점 이상/미만)
for nm, (o1, n1, o2, n2) in {"대전": (62, 183, 93, 959), "유성구": (11, 25, 11, 217), "대전(유성구 외)": (51, 158, 82, 742)}.items():
    rr = (o1 / n1) / (o2 / n2)
    se = math.sqrt(1 / o1 - 1 / n1 + 1 / o2 - 1 / n2)
    print(f"{nm}: 관측 확대율 7+ {o1/n1:.4f}, 7- {o2/n2:.4f}, 비 {rr:.3f} (로그 정규 근사 95% {rr*math.exp(-1.96*se):.2f}~{rr*math.exp(1.96*se):.2f})")
print("기대 확대율 비(대전) =", round((75.43098508726524 / 183) / (111.77977472550977 / 959), 3))

print("\n=== H. 칸 수준 순서 확인(대전 5건 이상 칸) ===")
d5 = dj[dj.dj_n >= 5].copy()
rho = stats.spearmanr(d5.dj_meanp, d5.dj_rate)
print("5건 이상 칸", len(d5), "Spearman(평균 예측, 관측 확대율) =", round(rho.statistic, 3), "p =", round(rho.pvalue, 4))
w = stats.spearmanr(dj.dj_meanp, dj.dj_rate)
print("대전 34칸 전체 Spearman =", round(w.statistic, 3))
# 0.83 배 축소 뒤 칸별 포아송 적합도(5건 이상 칸)
c = 155 / 187.21075981277502
d5["exp_sc"] = d5.dj_e * c
chi = (((d5.dj_o - d5.exp_sc) ** 2) / d5.exp_sc).sum()
print(f"5건 이상 칸 {len(d5)}개, 0.83배 축소 뒤 Pearson χ² = {chi:.2f} (df≈{len(d5)-1}), p ≈ {1-stats.chi2.cdf(chi, len(d5)-1):.3f}")
print(d5.sort_values("dj_meanp", ascending=False)[k + ["score", "dj_n", "dj_o", "dj_rate", "dj_meanp", "exp_sc"]].to_string())

print("\n=== I. 기준선 40,271건 평균 예측 ===")
nn = V2["전국 2021–24(대전 제외) 건수"]
print("전국(대전 제외) 2021–24 건수 합", int(nn.sum()), "평균 예측(보정)", float((nn * V2[P]).sum() / nn.sum()))
print("학습 건수 합", int(V2["학습(2021–22 전국, 대전 제외) 건수"].sum()))
