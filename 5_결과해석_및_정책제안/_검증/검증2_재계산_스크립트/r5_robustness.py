# -*- coding: utf-8 -*-
"""추가 점검: 유성구 등급 묶음 O/E의 민감도(작은 반복 제외 E, 대전 보정 E, 최종 부스팅 E)와
대상 기준(점수 문턱) 민감도, 두 묶음 O/E 차이 검정, 시범 평가 검정력(대략)."""
import math
import pandas as pd
import numpy as np
from scipy import stats

S4 = "/home/junseong/work/빅데이터_경진대회/경진대회_메인/4_머신러닝/결과_표"
v4 = pd.read_csv(f"{S4}/V4_유성구_유형별_우선순위.csv")
n = v4["유성구 화재(2021–2024)"]; o = v4["관측 번진 화재"]; sc = v4["점수표 총점"]
Es = {
    "전국 기준(주)": v4["기대 확대 건수(전국 기준)"],
    "작은 반복 제외": v4["기대 확대 건수(작은 반복 제외, 참고)"],
    "대전 보정(표본 안)": v4["기대 확대 건수(대전 보정, 참고·표본 안 값)"],
    "최종 부스팅": v4["기대 확대 건수(최종 부스팅, 참고)"],
}
def pois(k):
    return (stats.chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0), stats.chi2.ppf(0.975, 2 * (k + 1)) / 2
hi = sc >= 7
Oh, Ol = int(o[hi].sum()), int(o[~hi].sum()); O = Oh + Ol
print("관측: 7점 이상", Oh, "/ 7점 미만", Ol)
for k, e in Es.items():
    Eh, El = e[hi].sum(), e[~hi].sum()
    lh, uh = pois(Oh); ll, ul = pois(Ol)
    p0 = Eh / (Eh + El)
    p1 = stats.binom.sf(Oh - 1, O, p0)
    lo_cp, hi_cp = stats.beta.ppf(0.025, Oh, O - Oh + 1), stats.beta.ppf(0.975, Oh + 1, O - Oh)
    rr = lambda q: (q / (1 - q)) * (El / Eh)
    print(f"[{k}] E {Eh:.2f}/{El:.2f} | O/E 7점 이상 {Oh/Eh:.2f} ({lh/Eh:.2f}~{uh/Eh:.2f}), 7점 미만 {Ol/El:.2f} ({ll/El:.2f}~{ul/El:.2f}) | 비 {(Oh/Eh)/(Ol/El):.2f} ({rr(lo_cp):.2f}~{rr(hi_cp):.2f}), 양측 p≈{min(1,2*p1):.3f}")

print("\n점수 문턱 민감도 (유성구 화재·관측 번진·E)")
for t in range(4, 12):
    m = sc >= t
    print(f"  {t}점 이상: 화재 {int(n[m].sum())} ({n[m].sum()/242*100:.1f}%), 번진 {int(o[m].sum())}, E {Es['전국 기준(주)'][m].sum():.1f}")
print("유성구 칸에 있는 총점:", sorted(sc.unique()))
print("건당 위험 순위 1~9위 = 7점 이상 칸?", sorted(v4.loc[hi, "건당 위험 순위(평균 예측 확률)"].tolist()))

# 시범 평가 검정력(대략): 7점 이상 유형의 연간 기대 번진 = 관측 11건/4년 = 2.75건, 정확 포아송 단측 검정(α=0.05)
lam_year = 11 / 4
print("\n시범 평가 검정력(대략, 7점 이상 유형 번진 건수가 절반으로 줄 때, 단측 α=0.05 정확 포아송)")
for yrs in (1, 2, 3, 5, 10):
    mu0 = lam_year * yrs; mu1 = mu0 * 0.5
    # 귀무 mu0에서 하한 기각역: X <= c 이고 P(X<=c|mu0) <= 0.05
    c = -1
    while stats.poisson.cdf(c + 1, mu0) <= 0.05:
        c += 1
    power = stats.poisson.cdf(c, mu1) if c >= 0 else 0.0
    print(f"  {yrs}년: 기대 {mu0:.1f}건 → {mu1:.1f}건, 기각역 X≤{c}, 검정력 {power:.2f}")
