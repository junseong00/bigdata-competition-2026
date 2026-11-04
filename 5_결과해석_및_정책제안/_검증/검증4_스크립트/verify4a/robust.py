# 검증 4a 5부: 7점 기준의 민감도, 주거유형 기준과의 비교, 작은 반복 화재 제외, 과산포 반영 검정력
import os, json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/home/junseong/work/빅데이터_경진대회/경진대회_메인"
OUT = os.path.dirname(os.path.abspath(__file__))
exec(open(f"{OUT}/raw_recount.py", encoding="utf-8").read().split("# 연도별")[0])  # d 준비(출력 포함)

def cp(x, n):
    lo = 0.0 if x == 0 else stats.beta.ppf(0.025, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(0.975, x + 1, n - x)
    return lo, hi

print("\n=== 1. 기준 점수별: 대전 화재 비중 / 번진 화재 비중 / 관측 확대율(이상 vs 미만) ===")
N, O = len(d), int(d.y.sum())
for t in range(4, 12):
    h = d[d.score >= t]; l = d[d.score < t]
    print(f"{t:>2}점 이상: 화재 {len(h)/N:.3f} ({len(h)}), 번진 {h.y.sum()/O:.3f} ({int(h.y.sum())}), 확대율 {h.y.mean():.3f} vs {l.y.mean():.3f} (비 {h.y.mean()/l.y.mean():.2f}), 이상 O/E {h.y.sum()/h.p.sum():.3f}, 미만 O/E {l.y.sum()/l.p.sum():.3f}")

print("\n=== 2. 같은 크기의 주거유형 기준과 비교(대전) ===")
for nm, m in [("단독+기타", d.주거유형.isin(["단독", "기타"])), ("단독", d.주거유형 == "단독"), ("기타", d.주거유형 == "기타"),
              ("7점 이상", d.score >= 7), ("1층(단층)", d.층수3 == "1층"), ("철근콘크리트계 아님", d.구조군 != "철근콘크리트계"),
              ("단독+기타 중 7점 이상", d.주거유형.isin(["단독", "기타"]) & (d.score >= 7)),
              ("단독+기타 중 7점 미만", d.주거유형.isin(["단독", "기타"]) & (d.score < 7)),
              ("7점 이상 중 단독+기타 아님", ~d.주거유형.isin(["단독", "기타"]) & (d.score >= 7))]:
    h = d[m]
    lo, hi = cp(int(h.y.sum()), O)
    print(f"{nm}: 화재 {len(h)} ({len(h)/N:.3f}), 번진 {int(h.y.sum())} ({h.y.sum()/O:.3f}, 95% {lo:.3f}~{hi:.3f}), 확대율 {h.y.mean():.3f}, 비중 비 {h.y.sum()/O/(len(h)/N):.2f}")
# M0(주거유형 평균) 순위로 상위 16% 화재를 고르면? → M0 점수 = 학습 자료 주거유형별 평균 확대율(V2 학습 열로 계산)
V2 = pd.read_csv(f"{ROOT}/4_머신러닝/결과_표/V2_M1_범주조합별_예측확률.csv", encoding="utf-8-sig")
tr = V2.groupby("주거유형")[["학습(2021–22 전국, 대전 제외) 건수", "학습(2021–22 전국, 대전 제외) 번진 건수"]].sum()
m0 = (tr.iloc[:, 1] / tr.iloc[:, 0]).sort_values(ascending=False)
print("학습 자료 주거유형별 확대율(M0 순위):", m0.round(3).to_dict())

print("\n=== 3. 작은 반복 화재(순서보정·동일내용) 제외 ===")
small = (d["결합방식"].astype(str) == "순서보정") | (d["동일내용_다른조사서"] == True)
print("대전 작은 반복 행", int(small.sum()), "유성구", int((small & d.ys).sum()), "번진", int(d.loc[small, "y"].sum()))
e = d[~small]
for nm, m in [("대전", e.index == e.index), ("유성구", e.ys), ("대전(유성구 외)", ~e.ys)]:
    x = e[m]; h = x[x.score >= 7]; l = x[x.score < 7]
    rc = ((x.구조군 == "철근콘크리트계") & (((x.층수3 == "2~5층") & (x.주거유형 == "다가구·다중")) | ((x.층수3 == "6층 이상") & (x.주거유형 == "아파트"))))
    print(f"{nm}: 화재 {len(x)}, 7점 이상 화재 비중 {len(h)/len(x):.3f}, 번진 중 7점 이상 {h.y.sum()}/{x.y.sum()} = {h.y.sum()/x.y.sum():.3f}, "
          f"O/E 이상 {h.y.sum()/h.p.sum():.3f} 미만 {l.y.sum()/l.p.sum():.3f} 전체 {x.y.sum()/x.p.sum():.3f}, RC 다가구·아파트 비중 {rc.mean():.3f}")

print("\n=== 4. 과산포를 반영한 검정력(대전 7점 이상 번진 화재: 연도별 11·25·16·10) ===")
yr = np.array([11, 25, 16, 10]); mu = yr.mean(); var = yr.var(ddof=1)
chi = ((yr - mu) ** 2).sum() / mu
print(f"평균 {mu}, 분산 {var:.1f}, 분산/평균 {var/mu:.2f}, 산포 χ² {chi:.2f} (df 3) p = {1-stats.chi2.cdf(chi, 3):.3f}")
fy = np.array([42, 60, 49, 32]); chi2f = ((fy - fy.mean()) ** 2).sum() / fy.mean()
print(f"7점 이상 화재 연도별 {fy.tolist()}: 산포 χ² {chi2f:.2f} p = {1-stats.chi2.cdf(chi2f, 3):.3f}")
ey = np.array([17.12, 24.79, 20.44, 13.09]); sc = yr.sum() / ey.sum(); ex = ey * sc
chi3 = ((yr - ex) ** 2 / ex).sum()
print(f"화재 수·구성(기대) 반영 뒤 χ² {chi3:.2f} (df 3) p = {1-stats.chi2.cdf(chi3, 3):.3f}")
def nb_cdf(x, mean, phi):
    if phi <= 1: return stats.poisson.cdf(x, mean)
    r = mean / (phi - 1); p = 1 / phi
    return stats.nbinom.cdf(x, r, p)
for T, c in [(1, 8), (2, 21)]:
    for phi in [1.0, 1.5, 2.0, 3.0]:
        # 해마다 독립이면 T년 합의 분산/평균도 phi
        fp = nb_cdf(c, 15.5 * T, phi); pw = nb_cdf(c, 7.75 * T, phi)
        print(f"대전 {T}년 (c={c}), φ={phi}: 위양성(효과 없음에도 '확인') {fp:.3f}, 검정력 {pw:.3f}")
