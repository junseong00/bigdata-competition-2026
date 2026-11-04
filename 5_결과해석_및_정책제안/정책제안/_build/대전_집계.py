# -*- coding: utf-8 -*-
"""대전·유성구 유형별 집계 (평가제안서 v3의 '대전 근거 + 유성구 시범'용, 2026-11-04 메인 세션).

입력은 4단계 화면용 자료 V2(독립 검증 완료)뿐이다. 새 모형은 없다.
- V2의 한 행 = 주거유형 × 층수 9구간 × 구조군 × 지하층 조합. M1 입력이 이 네 변수뿐이라
  화재 한 건의 예측 확률은 조합으로 정해진다. 그래서 칸의 기대 확대 건수 E = Σ(조합 화재 수 × 조합 예측 확률)이다
  (4단계 V4가 화재마다 더한 값과 같은 정의).
- 확률: 최종 M1(로지스틱, 2021–22 학습, 대전 제외), 2023 검증 연도 Platt 보정.
- 대전 자료는 모형 적합(학습·튜닝·보정)에 쓰지 않은 외부 자료다(범주 설계는 3단계에서 대전 포함 자료로 정함).
- 점수표 7점 이상 = 점수표 등급 '높음'(7~10점)·'매우 높음'(11점 이상).
- 검정력: 5단계 정책 문서(새계산_유성구.py 8절)와 같은 방식. 기준 연 건수를 고정값으로 보고, 절반으로 줄 때
  정확 포아송 단측 검정(α 0.05)으로 감소를 확인할 확률(가정에 따른 계산).

실행(이 폴더에서): PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python -B 대전_집계.py
출력: 대전_집계_결과.csv(요약 지표), 대전_유성구_칸별.csv(구조 × 층수3 × 주거유형 칸)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2, poisson

HERE = Path(__file__).resolve().parent
T4 = HERE.parents[2] / "4_머신러닝" / "결과_표"
SRC = T4 / "V2_M1_범주조합별_예측확률.csv"
P = "예측확률_최종M1(2023 보정)"
N_DJ, O_DJ = "대전 2021–24 건수", "대전 2021–24 번진 건수"
N_YU, O_YU = "유성구 2021–24 건수", "유성구 2021–24 번진 건수"

d = pd.read_csv(SRC)
d["N_외"] = d[N_DJ] - d[N_YU]
d["O_외"] = d[O_DJ] - d[O_YU]
hi7 = d["점수표 총점"] >= 7
rows = []


def add(name, value, definition):
    rows.append({"항목": name, "값": value, "정의·조건": definition, "출처": "4단계 V2_M1_범주조합별_예측확률.csv"})


def exact_prop_ci(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def exact_poisson_ci(o):
    lo = chi2.ppf(0.025, 2 * o) / 2 if o > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (o + 1)) / 2
    return lo, hi


def power_half(lam0, yrs, alpha=0.05):
    mu0 = lam0 * yrs
    c = -1
    while poisson.cdf(c + 1, mu0) <= alpha:
        c += 1
    return float(poisson.cdf(c, mu0 / 2)) if c >= 0 else 0.0


for reg, nc, oc in [("대전", N_DJ, O_DJ), ("대전(유성구 외)", "N_외", "O_외"), ("유성구", N_YU, O_YU)]:
    n, o = int(d[nc].sum()), int(d[oc].sum())
    E = float((d[nc] * d[P]).sum())
    add(f"{reg} 화재 수", n, "2021–2024 주거화재(D1: 지역·층수 앎)")
    add(f"{reg} 번진 화재 수", o, "연소확대범위가 '발화지점만 연소'가 아님")
    add(f"{reg} 기대 확대 건수(전국 M1)", round(E, 1), "Σ 조합 화재 수 × 예측 확률(모형 계산값)")
    lo, hi = exact_poisson_ci(o)
    add(f"{reg} 관측/기대", round(o / E, 3), f"정확 포아송 95% {lo / E:.2f}~{hi / E:.2f} (기대 고정)")
    for gname, m in [("7점 이상", hi7.values), ("7점 미만", (~hi7).values)]:
        ng, og = int(d.loc[m, nc].sum()), int(d.loc[m, oc].sum())
        Eg = float((d.loc[m, nc] * d.loc[m, P]).sum())
        add(f"{reg} {gname} 화재 수", ng, f"점수표 총점 {gname}; 전체 화재 중 비중 {ng / n:.1%}")
        add(f"{reg} {gname} 번진 화재 수", og, f"관측 확대율 {og / ng:.1%}")
        if gname == "7점 이상":
            lo, hi = exact_prop_ci(og, o)
            add(f"{reg} 번진 화재 중 7점 이상 유형 비중", round(og / o, 3), f"{og}/{o}, 정확 이항 95% {lo:.1%}~{hi:.1%}")
        lo, hi = exact_poisson_ci(og)
        add(f"{reg} {gname} 관측/기대", round(og / Eg, 2), f"기대 {Eg:.1f}, 정확 포아송 95% {lo / Eg:.2f}~{hi / Eg:.2f}")
    # 철근콘크리트 공동주택 두 칸(2~5층 다가구·다중, 6층 이상 아파트)의 화재 비중
    big = ((d["구조군"] == "철근콘크리트계") & (((d["층수3"] == "2~5층") & (d["주거유형"] == "다가구·다중"))
                                                | ((d["층수3"] == "6층 이상") & (d["주거유형"] == "아파트")))).values
    add(f"{reg} 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중", round(d.loc[big, nc].sum() / n, 3),
        f"{int(d.loc[big, nc].sum())}/{n}")

# 검정력: 7점 이상 유형의 번진 화재가 절반으로 줄 때
for reg, oc in [("대전", O_DJ), ("유성구", O_YU)]:
    lam0 = d.loc[hi7.values, oc].sum() / 4
    add(f"{reg} 7점 이상 번진 화재 연 건수", round(lam0, 2), "2021–2024 4년 합 ÷ 4")
    for y in (1, 2, 3, 5):
        add(f"{reg} 검정력 {y}년", round(power_half(lam0, y), 2),
            f"가정: 기준 연 {lam0:.2f}건 고정, 절반 감소, 정확 포아송 단측 α 0.05")

out = pd.DataFrame(rows)
out.to_csv(HERE / "대전_집계_결과.csv", index=False, encoding="utf-8-sig")

# 칸별(구조 × 층수3 × 주거유형): 대전·유성구 화재와 번진 수, 대전 기준 건당 위험·기대 건수
d["E_dj"] = d[N_DJ] * d[P]
d["E_yu"] = d[N_YU] * d[P]
g = (d.groupby(["구조군", "층수3", "주거유형"])
       .agg(대전_화재=(N_DJ, "sum"), 대전_번진=(O_DJ, "sum"), 대전_E=("E_dj", "sum"),
            유성구_화재=(N_YU, "sum"), 유성구_번진=(O_YU, "sum"), 유성구_E=("E_yu", "sum"),
            점수표_총점=("점수표 총점", "first"))
       .reset_index())
g = g[g["대전_화재"] > 0].copy()
g["대전_건당위험(평균 예측)"] = g["대전_E"] / g["대전_화재"]
g["대전_부담순위(E)"] = g["대전_E"].rank(ascending=False, method="min").astype(int)
g["대전_건당위험순위"] = g["대전_건당위험(평균 예측)"].rank(ascending=False, method="min").astype(int)
g = g.sort_values("대전_E", ascending=False)
g.to_csv(HERE / "대전_유성구_칸별.csv", index=False, encoding="utf-8-sig")

print(out.to_string(index=False))
print()
print(g.head(12).round(3).to_string(index=False))
# 점검: 4단계 값과 같은지(대전 1,142건·번진 155건·O/E 0.828, 유성구 242·22·0.621, 유성구 7점 이상 25건·번진 11건)
chk = {r["항목"]: r["값"] for r in rows}
assert chk["대전 화재 수"] == 1142 and chk["대전 번진 화재 수"] == 155 and abs(chk["대전 관측/기대"] - 0.828) < 0.001
assert chk["유성구 화재 수"] == 242 and chk["유성구 번진 화재 수"] == 22 and abs(chk["유성구 관측/기대"] - 0.621) < 0.001
assert chk["유성구 7점 이상 화재 수"] == 25 and chk["유성구 7점 이상 번진 화재 수"] == 11
print("\n점검 통과: 4단계 대전·유성구 합계와 같음")
