# 검증 4a 4부: 1단계 분석용 자료(행 단위)에서 대전·유성구 칸별 건수와 기대 확대 건수를 V3 계수식으로 직접 다시 계산
# (V2 조합표를 거치지 않는 독립 경로)
import os, json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/home/junseong/work/빅데이터_경진대회/경진대회_메인"
OUT = os.path.dirname(os.path.abspath(__file__))
cols = ["조사서번호", "화재연도", "지역정보_있음", "대전여부", "유성구여부", "지상층수", "지하층수", "구조군", "장소_소", "확대여부", "결합방식", "동일내용_다른조사서"]
d = pd.read_parquet(f"{ROOT}/1_데이터_전처리/결과_데이터/분석용_주거화재_2021_2025.parquet", columns=cols)
d = d[(d["화재연도"] <= 2024) & (d["대전여부"] == True)].copy()
print("대전 행", len(d), "유성구", int((d["유성구여부"] == True).sum()))

TYPE = {"아파트": "아파트", "주상복합아파트": "아파트",
        "연립주택": "연립·다세대", "다세대주택": "연립·다세대", "기타 공동주택": "연립·다세대",
        "다가구주택": "다가구·다중", "다중주택": "다가구·다중",
        "단독주택": "단독", "기타 단독주택": "단독",
        "상가주택(주택부분에서 화재가 발생한 경우에만 해당)": "상가주택",
        "기타 주택": "기타", "비닐하우스": "기타", "컨테이너(주거용)": "기타", "기숙사": "기타"}
d["주거유형"] = d["장소_소"].map(TYPE)
assert d["주거유형"].notna().all()
f = d["지상층수"].astype(int)
d["층수9"] = np.select([f == 1, f == 2, f == 3, f == 4, f == 5, f <= 10, f <= 15, f <= 20],
                      ["1층", "2층", "3층", "4층", "5층", "6~10층", "11~15층", "16~20층"], "21층 이상")
d["층수3"] = np.select([f == 1, f <= 5], ["1층", "2~5층"], "6층 이상")
b = d["지하층수"]
d["지하층"] = np.where(b.isna(), "미상", np.where(b.fillna(0) >= 1, "있음", "없음"))

J = json.load(open(f"{ROOT}/4_머신러닝/설정/V3_M1_로지스틱계수.json", encoding="utf-8"))
z = (J["절편"] + d["주거유형"].map(J["계수"]["주거유형"]) + d["층수9"].map(J["계수"]["층수9"])
     + d["구조군"].map(J["계수"]["구조군"]) + d["지하층"].map(J["계수"]["지하층"]))
assert z.notna().all()
a, bb = J["확률보정(2023 검증 연도 Platt)"]["a"], J["확률보정(2023 검증 연도 Platt)"]["b"]
d["p"] = 1 / (1 + np.exp(-(a + bb * z)))
S = json.load(open(f"{ROOT}/4_머신러닝/설정/V1_M1점수표.json", encoding="utf-8"))
d["score"] = d["구조군"].map(S["점수"]["구조군"]) + d["층수3"].map(S["점수"]["층수3"]) + d["주거유형"].map(S["점수"]["주거유형"])
d["y"] = d["확대여부"].astype(int)
d["ys"] = d["유성구여부"] == True

def tot(x):
    o = int(x.y.sum()); e = float(x.p.sum()); n = len(x)
    lo = stats.chi2.ppf(0.025, 2 * o) / 2 / e; hi = stats.chi2.ppf(0.975, 2 * o + 2) / 2 / e
    return f"n={n}, O={o}, E={e:.4f}, O/E={o/e:.4f} ({lo:.4f}~{hi:.4f})"

for nm, m in [("대전", d.index == d.index), ("유성구", d.ys), ("대전(유성구 외)", ~d.ys)]:
    x = d[m]
    print(nm, "전체:", tot(x))
    print(nm, "7점 이상:", tot(x[x.score >= 7]))
    print(nm, "7점 미만:", tot(x[x.score < 7]))

# 연도별(대전, 7점 이상 번진 화재 연도별 건수: 검정력 가정 점검용)
print("\n연도별 대전 7점 이상: 화재/번진/기대")
for yv, x in d.groupby("화재연도"):
    h = x[x.score >= 7]
    print(int(yv), len(x), int(x.y.sum()), f"{x.p.sum():.2f}", "| 7점 이상", len(h), int(h.y.sum()), f"{h.p.sum():.2f}",
          "| 유성구 7점 이상 번진", int(h[h.ys].y.sum()))

# 칸별 비교: V2 기반 집계(r2_칸별.csv)와 대조
g = d.groupby(["구조군", "층수3", "주거유형"]).agg(dj_n=("y", "size"), dj_o=("y", "sum"), dj_e=("p", "sum")).reset_index()
gy = d[d.ys].groupby(["구조군", "층수3", "주거유형"]).agg(ys_n=("y", "size"), ys_o=("y", "sum"), ys_e=("p", "sum")).reset_index()
g = g.merge(gy, how="left").fillna({"ys_n": 0, "ys_o": 0, "ys_e": 0.0})
v = pd.read_csv(f"{OUT}/r2_칸별.csv", encoding="utf-8-sig")
v = v[v.dj_n > 0]
m = g.merge(v, on=["구조군", "층수3", "주거유형"], how="outer", suffixes=("_raw", "_v2"), indicator=True)
print("\n칸 대조:", m["_merge"].value_counts().to_dict(), "원자료 칸 수", len(g))
for c in ["dj_n", "dj_o", "dj_e", "ys_n", "ys_o", "ys_e"]:
    print(c, "최대 차이", float((m[f"{c}_raw"] - m[f"{c}_v2"]).abs().max()))

# 작은 반복 화재(순서보정·동일내용) 몫: 7점 이상 묶음
small = (d["결합방식"].astype(str).str.contains("순서보정")) | (d["동일내용_다른조사서"] == True)
print("\n대전 작은 반복 후보 행(순서보정 또는 동일내용):", int(small.sum()), "그중 번진", int(d.loc[small, "y"].sum()))
print("결합방식 값:", d["결합방식"].value_counts(dropna=False).to_dict())
