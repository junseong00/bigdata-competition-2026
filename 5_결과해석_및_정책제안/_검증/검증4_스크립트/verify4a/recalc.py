# 검증 4a: V2_M1_범주조합별_예측확률.csv 에서 대전·유성구 집계를 독립 재계산한다.
# (대전_집계.py 와 그 출력은 보지 않고 작성)
import os, sys, json, math
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/home/junseong/work/빅데이터_경진대회/경진대회_메인/4_머신러닝"
OUT = os.path.dirname(os.path.abspath(__file__))
V2 = pd.read_csv(f"{BASE}/결과_표/V2_M1_범주조합별_예측확률.csv", encoding="utf-8-sig")

P = "예측확률_최종M1(2023 보정)"
cols = {
    "dj_n": "대전 2021–24 건수", "dj_o": "대전 2021–24 번진 건수",
    "ys_n": "유성구 2021–24 건수", "ys_o": "유성구 2021–24 번진 건수",
}
df = V2.copy()
df["dj_n"] = df[cols["dj_n"]]; df["dj_o"] = df[cols["dj_o"]]
df["ys_n"] = df[cols["ys_n"]]; df["ys_o"] = df[cols["ys_o"]]
df["ot_n"] = df["dj_n"] - df["ys_n"]; df["ot_o"] = df["dj_o"] - df["ys_o"]
assert (df["ot_n"] >= 0).all() and (df["ot_o"] >= 0).all()
df["p"] = df[P]
for k in ["dj", "ys", "ot"]:
    df[f"{k}_e"] = df[f"{k}_n"] * df["p"]
df["score"] = df["점수표 총점"]

def pois_ci(o, alpha=0.05):
    lo = 0.0 if o == 0 else stats.chi2.ppf(alpha / 2, 2 * o) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * o + 2) / 2
    return lo, hi

def cp_ci(x, n, alpha=0.05):
    lo = 0.0 if x == 0 else stats.beta.ppf(alpha / 2, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - alpha / 2, x + 1, n - x)
    return lo, hi

def summ(sub, k):
    n = int(sub[f"{k}_n"].sum()); o = int(sub[f"{k}_o"].sum()); e = float(sub[f"{k}_e"].sum())
    lo, hi = pois_ci(o)
    return dict(n=n, o=o, rate=o / n if n else np.nan, e=e, mean_p=e / n if n else np.nan,
                oe=o / e if e else np.nan, oe_lo=lo / e if e else np.nan, oe_hi=hi / e if e else np.nan)

rows = []
names = {"dj": "대전", "ys": "유성구", "ot": "대전(유성구 외)"}
print("=== 1. 지역 합계 ===")
for k in ["dj", "ys", "ot"]:
    s = summ(df, k)
    rows.append(dict(묶음="전체", 지역=names[k], **s))
    print(names[k], s)

print("\n=== 2. 점수표 7점 이상/미만 ===")
for lab, m in [("7점 이상", df["score"] >= 7), ("7점 미만", df["score"] < 7)]:
    for k in ["dj", "ys", "ot"]:
        s = summ(df[m], k)
        rows.append(dict(묶음=lab, 지역=names[k], **s))
        print(lab, names[k], s)
pd.DataFrame(rows).to_csv(f"{OUT}/r1_지역_점수묶음.csv", index=False, encoding="utf-8-sig")

# 등급별(참고)
print("\n=== 2b. 점수표 등급별(참고) ===")
for g in ["낮음", "보통", "높음", "매우 높음"]:
    m = df["점수표 등급"] == g
    for k in ["dj", "ys"]:
        s = summ(df[m], k)
        print(g, names[k], {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in s.items()})
# 점수-등급 대응 확인
print(df.groupby("점수표 총점")["점수표 등급"].unique())

print("\n=== 3. 번진 화재 중 7점 이상 비중(정확 이항) ===")
for k in ["dj", "ys", "ot"]:
    x = int(df.loc[df["score"] >= 7, f"{k}_o"].sum()); n = int(df[f"{k}_o"].sum())
    lo, hi = cp_ci(x, n)
    xf = int(df.loc[df["score"] >= 7, f"{k}_n"].sum()); nf = int(df[f"{k}_n"].sum())
    lof, hif = cp_ci(xf, nf)
    xe = float(df.loc[df["score"] >= 7, f"{k}_e"].sum()); ne = float(df[f"{k}_e"].sum())
    print(f"{names[k]}: 번진 {x}/{n} = {x/n:.4f} ({lo:.4f}~{hi:.4f}); 화재 {xf}/{nf} = {xf/nf:.4f} ({lof:.4f}~{hif:.4f}); 기대 {xe:.2f}/{ne:.2f} = {xe/ne:.4f}")

print("\n=== 4. 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중 ===")
rc = df["구조군"] == "철근콘크리트계"
m_dg = rc & (df["층수3"] == "2~5층") & (df["주거유형"] == "다가구·다중")
m_ap = rc & (df["층수3"] == "6층 이상") & (df["주거유형"] == "아파트")
for k in ["dj", "ys", "ot"]:
    nn = df[f"{k}_n"].sum()
    a = df.loc[m_dg, f"{k}_n"].sum(); b = df.loc[m_ap, f"{k}_n"].sum()
    print(f"{names[k]}: 다가구 {a} ({a/nn:.4f}), 아파트 {b} ({b/nn:.4f}), 합 {a+b} ({(a+b)/nn:.4f}) / {nn}")
    oa = df.loc[m_dg, f"{k}_o"].sum(); ob = df.loc[m_ap, f"{k}_o"].sum(); no = df[f"{k}_o"].sum()
    ea = df.loc[m_dg, f"{k}_e"].sum(); eb = df.loc[m_ap, f"{k}_e"].sum(); ne = df[f"{k}_e"].sum()
    print(f"   번진: 다가구 {oa}, 아파트 {ob}, 합 {oa+ob} ({(oa+ob)/no:.4f}) / {no};  기대: 다가구 {ea:.2f}, 아파트 {eb:.2f}, 합 {ea+eb:.2f} ({(ea+eb)/ne:.4f}) / {ne:.2f}")
# 철근콘크리트 전체·아파트 전체 등 다른 정의도(참고)
for k in ["dj", "ys"]:
    nn = df[f"{k}_n"].sum()
    print(f"  [참고]{names[k]} 철근콘크리트 전체 {df.loc[rc, f'{k}_n'].sum()/nn:.4f}, 아파트 전체 {df.loc[df['주거유형']=='아파트', f'{k}_n'].sum()/nn:.4f}, 다가구 전체 {df.loc[df['주거유형']=='다가구·다중', f'{k}_n'].sum()/nn:.4f}")

print("\n=== 5. 칸(구조 × 층수3 × 주거유형) ===")
g = df.groupby(["구조군", "층수3", "주거유형"], as_index=False).agg(
    dj_n=("dj_n", "sum"), dj_o=("dj_o", "sum"), dj_e=("dj_e", "sum"),
    ys_n=("ys_n", "sum"), ys_o=("ys_o", "sum"), ys_e=("ys_e", "sum"),
    ot_n=("ot_n", "sum"), ot_o=("ot_o", "sum"), ot_e=("ot_e", "sum"),
    score=("score", "first"), score_n=("score", "nunique"))
assert (g["score_n"] == 1).all()
for k in ["dj", "ys", "ot"]:
    g[f"{k}_meanp"] = g[f"{k}_e"] / g[f"{k}_n"]
    g[f"{k}_rate"] = g[f"{k}_o"] / g[f"{k}_n"]
print("전체 칸 수", len(g), "대전 화재 있는 칸", int((g.dj_n > 0).sum()), "유성구 화재 있는 칸", int((g.ys_n > 0).sum()),
      "대전(유성구 외) 화재 있는 칸", int((g.ot_n > 0).sum()))
g.to_csv(f"{OUT}/r2_칸별.csv", index=False, encoding="utf-8-sig")

gd = g[g.dj_n > 0].copy()
gd["E_rank"] = gd["dj_e"].rank(ascending=False, method="min").astype(int)
gd["P_rank_all"] = gd["dj_meanp"].rank(ascending=False, method="min").astype(int)
gd5 = gd[gd.dj_n >= 5].copy()
gd5["P_rank_5"] = gd5["dj_meanp"].rank(ascending=False, method="min").astype(int)
gd = gd.merge(gd5[["구조군", "층수3", "주거유형", "P_rank_5"]], how="left")
print("화재 5건 이상 칸 수(대전):", len(gd5))
top6 = gd.sort_values("dj_e", ascending=False).head(6)
top3_overlap = gd[gd.dj_n >= 5].sort_values("dj_meanp", ascending=False).head(3)   # 주석 문구 그대로(겹침 허용) → 8행
print("주석 문구 그대로 고르면 행 수:", len(pd.concat([top6, top3_overlap]).drop_duplicates(["구조군", "층수3", "주거유형"])))
k3 = ["구조군", "층수3", "주거유형"]
rest = gd[(gd.dj_n >= 5) & ~gd.set_index(k3).index.isin(top6.set_index(k3).index)]
top3 = rest.sort_values("dj_meanp", ascending=False).head(3)                         # 작성 메모 규칙(앞 6칸 제외) → 9행
sel = pd.concat([top6, top3])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
show = ["구조군", "층수3", "주거유형", "score", "dj_n", "dj_o", "dj_rate", "dj_e", "dj_meanp", "E_rank", "P_rank_all", "P_rank_5",
        "ys_n", "ys_o", "ys_e", "ys_meanp"]
print("--- 대전 기대 확대 상위 10칸 ---")
print(gd.sort_values("dj_e", ascending=False).head(10)[show].to_string())
print("--- 화재 5건 이상 칸 중 건당 위험 상위 6칸 ---")
print(gd[gd.dj_n >= 5].sort_values("dj_meanp", ascending=False).head(6)[show].to_string())
print("--- 표 3 선택(상위 6 + 5건 이상 건당 위험 상위 3) ---")
print(sel[show].to_string())
sel[show].to_csv(f"{OUT}/r3_표3_선택.csv", index=False, encoding="utf-8-sig")
gd.sort_values("dj_e", ascending=False)[show].to_csv(f"{OUT}/r2b_대전칸_순위.csv", index=False, encoding="utf-8-sig")

# 선택 칸들의 합
print("선택 칸 합: 화재", sel.dj_n.sum(), "/", df.dj_n.sum(), f"({sel.dj_n.sum()/df.dj_n.sum():.4f})",
      "번진", sel.dj_o.sum(), "/", df.dj_o.sum(), f"({sel.dj_o.sum()/df.dj_o.sum():.4f})",
      "기대", round(sel.dj_e.sum(), 2), "/", round(df.dj_e.sum(), 2), f"({sel.dj_e.sum()/df.dj_e.sum():.4f})")
print("상위6 합: 화재", top6.dj_n.sum(), f"({top6.dj_n.sum()/df.dj_n.sum():.4f})", "번진", top6.dj_o.sum(), f"({top6.dj_o.sum()/df.dj_o.sum():.4f})",
      "기대", round(top6.dj_e.sum(), 2), f"({top6.dj_e.sum()/df.dj_e.sum():.4f})")
