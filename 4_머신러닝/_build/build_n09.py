"""노트북 09: 대전 O/E의 지역 단위 불확실성 (팀원 비교 보완, 2026-11-04). 고정 모형을 그대로 쓰며 다시 학습하지 않는다.

v2(같은 날): 독립 검증(워크플로 1) 지적 반영 — 지역 사이 이질성 구간(⑥)과 보정 계수 불확실성(⑦, 참고) 추가,
⑤를 참고값으로 낮춤(재표집 10,000회), φ 용어를 '윈저화'로 바로잡음, 재현 확인 강화(T07b 구간·5단계 대전_집계).
"""
from nbhelp4 import build

cells = [
("md", r"""
# 09. 대전 O/E의 지역 단위 불확실성 (팀원 비교 보완, 2026-11-04)

- 노트북 07의 대전 외부 검증 O/E(대전 0.83, 95% CI 0.70~0.97; 유성구 0.62, 0.39~0.94)는 **기대값을 고정한 정확 포아송 구간**이다. 화재 하나하나의 우연 변동만 반영하고, 대전 5개 구 사이의 차이나 지역 사이 흩어짐은 반영하지 않는다.
- 팀원 보고서와의 비교(`docs/1-3단계_팀원비교_20261104.md`)에 따라 지역 단위 변동을 넣은 구간을 덧붙인다. 3단계 노트북 08(표 T35)과 같은 방법이며, 방법마다 답하는 질문이 다르다.

| 방법 | 반영하는 것 | 주의 |
|---|---|---|
| ① 정확 포아송(E 고정) | 화재 단위 우연 변동 | 노트북 07과 같은 구간(재현 확인) |
| ③ 대전 구 과산포(준포아송 t) | ① + 대전 안 구 사이 차이 | 자유도 = 구 수 − 1. 넓고 보수적이다 |
| ④ 전국 시군구 과산포(윈저화 φ) | ① + 시군구 크기 단위 과산포(곱셈형) | 모형 학습에 쓰지 않은 2023–2024년 전국(대전 제외) 행의 시군구별 O/E에서 z를 10·90 백분위수로 윈저화해 구한 φ(2단계 funnel plot 방식). 대전 합계에는 지역 변동을 적게 반영할 수 있다. ④b는 Pearson φ |
| ⑤ 대전 구 군집 재표집(참고) | ① + 대전 구 사이 차이 | 기대값 고정, 10,000회. 구가 5개뿐이라 과소 포괄(검증 모의실험 약 82%) — 참고값 |
| ⑥ 지역 사이 이질성(가법 τ²) | ① + 같은 수준의 다른 지역들 사이 흩어짐 | '다른 지역들에 견줘 특별히 낮은가'. 대전 전체는 대전 밖 16개 시도, 유성구는 대전 밖 시군구의 2023–2024년 log(O/E)로 Paule–Mandel τ²를 구해 (O/E)·exp(±1.96·√(1/O + τ²)). 대전 O/E의 신뢰구간이라기보다 같은 수준의 다른 지역 하나가 보일 수 있는 폭(예측구간)에 가깝다. 1을 포함하면 '다른 지역들과 구별되지 않는다'로 읽고, '대전에서 모형이 잘 보정됐다'로 읽지 않는다 |
| ⑦ ① + 보정 계수 불확실성(참고) | ① + Platt 보정 계수(2023년)의 시군구 군집 재표집 변동 | 기본 모형 계수(범주 사이 상대 위험)의 불확실성과 지역 이질성은 넣지 않았다(다시 학습해야 하므로). 그래서 기대값 불확실성의 **하한**으로 읽는다 |

- **고정 설정과 모형 파일의 SHA-256을 확인하고 읽으며, 다시 학습·튜닝하지 않는다.** ⑦에서도 저장된 Platt 계수는 바꾸지 않고, 재표집한 계수로 기대값이 얼마나 흔들리는지만 본다. 노트북 01~08과 그 결과 표는 바꾸지 않는다. 이 노트북의 표는 T09a·T09b다.
- 점수표(V1) 7점 이상·미만 묶음의 O/E(5단계 `대전_집계.py`: 0.82·0.83)에도 ①③④⑤⑦ 구간을 붙인다. 묶음은 지역이 아니므로 ⑥은 붙이지 않는다.
"""),
("code", r"""
import joblib
from scipy.stats import chi2, norm
from scipy.stats import t as tdist
sys.path.insert(0, str(BASE / "3_상관관계_및_통계_분석"))
import stat_tools as st3
cfg = mt.load_json(CFG / "최종설정_분할a.json")
assert mt.sha256_file(CFG / "최종설정_분할a.json") == (CFG / "최종설정_분할a.sha256").read_text().strip()
SEL = cfg["선택"]
M1SEL = SEL["D1/M1"]["선택"]
rec = cfg["모형"][M1SEL]
assert mt.sha256_file(ML_DIR / rec["파일"]) == rec["파일_SHA256"], "모형 파일 해시가 고정 설정과 다릅니다"
model = joblib.load(ML_DIR / rec["파일"])
def pred(d, a=rec["Platt_a"], b=rec["Platt_b"]):
    return mt.platt_apply(model.predict(d), a, b)
parts = mt.split_a(D1)
dj = parts["대전"].copy()
dj["p_raw"] = model.predict(dj)
dj["p"] = mt.platt_apply(dj["p_raw"], rec["Platt_a"], rec["Platt_b"])
V1 = mt.load_json(CFG / "V1_M1점수표.json")
pts = V1["점수"]
dj["점수"] = sum(dj[v].astype(object).map(pts[v]) for v in ["구조군", "층수3", "주거유형"])
assert dj["점수"].notna().all()
dj["구"] = dj["시군구"].astype(str)
print(f"정책용 M1: {M1SEL} | 대전 {len(dj):,}건(번진 {int(dj['확대'].sum())}), 구 {dj['구'].nunique()}개: {dj['구'].value_counts().to_dict()}")

def exact_ci(O, E):
    lo = chi2.ppf(0.025, 2 * O) / 2 / E if O > 0 else 0.0
    return lo, chi2.ppf(0.975, 2 * (O + 1)) / 2 / E

def phi_pearson(O_g, E_g):
    O_g, E_g = np.asarray(O_g, float), np.asarray(E_g, float)
    th = O_g.sum() / E_g.sum()
    return max(1.0, float((((O_g - th * E_g) ** 2) / (th * E_g)).sum()) / (len(O_g) - 1))

def phi_winsor(O_g, E_g, pct=10):
    # Spiegelhalter(2005): z를 pct·(100−pct) 백분위수로 윈저화(경계값으로 바꿈)한 뒤 z²의 평균
    O_g, E_g = np.asarray(O_g, float), np.asarray(E_g, float)
    th = O_g.sum() / E_g.sum()
    z = (O_g - th * E_g) / np.sqrt(th * E_g)
    lo, hi = np.percentile(z, [pct, 100 - pct])
    return max(1.0, float((np.clip(z, lo, hi) ** 2).mean()))

def qp_ci(O, E, phi, dof=None):
    if O == 0:
        return np.nan, np.nan
    q = tdist.ppf(0.975, dof) if dof else norm.ppf(0.975)
    se = np.sqrt(phi / O)
    return O / E * np.exp(-q * se), O / E * np.exp(q * se)

def add_ci(O, E, extra_var):
    if O == 0:
        return np.nan, np.nan
    se = np.sqrt(1.0 / O + extra_var)
    return O / E * np.exp(-norm.ppf(0.975) * se), O / E * np.exp(norm.ppf(0.975) * se)

def tau2_units(O_u, E_u):
    O_u, E_u = np.asarray(O_u, float), np.asarray(E_u, float)
    return st3.pm_tau2(np.log((O_u + 0.5) / (E_u + 0.5)), 1.0 / (O_u + 0.5))

# 전국 과산포·이질성: 2023(검증)·2024(시험) 전국 행(대전 제외)
nat = pd.concat([parts["검증"], parts["시험"]]).copy()
nat["p"] = pred(nat)
g = nat.groupby("시군구ID")[["확대", "p"]].sum()
s = nat.groupby(nat["시도"].astype(str))[["확대", "p"]].sum()
PHI_NAT, PHI_NAT_P = phi_winsor(g["확대"], g["p"]), phi_pearson(g["확대"], g["p"])
TAU_SGG, TAU_SIDO = tau2_units(g["확대"], g["p"]), tau2_units(s["확대"], s["p"])
print(f"전국(대전 제외) 2023–2024 {len(nat):,}건: 시군구 {len(g)}개, 시도 {len(s)}개 | O/E {g['확대'].sum() / g['p'].sum():.3f}")
print(f"과산포 φ 윈저화 {PHI_NAT:.3f}, Pearson {PHI_NAT_P:.3f} | τ² 시군구 {TAU_SGG[0]:.4f}(exp μ {np.exp(TAU_SGG[1]):.3f}), 시도 {TAU_SIDO[0]:.4f}(exp μ {np.exp(TAU_SIDO[1]):.3f})")
"""),
("code", r"""
# ⑦ 보정 계수(Platt) 불확실성: 2023년 전국 행의 시군구를 복원 추출해 Platt 계수를 다시 맞추고, 대전 기대값이 얼마나 흔들리는지 본다(참고)
val = parts["검증"].copy()
val["p_raw"] = model.predict(val)
a0, b0 = mt.platt_fit(val["확대"].to_numpy(), val["p_raw"].to_numpy())
assert abs(a0 - rec["Platt_a"]) < 1e-6 and abs(b0 - rec["Platt_b"]) < 1e-6, "저장된 Platt 계수를 재현하지 못했습니다"
print(f"저장된 Platt 계수 재현: a = {a0:.6f}, b = {b0:.6f}")
GROUPS = {"대전 전체": dj, "유성구": dj[dj["유성구여부"]], "대전(유성구 외)": dj[~dj["유성구여부"]],
          "대전 7점 이상": dj[dj["점수"] >= 7], "대전 7점 미만": dj[dj["점수"] < 7]}
cid, _ = pd.factorize(val["시군구ID"])
idx_by = [np.flatnonzero(cid == c) for c in range(cid.max() + 1)]
yv, pv = val["확대"].to_numpy(float), val["p_raw"].to_numpy(float)
rng = np.random.default_rng(20261104)
logE = {k: [] for k in GROUPS}
for _ in range(1000):
    pick = rng.integers(0, len(idx_by), len(idx_by))
    ii = np.concatenate([idx_by[c] for c in pick])
    a_b, b_b = mt.platt_fit(yv[ii], pv[ii])
    for k, d in GROUPS.items():
        logE[k].append(np.log(mt.platt_apply(d["p_raw"].to_numpy(), a_b, b_b).sum()))
VAR_LOGE = {k: float(np.var(v, ddof=1)) for k, v in logE.items()}
print("보정 계수 재표집(1,000회)으로 본 log E의 표준편차:", {k: round(np.sqrt(v), 4) for k, v in VAR_LOGE.items()})
"""),
("code", r"""
t07b = pd.read_csv(TAB / "T07b_대전_OE.csv", encoding="utf-8-sig")
t07b = t07b[(t07b["확률"] == "2023 보정") & (t07b["모형"] == "M1·로지스틱(탄력망)")].set_index("구분")
agg5 = pd.read_csv(BASE / "5_결과해석_및_정책제안" / "정책제안" / "_build" / "대전_집계_결과.csv", encoding="utf-8-sig").set_index("항목")["값"]
SEEDS = (20261104, 20261105)
rows, n_chk = [], 0
for name, d in GROUPS.items():
    O, E = int(d["확대"].sum()), float(d["p"].sum())
    lo, hi = exact_ci(O, E)
    if name in t07b.index:                      # 노트북 07(T07b) 재현: O/E와 정확 구간
        r7 = t07b.loc[name]
        assert abs(O / E - r7["O/E"]) < 1e-9 and abs(lo - r7["하한"]) < 1e-9 and abs(hi - r7["상한"]) < 1e-9, f"노트북 07의 {name} 값을 재현하지 못했습니다"
        n_chk += 1
    if name.startswith("대전 7점"):             # 5단계 대전_집계 재현(소수 둘째 자리)
        key = name.replace("대전 7점", "대전 7점") + " 관측/기대"
        assert abs(round(O / E, 2) - float(agg5[key])) < 1e-9, f"5단계 {key}를 재현하지 못했습니다"
        n_chk += 1
    base = {"구분": name, "화재": len(d), "O": O, "E": E, "O/E": O / E}
    rows.append({**base, "방법": "① 정확 포아송(E 고정)", "하한": lo, "상한": hi})
    gg = d.groupby("구")[["확대", "p"]].sum()
    if len(gg) >= 2:
        ph = phi_pearson(gg["확대"], gg["p"])
        lo, hi = qp_ci(O, E, ph, len(gg) - 1)
        rows.append({**base, "방법": "③ 대전 구 과산포(t)", "하한": lo, "상한": hi, "과산포 φ": ph, "구 수": len(gg)})
    lo, hi = qp_ci(O, E, PHI_NAT)
    rows.append({**base, "방법": "④ 전국 시군구 과산포(윈저화 φ)", "하한": lo, "상한": hi, "과산포 φ": PHI_NAT})
    lo, hi = qp_ci(O, E, PHI_NAT_P)
    rows.append({**base, "방법": "④b 전국 시군구 과산포(Pearson φ)", "하한": lo, "상한": hi, "과산포 φ": PHI_NAT_P})
    if len(gg) >= 2:
        Og, Eg = gg["확대"].to_numpy(float), gg["p"].to_numpy(float)
        res_s = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            k = np.array([np.bincount(rng.integers(0, len(gg), len(gg)), minlength=len(gg)) for _ in range(10000)], float)
            res_s.append(np.percentile((k @ Og) / (k @ Eg), [2.5, 97.5]))
        rows.append({**base, "방법": "⑤ 대전 구 군집 재표집(참고)", "하한": res_s[0][0], "상한": res_s[0][1], "다른 시드 하한": res_s[1][0], "다른 시드 상한": res_s[1][1],
                     "구 수": len(gg), "비고": "구 수가 적어 과소 포괄 가능(참고)"})
    if name in ("대전 전체", "유성구"):
        t2 = TAU_SIDO[0] if name == "대전 전체" else TAU_SGG[0]
        lo, hi = add_ci(O, E, t2)
        rows.append({**base, "방법": "⑥ 지역 사이 이질성(가법 τ²)", "하한": lo, "상한": hi, "τ²": t2, "τ² 단위": "시도(대전 밖 16)" if name == "대전 전체" else "시군구(대전 밖)"})
    lo, hi = add_ci(O, E, VAR_LOGE[name])
    rows.append({**base, "방법": "⑦ ① + 보정 계수 불확실성(참고)", "하한": lo, "상한": hi, "log E 분산": VAR_LOGE[name]})
assert n_chk == 5, f"재현 확인 수가 5가 아닙니다: {n_chk}"
T09a = pd.DataFrame(rows)
T09a["1 포함"] = (T09a["하한"] <= 1) & (T09a["상한"] >= 1)
T09a["경계"] = np.where((T09a["상한"] - 1).abs() < 0.01, "상한이 1에 붙음(경계)", "")
save_table(T09a, "T09a_대전_OE_구단위구간.csv")
print(f"재현 확인 {n_chk}개 통과: 노트북 07(T07b)의 대전 전체·유성구·대전(유성구 외) O/E와 정확 구간, 5단계 대전_집계의 7점 이상·미만 O/E")
v = T09a.assign(구간=[f"{a:.2f}~{b:.2f}" for a, b in zip(T09a["하한"], T09a["상한"])])
display(v.pivot_table(index=["구분", "O", "O/E"], columns="방법", values="구간", aggfunc="first", sort=False).round(3))
"""),
("code", r"""
# 구별 O/E(전국 M1 기대값)와 7점 이상 ÷ 7점 미만 O/E 비
gu = dj.groupby("구").agg(화재=("확대", "size"), O=("확대", "sum"), E=("p", "sum"))
gu["O/E"] = gu["O"] / gu["E"]
for lab, m in [("7점 이상", dj["점수"] >= 7), ("7점 미만", dj["점수"] < 7)]:
    t = dj[m].groupby("구").agg(O=("확대", "sum"), E=("p", "sum"))
    gu[f"{lab} 화재"] = dj[m].groupby("구").size()
    gu[f"{lab} O/E"] = t["O"] / t["E"]
gu["7점 이상 ÷ 미만"] = gu["7점 이상 O/E"] / gu["7점 미만 O/E"]
hi_, lo_ = dj[dj["점수"] >= 7], dj[dj["점수"] < 7]
ratio = (hi_["확대"].sum() / hi_["p"].sum()) / (lo_["확대"].sum() / lo_["p"].sum())
H = hi_.groupby("구")[["확대", "p"]].sum().reindex(gu.index).fillna(0.0)
L = lo_.groupby("구")[["확대", "p"]].sum().reindex(gu.index).fillna(0.0)
rng = np.random.default_rng(20261104)
k = np.array([np.bincount(rng.integers(0, len(gu), len(gu)), minlength=len(gu)) for _ in range(10000)], float)
rb = ((k @ H["확대"].to_numpy()) / (k @ H["p"].to_numpy())) / ((k @ L["확대"].to_numpy()) / (k @ L["p"].to_numpy()))
T09b = gu.reset_index()
save_table(T09b, "T09b_대전_구별_OE.csv")
display(T09b.round(3))
print(f"7점 이상 O/E ÷ 7점 미만 O/E = {ratio:.3f} (대전 구 군집 재표집 95% {np.nanpercentile(rb, 2.5):.2f}~{np.nanpercentile(rb, 97.5):.2f}, 구가 5개라 거친 참고값)")
"""),
("md", r"""
## 요약

SUMMARY_09
"""),
]

if __name__ == "__main__":
    import sys
    summary = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else "(실행 결과를 확인한 뒤 작성한다.)"
    cells[:] = [(k, c.replace("SUMMARY_09", summary.strip())) for k, c in cells]
    print(build(cells, "09_대전_구단위_불확실성.ipynb"))
