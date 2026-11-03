"""노트북 07: 대전 외부 검증과 유성구 유형별 기대 확대 건수·점검 우선순위표."""
from nbhelp4 import build

cells = [
("md", r"""
# 07. 대전 적용: 외부 검증과 유성구 유형별 점검 우선순위

- 분할 (a)의 고정 모형(2021–22, **대전을 뺀 전국**으로 학습)을 대전 2021–2024년 화재에 적용한다. 대전 자료는 모형 적합(학습·튜닝·보정)에 쓰지 않았다(특성·범주 설계는 대전을 포함한 3단계 분석에서 정했다).
  - 판별력(AP·ROC-AUC·상위 k% 포착), 보정(O/E, 보정 절편·기울기), 연도·구별 O/E를 본다.
  - 구간: 대전은 구가 5개뿐이라 군집 부트스트랩이 불안정해 **행 부트스트랩** 2,000회를 쓴다. O/E는 정확 포아송 구간도 함께 적는다(기대값 고정).
- 유성구 우선순위표: 유성구 화재 기록(2021–2024)의 건물 유형(구조군 × 층수 3구간 × 주거유형)마다 **화재 건수 × 전국 M1 예측 확대 확률**을 더해 기대 확대 건수를 구한다.
  - 이것은 실제 건물 목록이 아니라 **유형 단위** 우선순위다. 분모가 화재 건수이므로 '그 유형의 건물이 많고 화재가 잦을수록, 그리고 번질 위험이 클수록' 위에 온다.
  - 유성구 화재는 242건(번진 22건)으로 적어, 칸별 관측 건수는 거의 정보가 없다. 순위의 흔들림은 칸별 화재 건수를 포아송으로 다시 뽑아 본다.
  - 3단계에서 대전·유성구는 '확대로 기록된 비율'이 전국 기대보다 낮았다(O/E 0.81, 유성구 0.61). 기록 관행 차이를 배제할 수 없으므로, 기대 확대 건수는 전국 기준과 대전 보정(참고) 두 가지로 적는다. **대전 보정은 유성구 관측을 포함한 대전 자료로 맞춘 표본 안 값**이다.
  - 작은 반복 화재(순서보정·동일내용, 2024년 원천 차이로 많음)는 칸별로 따로 세고, 그 행을 뺀 기대 확대 건수를 참고 열로 둔다.
"""),
("code", r"""
import joblib
from scipy.stats import chi2
cfg = mt.load_json(CFG / "최종설정_분할a.json")
assert mt.sha256_file(CFG / "최종설정_분할a.json") == (CFG / "최종설정_분할a.sha256").read_text().strip()
models = {k: joblib.load(ML_DIR / r["파일"]) for k, r in cfg["모형"].items()}
for k, r in cfg["모형"].items():
    assert mt.sha256_file(ML_DIR / r["파일"]) == r["파일_SHA256"]
SEL = cfg["선택"]
parts = {s: mt.split_a(d) for s, d in {"D1": D1, "D_main": D_main}.items()}
def label(key):
    s, fs, a = key.split("/")
    return f"{fs}·{mt.ALGO_NAME[a]}"
def pred(k, d, calibrated=True):
    p = models[k].predict(d)
    return mt.platt_apply(p, cfg["모형"][k]["Platt_a"], cfg["모형"][k]["Platt_b"]) if calibrated else p
M1SEL, M1B, M2SEL = SEL["D1/M1"]["선택"], SEL["D1/M1"]["최종부스팅"], SEL["D_main/M2"]["선택"]
dj, djm = parts["D1"]["대전"], parts["D_main"]["대전"]
print(f"대전 D1 {len(dj):,}건(번진 {int(dj['확대'].sum())}) | D_main {len(djm):,}건(번진 {int(djm['확대'].sum())}) | 유성구 D1 {int(dj['유성구여부'].sum())}건(번진 {int(dj.loc[dj['유성구여부'], '확대'].sum())})")
print("정책용 M1 선택:", label(M1SEL), "| 최종 부스팅:", label(M1B), "| M2 선택:", label(M2SEL))
"""),
("code", r"""
# 1. 대전 판별력·보정 (2023 Platt 보정 확률, 행 부트스트랩 2,000회)
res = []
for s, d, keys, pairs in [("D1", dj, ["D1/M0/m0", "D1/M1/logit", "D1/M1/lgbm", M1B, "D1/M1/ebm"],
                           [("D1/M1/logit", "D1/M0/m0"), (M1B, "D1/M0/m0"), (M1B, "D1/M1/logit")]),
                          ("D_main", djm, ["D_main/M0/m0", "D_main/M1/logit", "D_main/M2/logit", "D_main/M2/lgbm", SEL["D_main/M2"]["최종부스팅"]],
                           [("D_main/M2/logit", "D_main/M1/logit"), ("D_main/M1/logit", "D_main/M0/m0")])]:
    keys = list(dict.fromkeys(keys))
    P = {k: pred(k, d) for k in keys}
    tab, dif = mt.bootstrap(d["확대"].to_numpy(), P, groups=None, B=2000, seed=SEED, pairs=pairs)
    tab.insert(0, "표본", s)
    dif.insert(0, "표본", s)
    res.append((tab, dif))
    w = mt.wide_ci(tab.drop(columns="표본"), metrics=["AP", "ROC_AUC", "Brier", "포착10", "포착20", "O/E"])
    w.index = [label(k) for k in w.index]
    print(f"== 대전 2021–2024, 표본 {s}: {len(d):,}건, 확대율 {d['확대'].mean()*100:.1f}%")
    display(w)
    dd = dif[dif["지표"].isin(["AP", "ROC_AUC", "포착20"])]
    display(dd.assign(표기=[f"{v:+.3f} ({lo:+.3f}~{hi:+.3f})" for v, lo, hi in zip(dd["차이"], dd["하한"], dd["상한"])]).pivot(index="비교", columns="지표", values="표기"))
T07a = pd.concat([r[0] for r in res], ignore_index=True)
T07a_d = pd.concat([r[1] for r in res], ignore_index=True)
save_table(T07a, "T07a_대전_지표.csv")
save_table(T07a_d, "T07a_대전_모형간차이.csv")
"""),
("code", r"""
# 2. O/E(관측/기대): 대전 전체·유성구·대전(유성구 외), 연도별. 정확 포아송 구간(기대값 고정)
def oe_row(name, d, k, calibrated=True):
    p = pred(k, d, calibrated)
    O, E = int(d["확대"].sum()), float(p.sum())
    lo = chi2.ppf(0.025, 2 * O) / 2 / E if O > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (O + 1)) / 2 / E
    return {"구분": name, "모형": label(k), "확률": "2023 보정" if calibrated else "원(2021–22 학습)", "화재": len(d), "관측 O": O, "기대 E": E,
            "O/E": O / E, "하한": lo, "상한": hi}
rows = []
for k in [M1SEL, "D1/M1/logit", M1B]:
    for cal in [True, False]:
        rows.append(oe_row("대전 전체", dj, k, cal))
        rows.append(oe_row("유성구", dj[dj["유성구여부"]], k, cal))
        rows.append(oe_row("대전(유성구 외)", dj[~dj["유성구여부"]], k, cal))
        for yr, g in dj.groupby("연도", observed=True):
            rows.append(oe_row(f"대전 {yr}", g, k, cal))
T07b = pd.DataFrame(rows).drop_duplicates(["구분", "모형", "확률"])
display(T07b.round(3))
save_table(T07b, "T07b_대전_OE.csv")
print("참고: 3단계 간접표준화 O/E(전국 M1 + 연도, 지역 미포함): 대전 0.81(0.69~0.94), 유성구 0.61(0.38~0.92)")
"""),
("code", r"""
# 3. 대전 보정 절편·기울기(행 부트스트랩 1,000회)와 보정 곡선(5분위)
def calib_boot_rows(y, p, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    out = np.array([mt.calib_params(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))])
    return np.percentile(out, [2.5, 97.5], axis=0)
crow = []
y = dj["확대"].to_numpy()
for k in list(dict.fromkeys([M1SEL, "D1/M1/logit", M1B])):
    for cal in [True, False]:
        p = pred(k, dj, cal)
        a, b = mt.calib_params(y, p)
        ci = calib_boot_rows(y, p)
        crow.append({"모형": label(k), "확률": "2023 보정" if cal else "원", "보정절편": a, "절편 하한": ci[0, 0], "절편 상한": ci[1, 0],
                     "보정기울기": b, "기울기 하한": ci[0, 1], "기울기 상한": ci[1, 1]})
T07c = pd.DataFrame(crow)
display(T07c.round(3))
save_table(T07c, "T07c_대전_보정절편기울기.csv")
DELTA = float(T07c[(T07c["모형"] == label(M1SEL)) & (T07c["확률"] == "2023 보정")]["보정절편"].iloc[0])
print(f"대전 절편 보정량 δ = {DELTA:.3f} (로그 오즈; 전국 2023 보정 확률에 더하면 대전 기록 수준에 맞춘 확률)")

fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.plot([0, 0.8], [0, 0.8], color=GRID, ls="--", lw=1)
for k, c in [(M1SEL, BLUE), (M1B, ORANGE)]:
    cc = mt.calib_curve(y, pred(k, dj), bins=5)
    ax.errorbar(cc["예측"], cc["관측"], yerr=[cc["관측"] - cc["관측_하한"], cc["관측_상한"] - cc["관측"]], fmt="o-", ms=4, color=c, label=label(k), capsize=0)
ax.set_xlabel("평균 예측 확대 확률(전국 모형, 2023 보정)")
ax.set_ylabel("대전 관측 확대율")
ax.set_title("대전 2021–2024 보정 곡선(예측 5분위)")
ax.legend(frameon=False, fontsize=8)
style(ax, "both")
fig.tight_layout()
save(fig, "F07a_대전_보정곡선.png")
"""),
("md", r"""
## 4. 유성구 유형별 기대 확대 건수와 점검 우선순위

- 칸: 구조군(7) × 층수 3구간(1층 / 2~5층 / 6층 이상) × 주거유형(6) 가운데 유성구 화재가 1건 이상 있는 칸.
- 기대 확대 건수 E = Σ(칸 안 화재의 전국 M1 예측 확대 확률). 주 결과는 전국 기준(2023 보정) 확률이고, 대전 보정 E는 대전 절편 보정량 δ를 더한 확률로 계산한 참고값이다.
- 두 순위는 **쓰임이 다르다**. 건당 위험 순위(평균 예측 확률, 구조·층수가 좌우)는 '화재가 나면 번질 가능성'의 순서로, 어떤 유형을 점검 대상에 넣을지의 근거다. 부담 순위(E, 화재 빈도가 좌우)는 '번진 화재가 많이 나올 곳'의 순서로, 점검 분량을 어디에 많이 둘지의 근거다. 어느 한쪽이 기본은 아니다.
- 칸별 '유성구 관측 확대율'은 건수가 작아 참고로만 본다.
- 순위 구간: 칸별 화재 건수를 포아송(평균 = 관측 건수)으로 2,000번 다시 뽑아 E를 다시 계산했을 때의 순위 5~95% 범위.
"""),
("code", r"""
V1 = mt.load_json(CFG / "V1_M1점수표.json")
pts = V1["점수"]
ab = V1["총점→확률"]["주(2023 검증 연도 보정)"]
ys = dj[dj["유성구여부"]].copy()
ys["p_전국"] = pred(M1SEL, ys)
ys["p_대전보정"] = 1 / (1 + np.exp(-(np.log(ys["p_전국"] / (1 - ys["p_전국"])) + DELTA)))
ys["p_부스팅"] = pred(M1B, ys)
ys["점수"] = sum(ys[v].astype(object).map(pts[v]) for v in ["구조군", "층수3", "주거유형"])
ys["p_작은반복제외"] = ys["p_전국"].where(~ys["작은반복"], 0.0)                 # 작은 반복 화재(순서보정·동일내용) 행을 뺀 기대값용
CELL = ["구조군", "층수3", "주거유형"]
g = ys.groupby([ys[c].astype(object) for c in CELL])
T = g.agg(화재=("확대", "size"), 관측_번진=("확대", "sum"), 평균예측=("p_전국", "mean"), E=("p_전국", "sum"), E_대전보정=("p_대전보정", "sum"),
          E_부스팅=("p_부스팅", "sum"), 점수=("점수", "first"), 작은반복_행=("작은반복", "sum"), E_작은반복제외=("p_작은반복제외", "sum")).reset_index()
T["유성구 관측 확대율"] = T["관측_번진"] / T["화재"]
T["점수표 예측(2023 보정)"] = 1 / (1 + np.exp(-(ab["a"] + ab["b"] * T["점수"])))
T["점수표 등급"] = np.select([T["점수표 예측(2023 보정)"] < 0.10, T["점수표 예측(2023 보정)"] < 0.25, T["점수표 예측(2023 보정)"] < 0.50], ["낮음", "보통", "높음"], "매우 높음")
T = T.sort_values("E", ascending=False).reset_index(drop=True)
T["부담 순위(E)"] = np.arange(1, len(T) + 1)
T["위험 순위(평균예측)"] = T["평균예측"].rank(ascending=False, method="min").astype(int)
T["E 비중(%)"] = T["E"] / T["E"].sum() * 100
T["E 누적(%)"] = T["E 비중(%)"].cumsum()
# 순위 흔들림: 칸별 화재 수를 포아송으로 다시 뽑음
rng = np.random.default_rng(SEED)
ranks = []
for _ in range(2000):
    n_b = rng.poisson(T["화재"].to_numpy())
    e_b = n_b * T["평균예측"].to_numpy()
    ranks.append((-e_b).argsort().argsort() + 1)
ranks = np.array(ranks)
T["순위 5%"] = np.percentile(ranks, 5, axis=0).astype(int)
T["순위 95%"] = np.percentile(ranks, 95, axis=0).astype(int)
T["비고"] = np.where(T["화재"] < 5, "화재 5건 미만(순위 불안정)", "")
print(f"유성구 {len(ys)}건, 칸 {len(T)}개 | E 합(전국 기준) {T['E'].sum():.2f}건, 대전 보정 {T['E_대전보정'].sum():.2f}건, 관측 {int(T['관측_번진'].sum())}건")
print(f"작은 반복 화재 {int(ys['작은반복'].sum())}건(그중 2024년 {int(ys.loc[ys['연도'] == '2024', '작은반복'].sum())}건/2024년 유성구 {int((ys['연도'] == '2024').sum())}건, 번진 {int(ys.loc[ys['작은반복'], '확대'].sum())}건) | "
      f"이 행을 뺀 E {T['E_작은반복제외'].sum():.2f}건(빠진 몫 {T['E'].sum() - T['E_작은반복제외'].sum():.2f}건)")
print(f"철근콘크리트 다가구(2~5층)·아파트(6층 이상) 두 칸의 화재 비율: {T.head(2)['화재'].sum() / len(ys) * 100:.1f}%")
print("부담 순위와 부스팅 E 순위의 Spearman 상관:", round(T["E"].rank().corr(T["E_부스팅"].rank(), method="spearman"), 3))
display(T.round(3).head(25))
"""),
("code", r"""
# 화면용 자료 V4: 유성구 유형별 기대 확대 건수·점검 우선순위표
COLS = ["구조군", "층수3", "주거유형", "화재", "관측_번진", "유성구 관측 확대율", "평균예측", "위험 순위(평균예측)", "E", "부담 순위(E)", "E 비중(%)", "E 누적(%)",
        "순위 5%", "순위 95%", "작은반복_행", "E_작은반복제외", "E_대전보정", "E_부스팅", "점수", "점수표 예측(2023 보정)", "점수표 등급", "비고"]
assert set(COLS) == set(T.columns), set(T.columns) ^ set(COLS)
T = T[COLS]
V4 = T.rename(columns={"화재": "유성구 화재(2021–2024)", "관측_번진": "관측 번진 화재", "유성구 관측 확대율": "유성구 관측 확대율(참고, 건수 작음)",
                       "평균예측": "평균 예측 확대 확률(전국 M1, 2023 보정)", "위험 순위(평균예측)": "건당 위험 순위(평균 예측 확률)",
                       "E": "기대 확대 건수(전국 기준)", "부담 순위(E)": "부담 순위(기대 확대 건수)",
                       "작은반복_행": "작은 반복 화재 행(순서보정·동일내용)", "E_작은반복제외": "기대 확대 건수(작은 반복 제외, 참고)",
                       "E_대전보정": "기대 확대 건수(대전 보정, 참고·표본 안 값)", "E_부스팅": "기대 확대 건수(최종 부스팅, 참고)",
                       "점수": "점수표 총점"})
V4.insert(0, "주의", "실제 건물 목록이 아닌 유형 단위 우선순위. 분모는 화재 건수. 유성구 화재 242건(번진 22건)으로 건수가 작다. 두 순위는 쓰임이 다르다(건당 위험 순위 = 점검 대상에 넣을 유형, 부담 순위 = 점검 분량을 많이 둘 곳; 어느 한쪽이 기본이 아님).")
V4.to_csv(TAB / "V4_유성구_유형별_우선순위.csv", encoding="utf-8-sig", index=False)
save_table(T, "T07d_유성구_유형별_기대확대.csv")
# 한 변수씩 묶은 요약
marg = []
for c in CELL:
    m = ys.groupby(ys[c].astype(object)).agg(화재=("확대", "size"), 관측_번진=("확대", "sum"), 평균예측=("p_전국", "mean"), E=("p_전국", "sum"),
                                             E_대전보정=("p_대전보정", "sum"), 작은반복_행=("작은반복", "sum"),
                                             E_작은반복제외=("p_작은반복제외", "sum")).reset_index().rename(columns={c: "범주"})
    m["유성구 관측 확대율"] = m["관측_번진"] / m["화재"]
    m.insert(0, "변수", c)
    m["E 비중(%)"] = m["E"] / m["E"].sum() * 100
    marg.append(m.sort_values("E", ascending=False))
T07e = pd.concat(marg, ignore_index=True)
display(T07e.round(3))
save_table(T07e, "T07e_유성구_변수별_기대확대.csv")
"""),
("code", r"""
# 그림: 유성구 상위 칸의 기대 확대 건수(전국 기준)와 위험
top = T.head(15).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
yy = np.arange(len(top))
names = [f"{a} · {b} · {c} (화재 {n_})" for a, b, c, n_ in zip(top["구조군"], top["층수3"], top["주거유형"], top["화재"])]
ax.barh(yy, top["E"], color=BLUE, alpha=0.85, label="기대 확대 건수(전국 기준)")
ax.scatter(top["E_대전보정"], yy, color=ORANGE, s=18, zorder=3, label="대전 보정(참고)")
ax.scatter(top["관측_번진"], yy, color=INK, marker="x", s=22, zorder=3, label="관측 번진 화재")
ax.set_yticks(yy, names, fontsize=8)
ax.set_xlabel("2021–2024 4년 합계(건)")
ax.set_title("유성구: 유형별 기대 확대 건수 상위 15")
ax.legend(frameon=False, fontsize=8, loc="lower right")
style(ax)
ax = axes[1]
ax.scatter(T["평균예측"] * 100, T["화재"], s=np.clip(T["E"] * 25, 8, 300), color=AQUA, alpha=0.6, edgecolor=INK2, lw=0.4)
for (_, r), off in zip(T.head(6).iterrows(), [(8, -12), (8, 6), (6, 2), (6, 2), (-60, 8), (6, 2)]):
    ax.annotate(f"{r['구조군']}·{r['층수3']}·{r['주거유형']}", (r["평균예측"] * 100, r["화재"]), fontsize=7, color=INK2, xytext=off, textcoords="offset points")
ax.set_yscale("log")
ax.set_xlabel("평균 예측 확대 확률(%)")
ax.set_ylabel("유성구 화재 건수(로그 축)")
ax.set_title("빈도 × 위험 (원 크기 = 기대 확대 건수)")
style(ax, "both")
fig.text(0.01, -0.03, "유형 단위 우선순위(실제 건물 목록 아님). 유성구 화재 242건 중 번진 22건으로 칸별 관측은 매우 적다.", fontsize=8, color=INK2)
fig.tight_layout()
save(fig, "F07b_유성구_유형별_기대확대.png")
"""),
("code", r"""
# 5. 점수표를 대전에 적용(참고): 판별력·O/E
pd_sc = 1 / (1 + np.exp(-(ab["a"] + ab["b"] * sum(dj[v].astype(object).map(pts[v]) for v in ["구조군", "층수3", "주거유형"]).to_numpy(dtype=float))))
tab, _ = mt.bootstrap(dj["확대"].to_numpy(), {"정수 점수표": pd_sc, label(M1SEL): pred(M1SEL, dj)}, groups=None, B=2000, seed=SEED)
display(mt.wide_ci(tab, metrics=["AP", "ROC_AUC", "Brier", "포착20", "O/E"]))
save_table(tab, "T07f_대전_점수표_지표.csv")
"""),
("md", r"""
## 정리
- 대전 자료는 모형 적합에 쓰지 않았다. 대전에서도 건물 정보 모형이 주거유형 평균보다 순위가 나았다(AP +0.095, ROC-AUC +0.035). 다만 상위 20% 포착의 개선은 확인되지 않았고(+0.9%p, 구간 −2.5~+4.2), 판별력은 전국보다 낮았다(0.69). 전국 모형은 유형 사이 순서 정도로만 쓴다.
- O/E는 4년 합 0.83, 연도별 0.65~0.93이다. 대전에서 '확대로 기록되는 비율'이 전국 기대보다 낮다는 뜻이며, 실제로 덜 번진 것과 기록 차이를 이 자료로는 가를 수 없다(3단계와 같은 결론). 대전 보정 E는 유성구 관측을 포함한 대전 자료로 맞춘 표본 안 값이다.
- 유성구 화재의 79%가 철근콘크리트 다가구·아파트에서 나서 기대 확대 건수는 이 두 칸이 가장 크다. 그러나 화재 1건당 번질 가능성은 낮고, 유성구 기록에서는 더 낮았다(6.7%, 3.9%). 반면 조적·목조·가설 1층 단독은 화재는 적지만 번질 가능성이 몇 배 높고, 유성구에서 실제 번진 화재가 가장 많은 칸이었다(조적·1층·단독 13건 중 7건). **점검 대상 선정은 건당 위험(구조·층수)을 기준으로 하고, 기대 건수는 점검 분량 배분의 참고로 쓴다.**
- 작은 반복 화재(순서보정·동일내용) 19건(2024년 52건 중 15건)은 하나도 번지지 않았고, 기대 확대 건수 35.4건 가운데 2.5건이 이 행의 몫이다(빼면 32.9건). 두 큰 칸(철근콘크리트 다가구·아파트)에 15건이 몰려 있다.
- 우선순위표(`결과_표/V4_유성구_유형별_우선순위.csv`)는 유형 단위이며 건수가 작다. 실제 점검 대상 선정에는 유성구 건축물대장 같은 건물 목록이 필요하다(이번 단계에서는 사용자 규칙에 따라 쓰지 않음).
"""),
]

if __name__ == "__main__":
    print(build(cells, "07_대전_유성구_적용.ipynb"))
