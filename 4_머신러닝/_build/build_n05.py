"""노트북 05: 해석 — 로지스틱 계수, 최종 부스팅 SHAP(부트스트랩 순위 안정성), EBM 위험 곡선, 3단계 판정과 비교, 정수 점수표."""
from nbhelp4 import build

cells = [
("md", r"""
# 05. 해석: 로지스틱 계수·SHAP·EBM 위험 곡선·정수 점수표

- 모두 **연관**이다. 예측 모형의 기여도는 원인 효과가 아니며, 서로 얽힌 변수(주거유형–층수–구조) 사이에서는 기여가 모형마다 다르게 나뉠 수 있다.
- 대상 모형은 노트북 03에서 고정한 분할 (a) 모형(2021–22 학습, 대전 제외)이다.
  - 로지스틱: 정책용 M1(D1), 시나리오 M2(D_main). 벌점(탄력망) 모형이라 계수가 0쪽으로 줄어 있다. 구간은 학습 자료를 시군구 군집 부트스트랩(200회)으로 다시 맞춘 백분위 구간이다.
  - 최종 부스팅(검증 AP 최고): SHAP은 각 라이브러리의 내장 TreeSHAP(정확 계산)으로 2024 시험 자료에서 구한다. 순위 안정성은 학습 자료를 시군구 군집 부트스트랩(50회)으로 다시 학습해 본다.
  - EBM: 변수별 위험 곡선(로그 오즈 기여). 띠는 외부 배깅 8개의 표준편차 ×1.96이며 표본 추출 오차 전체를 담은 구간이 아니다.
- 마지막에 M1 정수 점수표(현장 점검표 시제품)를 만들고 2024 시험 자료에서 평가한다. 점수표의 설계(범주 묶음·1점=0.25 로그 오즈·2023 보정)는 시험 자료를 보기 전에 정했다.
"""),
("code", r"""
import joblib
cfg = mt.load_json(CFG / "최종설정_분할a.json")
assert mt.sha256_file(CFG / "최종설정_분할a.json") == (CFG / "최종설정_분할a.sha256").read_text().strip()
models = {}
for k, r in cfg["모형"].items():
    assert mt.sha256_file(ML_DIR / r["파일"]) == r["파일_SHA256"]
    models[k] = joblib.load(ML_DIR / r["파일"])
SEL = cfg["선택"]
parts = {s: mt.split_a(d) for s, d in {"D1": D1, "D_main": D_main}.items()}
def label(key):
    s, fs, a = key.split("/")
    return f"{fs}·{mt.ALGO_NAME[a]}"
print("선택:", {k: {kk: label(v) for kk, v in d.items()} for k, d in SEL.items()})
T33 = pd.read_csv(BASE / "3_상관관계_및_통계_분석" / "결과_표" / "T33_최종요인목록.csv", encoding="utf-8-sig")   # 3단계 판정(읽기만)
"""),
("md", "## 1. 로지스틱 계수(기준 범주 표기, 오즈비)"),
("code", r"""
def coef_boot(key, B=200, seed=SEED):
    r = cfg["모형"][key]
    tr = parts[r["표본"]]["학습"]
    codes, uniq = pd.factorize(tr["시군구ID"].astype(str))
    rows = [np.where(codes == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for b in range(B):
        idx = np.concatenate([rows[g] for g in rng.integers(0, len(uniq), len(uniq))])
        trb = tr.iloc[idx]
        m = mt.FireModel("logit", r["특성"], r["params"], SEED).fit(trb, trb["확대"].to_numpy())
        t, _ = mt.logit_refcoded(m)
        out.append(t.set_index(["변수", "범주"])["계수(로그 오즈)"].rename(b))
    return pd.concat(out, axis=1)

t0 = time.time()
coef_tabs = []
for key in ["D1/M1/logit", "D_main/M2/logit"]:
    t, b0 = mt.logit_refcoded(models[key])
    bt = coef_boot(key)
    t = t.set_index(["변수", "범주"])
    t["OR 하한"] = np.exp(bt.quantile(0.025, axis=1)).reindex(t.index)
    t["OR 상한"] = np.exp(bt.quantile(0.975, axis=1)).reindex(t.index)
    t = t.reset_index()
    t.insert(0, "모형", key)
    t["절편(기준 범주 조합)"] = b0
    coef_tabs.append(t)
T05a = pd.concat(coef_tabs, ignore_index=True)
save_table(T05a, "T05a_로지스틱_오즈비.csv")
print(f"부트스트랩 {time.time()-t0:.0f}s")
display(T05a[T05a["범주"] != T05a["기준 범주"]].round(3))
"""),
("code", r"""
# 그림: 정책용 M1 로지스틱 오즈비(벌점 모형) vs 3단계 M1 오즈비
t = T05a[(T05a["모형"] == "D1/M1/logit") & (T05a["범주"] != T05a["기준 범주"]) & (T05a["변수"].isin(["주거유형", "구조군", "층수9", "지하층"]))].copy()
t["이름"] = t["변수"].str.replace("층수9", "층수") + " · " + t["범주"]
s3 = T33.set_index(["변수", "범주"])["OR"].to_dict()
t["3단계 OR"] = [s3.get((v, c), np.nan) for v, c in zip(t["변수"], t["범주"])]
fig, ax = plt.subplots(figsize=(7.5, 7.2))
yy = np.arange(len(t))[::-1]
ax.errorbar(t["오즈비"], yy, xerr=[t["오즈비"] - t["OR 하한"], t["OR 상한"] - t["오즈비"]], fmt="o", ms=4, color=BLUE, ecolor=GRAY, label="4단계 M1 로지스틱(벌점, 2021–22 학습)")
ax.scatter(t["3단계 OR"], yy, marker="D", s=18, color=ORANGE, zorder=3, label="3단계 M1 OR(연도·시도 보정; 층수는 5구간이라 표시 안 함)")
ax.axvline(1, color=INK2, lw=0.8)
ax.set_xscale("log")
ax.xaxis.set_minor_formatter(NullFormatter())          # 로그 축 보조 눈금 숫자는 지운다(유니코드 빼기 글꼴 문제도 피함)
ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
ax.set_yticks(yy, t["이름"])
ax.set_xlabel("오즈비(기준: 아파트, 1층, 철근콘크리트계, 지하층 없음)")
ax.set_title("건물 정보의 오즈비: 4단계 예측 모형 vs 3단계")
ax.legend(frameon=False, fontsize=8, loc="lower left")
style(ax)
fig.tight_layout()
save(fig, "F05a_M1_로지스틱_오즈비.png")
"""),
("md", "## 2. 최종 부스팅 모형의 SHAP (2024 시험 자료)"),
("code", r"""
shap_res = {}
for rung in ["D1/M1", "D_main/M2"]:
    k = SEL[rung]["최종부스팅"]
    s = k.split("/")[0]
    te = parts[s]["시험"]
    sv, base = mt.tree_shap(models[k], te)
    p = models[k].predict(te)
    err = np.abs(sv.sum(axis=1).to_numpy() + base - np.log(p / (1 - p))).max()
    print(f"{k}: SHAP 합 + 기준값 = 예측 로그 오즈 (최대 오차 {err:.1e})")
    shap_res[k] = sv
# 같은 M1 정보에서 부스팅 3종의 SHAP 중요도 비교(알고리즘에 따라 얽힌 변수의 몫이 달라지는지)
imp_rows = []
for k in ["D1/M1/lgbm", "D1/M1/xgb", "D1/M1/cat", "D_main/M2/lgbm", "D_main/M2/xgb", "D_main/M2/cat"]:
    s = k.split("/")[0]
    sv, _ = mt.tree_shap(models[k], parts[s]["시험"])
    shap_res.setdefault(k, sv)
    for f, v in sv.abs().mean().items():
        imp_rows.append({"모형": k, "이름": label(k), "특성": f, "평균 |SHAP|": v})
T05b = pd.DataFrame(imp_rows)
T05b["순위"] = T05b.groupby("모형")["평균 |SHAP|"].rank(ascending=False).astype(int)
display(T05b.pivot(index="특성", columns="이름", values="평균 |SHAP|").round(3))
save_table(T05b, "T05b_SHAP_중요도_알고리즘별.csv")
"""),
("code", r"""
# 범주별 평균 SHAP(그 범주인 화재들의 평균 기여, 로그 오즈) — 기준 범주 대비 차이로 3단계 오즈비 방향과 비교
def cat_shap(sv, te, feat):
    g = te["층수9"] if feat == "지상층수_수치" else te[feat]
    return sv[feat].groupby(g.astype(object)).mean()
crow = []
for rung in ["D1/M1", "D_main/M2"]:
    k = SEL[rung]["최종부스팅"]
    s = k.split("/")[0]
    te = parts[s]["시험"]
    sv = shap_res[k]
    for feat in models[k].cols:
        m = cat_shap(sv, te, feat)
        v = "층수9" if feat == "지상층수_수치" else feat
        ref = mt.REF.get(v)
        for lv, val in m.items():
            crow.append({"모형": k, "변수": v, "범주": lv, "평균 SHAP": val, "기준 대비 차이": val - m.get(ref, np.nan), "시험 건수": int((te[v].astype(object) == lv).sum())})
T05c = pd.DataFrame(crow)
save_table(T05c, "T05c_범주별_평균SHAP.csv")
display(T05c.round(3))
"""),
("code", r"""
# SHAP 순위 안정성: 학습 자료를 시군구 군집 부트스트랩으로 50번 다시 학습 → 같은 2024 시험 자료에서 평균 |SHAP|와 순위
def shap_boot(k, B=50, seed=SEED):
    r = cfg["모형"][k]
    s = r["표본"]
    tr, te = parts[s]["학습"], parts[s]["시험"]
    codes, uniq = pd.factorize(tr["시군구ID"].astype(str))
    rows = [np.where(codes == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    imps, cats = [], []
    for b in range(B):
        idx = np.concatenate([rows[g] for g in rng.integers(0, len(uniq), len(uniq))])
        trb = tr.iloc[idx]
        m = mt.FireModel(r["알고리즘"], r["특성"], r["params"], SEED).fit(trb, trb["확대"].to_numpy())
        sv, _ = mt.tree_shap(m, te)
        imps.append(sv.abs().mean().rename(b))
        for feat in r["특성"]:
            cm = cat_shap(sv, te, feat)
            v = "층수9" if feat == "지상층수_수치" else feat
            ref = mt.REF.get(v)
            for lv, val in cm.items():
                cats.append({"b": b, "변수": v, "범주": lv, "기준 대비 차이": val - cm.get(ref, np.nan)})
    I = pd.concat(imps, axis=1)
    R = I.rank(ascending=False)
    summ = pd.DataFrame({"평균 |SHAP| 중앙값": I.median(axis=1), "하한": I.quantile(0.025, axis=1), "상한": I.quantile(0.975, axis=1),
                         "순위 중앙값": R.median(axis=1), "순위 최소": R.min(axis=1), "순위 최대": R.max(axis=1),
                         "1위 비율": (R == 1).mean(axis=1)})
    C = pd.DataFrame(cats).groupby(["변수", "범주"])["기준 대비 차이"].agg(
        중앙값="median", 하한=lambda x: x.quantile(0.025), 상한=lambda x: x.quantile(0.975), 양수비율=lambda x: (x > 0).mean())
    return summ, C

t0 = time.time()
stab, catstab = [], []
for rung in ["D1/M1", "D_main/M2"]:
    k = SEL[rung]["최종부스팅"]
    summ, C = shap_boot(k)
    summ.insert(0, "모형", k)
    C.insert(0, "모형", k)
    stab.append(summ.reset_index(names="특성"))
    catstab.append(C.reset_index())
T05d = pd.concat(stab, ignore_index=True)
T05e = pd.concat(catstab, ignore_index=True)
save_table(T05d, "T05d_SHAP_순위안정성.csv")
save_table(T05e, "T05e_범주별SHAP_부트스트랩.csv")
print(f"부트스트랩 {time.time()-t0:.0f}s")
display(T05d.round(3))
"""),
("code", r"""
# 그림: SHAP 중요도(부트스트랩 구간)와 범주별 기여
for rung, fname in [("D1/M1", "F05b_SHAP_M1.png"), ("D_main/M2", "F05c_SHAP_M2.png")]:
    k = SEL[rung]["최종부스팅"]
    d = T05d[T05d["모형"] == k].sort_values("평균 |SHAP| 중앙값")
    c = T05e[(T05e["모형"] == k)].copy()
    c = c[c["범주"].astype(str) != c["변수"].map(mt.REF).astype(str)]
    c["이름"] = c["변수"].str.replace("층수9", "층수") + " · " + c["범주"].astype(str)
    c = c.sort_values(["변수", "중앙값"])
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.22 * len(c) + 1)), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    yy = np.arange(len(d))
    ax.barh(yy, d["평균 |SHAP| 중앙값"], color=BLUE, alpha=0.85)
    ax.errorbar(d["평균 |SHAP| 중앙값"], yy, xerr=[d["평균 |SHAP| 중앙값"] - d["하한"], d["상한"] - d["평균 |SHAP| 중앙값"]], fmt="none", ecolor=INK2, lw=1)
    ax.set_yticks(yy, [f"{f} (순위 {int(a)}~{int(b)})" for f, a, b in zip(d["특성"], d["순위 최소"], d["순위 최대"])])
    ax.set_xlabel("평균 |SHAP| (로그 오즈)")
    ax.set_title(f"{label(k)}: 특성 중요도")
    style(ax)
    ax = axes[1]
    yy = np.arange(len(c))
    col = [ORANGE if v > 0 else BLUE for v in c["중앙값"]]
    ax.scatter(c["중앙값"], yy, c=col, s=16, zorder=3)
    ax.errorbar(c["중앙값"], yy, xerr=[c["중앙값"] - c["하한"], c["상한"] - c["중앙값"]], fmt="none", ecolor=GRAY, lw=1, zorder=2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy, c["이름"], fontsize=7.5)
    ax.set_xlabel("기준 범주 대비 평균 SHAP 차이(로그 오즈)")
    ax.set_title("범주별 기여(부트스트랩 50회 95% 구간)")
    style(ax)
    fig.tight_layout()
    save(fig, fname)
"""),
("md", "## 3. EBM 위험 곡선"),
("code", r"""
def ebm_terms(key):
    e = models[key].m
    ex = e.explain_global()
    rows = []
    for i, name in enumerate(e.term_names_):
        d = ex.data(i)
        if d.get("type") != "univariate":
            continue
        sc = np.asarray(d["scores"])
        sd = np.asarray(d["upper_bounds"]) - sc
        names = list(d["names"])
        if len(names) == len(sc) + 1:                    # 연속형: 구간 경계
            labels_ = [f"{names[j]:g}~{names[j+1]:g}" for j in range(len(sc))]
            mids = [(names[j] + names[j + 1]) / 2 for j in range(len(sc))]
        else:
            labels_, mids = [str(x) for x in names], [np.nan] * len(sc)
        for lab, mid, s_, e_ in zip(labels_, mids, sc, sd):
            rows.append({"모형": key, "항": name, "범주·구간": lab, "구간 중앙": mid, "점수(로그 오즈)": s_, "띠(±1.96×배깅 SD)": 1.96 * e_})
    imp = pd.DataFrame({"모형": key, "항": e.term_names_, "중요도(평균 |점수|)": e.term_importances()})
    return pd.DataFrame(rows), imp

ebm_t, ebm_i = [], []
for key in ["D1/M1/ebm", "D_main/M2/ebm"]:
    t, i = ebm_terms(key)
    ebm_t.append(t)
    ebm_i.append(i)
T05f = pd.concat(ebm_t, ignore_index=True)
T05g = pd.concat(ebm_i, ignore_index=True).sort_values(["모형", "중요도(평균 |점수|)"], ascending=[True, False])
save_table(T05f, "T05f_EBM_위험곡선.csv")
save_table(T05g, "T05g_EBM_항중요도.csv")
display(T05g.round(4))
"""),
("code", r"""
# 그림: M1 EBM의 주효과 위험 곡선(층수는 1~30층 범위만 표시)
t = T05f[T05f["모형"] == "D1/M1/ebm"]
fig, axes = plt.subplots(1, 4, figsize=(15, 4), gridspec_kw={"width_ratios": [1.6, 1.2, 1.2, 0.7]})
fl = t[t["항"] == "지상층수_수치"].dropna(subset=["구간 중앙"])
fl = fl[fl["구간 중앙"] <= 30]
ax = axes[0]
ax.fill_between(fl["구간 중앙"], fl["점수(로그 오즈)"] - fl["띠(±1.96×배깅 SD)"], fl["점수(로그 오즈)"] + fl["띠(±1.96×배깅 SD)"], color=BLUE, alpha=0.2, step="mid")
ax.step(fl["구간 중앙"], fl["점수(로그 오즈)"], where="mid", color=BLUE, lw=1.8)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("지상층수")
ax.set_ylabel("로그 오즈 기여")
ax.set_title("층수")
style(ax, "both")
for ax, term in zip(axes[1:], ["구조군", "주거유형", "지하층"]):
    g = t[t["항"] == term].copy()
    order = [x for x in mt.ORDER[term] if x in set(g["범주·구간"])]
    g = g.set_index("범주·구간").loc[order]
    yy = np.arange(len(g))[::-1]
    ax.errorbar(g["점수(로그 오즈)"], yy, xerr=g["띠(±1.96×배깅 SD)"], fmt="o", color=ORANGE, ecolor=GRAY, ms=4)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy, g.index)
    ax.set_title(term)
    style(ax)
fig.suptitle("EBM(M1, 2021–22 학습) 변수별 위험 곡선: 0보다 크면 확대 쪽(로그 오즈). 상호작용 항은 별도(T05g)", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "F05d_EBM_M1_위험곡선.png")

t = T05f[T05f["모형"] == "D_main/M2/ebm"]
terms = ["발화요인", "착화물", "시간대", "계절"]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.2, 1.2, 0.7, 0.7]})
for ax, term in zip(axes, terms):
    g = t[t["항"] == term].copy()
    order = [x for x in mt.ORDER[term] if x in set(g["범주·구간"])]
    g = g.set_index("범주·구간").loc[order]
    yy = np.arange(len(g))[::-1]
    ax.errorbar(g["점수(로그 오즈)"], yy, xerr=g["띠(±1.96×배깅 SD)"], fmt="o", color=ORANGE, ecolor=GRAY, ms=4)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy, g.index)
    ax.set_title(term)
    style(ax)
fig.suptitle("EBM(M2, 원인·착화물을 아는 화재) 화재 상황 변수의 위험 곡선(로그 오즈)", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "F05e_EBM_M2_상황변수.png")
"""),
("md", r"""
## 4. 3단계 판정과 비교
3단계 최종 요인 목록(T33)의 범주마다 4단계 모형들의 방향을 나란히 둔다. 같은 자료를 쓴 비교라 **독립 확인은 아니다**. 크기는 지역·연도를 넣지 않은 예측 모형이라 3단계와 다르며, 요인의 크기와 판정은 3단계 값을 따른다. 지하층은 예측에는 쓰지만 요인으로 제시하지 않는다.
- 로지스틱: 오즈비(벌점)와 부트스트랩 구간. 층수는 4단계가 9구간이라 3단계 5구간과 직접 같지 않다(3~5층은 3·4·5층, 6~10층·11층 이상은 각 구간).
- 부스팅 SHAP: 기준 범주 대비 평균 SHAP 차이의 부트스트랩 중앙값과 양수 비율.
- EBM: 기준 범주 대비 점수 차이(로그 오즈).
"""),
("code", r"""
lg = T05a.set_index(["모형", "변수", "범주"])
cs = T05e.set_index(["모형", "변수", "범주"])
ebm_s = T05f.set_index(["모형", "항", "범주·구간"])["점수(로그 오즈)"]
FL = {"2층": ["2층"], "3~5층": ["3층", "4층", "5층"], "6~10층": ["6~10층"], "11층 이상": ["11~15층", "16~20층", "21층 이상"]}
rows = []
for _, r in T33.iterrows():
    v, c, info = r["변수"], r["범주"], r["정보시점"]
    lk, bk, ek = ("D1/M1/logit", SEL["D1/M1"]["최종부스팅"], "D1/M1/ebm") if info == "P" else ("D_main/M2/logit", SEL["D_main/M2"]["최종부스팅"], "D_main/M2/ebm")
    vv, cc = ("층수9", FL.get(c, [c])) if v == "층수군" else (v, [c])
    try:
        lor = np.exp(np.mean([lg.loc[(lk, vv, x), "계수(로그 오즈)"] for x in cc]))
        llo = np.exp(np.mean([np.log(lg.loc[(lk, vv, x), "OR 하한"]) for x in cc]))
        lhi = np.exp(np.mean([np.log(lg.loc[(lk, vv, x), "OR 상한"]) for x in cc]))
    except KeyError:
        lor = llo = lhi = np.nan
    try:
        sh = np.mean([cs.loc[(bk, vv, x), "중앙값"] for x in cc])
        shp = np.mean([cs.loc[(bk, vv, x), "양수비율"] for x in cc])
    except KeyError:
        sh = shp = np.nan
    if v == "층수군":
        eb = np.nan
    else:
        try:
            eb = ebm_s.loc[(ek, v, c)] - ebm_s.loc[(ek, v, mt.REF[v])]
        except KeyError:
            eb = np.nan
    s3 = np.sign(np.log(r["OR"]))
    rows.append({"정보시점": info, "변수": v, "범주": c, "3단계 등급": r["등급"], "3단계 OR": r["OR"],
                 "4단계 로지스틱 OR": lor, "OR 하한": llo, "OR 상한": lhi, "부스팅 SHAP 차이": sh, "SHAP 양수 비율": shp, "EBM 점수 차이": eb,
                 "방향 일치(로지스틱)": bool(np.sign(np.log(lor)) == s3) if lor == lor else None,
                 "방향 일치(SHAP)": bool(np.sign(sh) == s3) if sh == sh else None,
                 "방향 일치(EBM)": bool(np.sign(eb) == s3) if eb == eb else None})
T05h = pd.DataFrame(rows)
save_table(T05h, "T05h_3단계판정_비교.csv")
display(T05h.round(3))
for grade in ["강건", "대체로 유지", "작음"]:                      # '불분명' 범주의 방향 일치는 해석하지 않으므로 요약에서 뺀다(표 T05h에는 있음)
    g = T05h[T05h["3단계 등급"] == grade]
    print(f"{grade} {len(g)}개: 방향 일치 — 로지스틱 {g['방향 일치(로지스틱)'].sum()}/{g['방향 일치(로지스틱)'].notna().sum()}, "
          f"SHAP {g['방향 일치(SHAP)'].sum()}/{g['방향 일치(SHAP)'].notna().sum()}, EBM {g['방향 일치(EBM)'].sum()}/{g['방향 일치(EBM)'].notna().sum()}")
g = T05h[T05h["3단계 등급"].astype(str).str.startswith("층수와 분리 불가")]
print(f"주거유형(층수와 분리 불가) {len(g)}개: 방향 일치 — 로지스틱 {g['방향 일치(로지스틱)'].sum()}, SHAP {g['방향 일치(SHAP)'].sum()}, EBM {g['방향 일치(EBM)'].sum()}")
"""),
("md", r"""
## 5. M1 정수 점수표(현장 점검표 시제품)

- 변수: 구조(7군), 층수(1층 / 2~5층 / 6층 이상, 3단계의 세 계단), 주거유형(6군). 지하층은 3단계에서 '불분명'이라 넣지 않았다.
- 2021–22 학습 자료(D1, 대전 제외)로 벌점 없는 로지스틱을 최대우도(statsmodels GLM, IRLS)로 맞추고, 변수마다 가장 낮은 범주를 0점으로 해 **1점 = 로그 오즈 0.25**(오즈 약 1.28배)로 반올림했다.
- 주거유형 점수는 **층수·구조가 같을 때의 보정 항**이다. 주거유형만 떼어 '어느 유형이 더 위험하다'로 읽지 않는다(예: 아파트 2점·다가구 0점은 '아파트가 다가구보다 위험'이라는 뜻이 아님).
- 총점 → 확률: 학습 자료에서 logit(p) = a + b×총점을 맞추고, 다른 모형과 같이 2023 검증 연도로 다시 맞춘 값(Platt과 같음)을 주 결과로 쓴다.
- 위험 등급(2023 보정 확률 기준): 낮음 < 10%, 보통 10~25%, 높음 25~50%, 매우 높음 ≥ 50%.
"""),
("code", r"""
import statsmodels.api as sm
SC_VARS = ["구조군", "층수3", "주거유형"]
SC_REF = {"구조군": "철근콘크리트계", "층수3": "6층 이상", "주거유형": "아파트"}
UNIT = 0.25
tr, va, te = parts["D1"]["학습"], parts["D1"]["검증"], parts["D1"]["시험"]
def sc_design(d):
    return pd.concat([pd.get_dummies(pd.Categorical(d[v].astype(object), categories=[x for x in mt.ORDER[v] if x in set(tr[v].astype(object))]),
                                     prefix=v, prefix_sep="=", dtype=float).set_index(d.index).drop(columns=f"{v}={SC_REF[v]}") for v in SC_VARS], axis=1)
Xtr = sc_design(tr)
glm = sm.GLM(tr["확대"].to_numpy(dtype=float), sm.add_constant(Xtr), family=sm.families.Binomial()).fit()   # 최대우도(IRLS)
assert glm.converged
beta = glm.params.drop("const")
print(f"점수표 로지스틱: 최대우도(IRLS) 수렴 {glm.converged}, 반복 {glm.fit_history['iteration']}회")
pts_rows = []
for v in SC_VARS:
    levels = [x for x in mt.ORDER[v] if x in set(tr[v].astype(object))]
    b = {lv: (0.0 if lv == SC_REF[v] else beta[f"{v}={lv}"]) for lv in levels}
    mn = min(b.values())
    for lv in levels:
        g = tr[tr[v].astype(object) == lv]
        pts_rows.append({"변수": v, "범주": lv, "계수(기준 대비 로그 오즈)": b[lv], "오즈비(기준 대비)": np.exp(b[lv]), "기준 범주": SC_REF[v],
                         "점수": int(round((b[lv] - mn) / UNIT)), "학습 건수": len(g), "학습 확대율": g["확대"].mean()})
PTS = pd.DataFrame(pts_rows)
display(PTS.round(3))
pmap = {(r["변수"], r["범주"]): r["점수"] for _, r in PTS.iterrows()}
def score(d):
    return sum(d[v].astype(object).map(lambda x, v=v: pmap.get((v, x), np.nan)).astype(float) for v in SC_VARS).to_numpy()
s_tr, s_va, s_te = score(tr), score(va), score(te)
assert not np.isnan(s_tr).any() and not np.isnan(s_te).any()
a_tr, b_tr = mt._irls(np.c_[np.ones(len(s_tr)), s_tr], tr["확대"].to_numpy(dtype=float))
a_ca, b_ca = mt._irls(np.c_[np.ones(len(s_va)), s_va], va["확대"].to_numpy(dtype=float))     # 2023 검증 연도로 다시 맞춤(주 결과)
expit = lambda z: 1 / (1 + np.exp(-z))
def grade(p):
    return np.select([p < 0.10, p < 0.25, p < 0.50], ["낮음", "보통", "높음"], "매우 높음")
smax = int(PTS.groupby("변수")["점수"].max().sum())
rows = []
for sc_ in range(0, smax + 1):
    p_c, p_t = expit(a_ca + b_ca * sc_), expit(a_tr + b_tr * sc_)
    rows.append({"총점": sc_, "예측 확대 확률(2023 보정, 주)": p_c, "예측 확대 확률(학습 적합)": p_t, "위험 등급": str(grade(np.array([p_c]))[0]),
                 "학습 건수": int((s_tr == sc_).sum()), "학습 관측 확대율": tr["확대"].to_numpy()[s_tr == sc_].mean() if (s_tr == sc_).any() else np.nan,
                 "2023 건수": int((s_va == sc_).sum()), "2023 관측 확대율": va["확대"].to_numpy()[s_va == sc_].mean() if (s_va == sc_).any() else np.nan})
SCORE_TAB = pd.DataFrame(rows)
display(SCORE_TAB.round(3))
print(f"총점→확률: 학습 적합 logit(p) = {a_tr:.4f} + {b_tr:.4f}×총점 | 2023 보정(주) logit(p) = {a_ca:.4f} + {b_ca:.4f}×총점")
"""),
("code", r"""
# 점수표를 2024 시험 자료(D1, 대전 제외)에서 평가: M0·M1 로지스틱(보정 확률)과 짝지어 비교
p_sc = expit(a_ca + b_ca * s_te)
pc = {k: mt.platt_apply(models[k].predict(te), cfg["모형"][k]["Platt_a"], cfg["모형"][k]["Platt_b"]) for k in ["D1/M0/m0", "D1/M1/logit"]}
preds = {"정수 점수표": p_sc, "M1·로지스틱(탄력망)": pc["D1/M1/logit"], "M0(유형 평균)": pc["D1/M0/m0"]}
tab, dif = mt.bootstrap(te["확대"].to_numpy(), preds, groups=te["시군구ID"], B=2000, seed=SEED,
                        pairs=[("정수 점수표", "M0(유형 평균)"), ("정수 점수표", "M1·로지스틱(탄력망)")])
display(mt.wide_ci(tab, metrics=["AP", "ROC_AUC", "Brier", "포착10", "포착20", "O/E"]))
dd = dif[dif["지표"].isin(["AP", "ROC_AUC", "Brier", "포착10", "포착20"])].copy()
dd["표기"] = [f"{v:+.3f} ({lo:+.3f}~{hi:+.3f})" for v, lo, hi in zip(dd["차이"], dd["하한"], dd["상한"])]
display(dd.pivot(index="비교", columns="지표", values="표기"))
T05i = pd.concat([tab.assign(구분="지표"), dif.rename(columns={"차이": "값", "비교": "모형"}).assign(구분="차이")], ignore_index=True)
save_table(T05i, "T05i_점수표_시험평가_2024.csv")
gt = pd.DataFrame({"등급": grade(p_sc), "y": te["확대"].to_numpy()})
G = gt.groupby("등급")["y"].agg(화재="size", 번진="sum", 관측확대율="mean").reindex(["낮음", "보통", "높음", "매우 높음"])
G["화재 비율"] = G["화재"] / G["화재"].sum()
G["번진 화재 비율"] = G["번진"] / G["번진"].sum()
display(G.round(3))
save_table(G.reset_index(), "T05j_점수표_등급별_2024.csv")
"""),
("code", r"""
# 화면용 자료 V1: 점수표(범주별 점수, 점수별 확률, JSON)
PTS_out = PTS.copy()
PTS_out.to_csv(TAB / "V1_M1점수표_범주별점수.csv", encoding="utf-8-sig", index=False)
SCORE_TAB.to_csv(TAB / "V1_M1점수표_점수별확률.csv", encoding="utf-8-sig", index=False)
v1 = {"설명": "M1(건물 정보) 정수 점수표. 화재가 났을 때 발화지점 밖으로 번질 확률(연관 기반 예측, 원인 효과 아님).",
      "학습자료": "D1(2021–2022, 대전 제외, 원인 '미상' 포함) 19,869건", "변수": SC_VARS, "기준범주(계수 0)": SC_REF,
      "1점": f"로그 오즈 {UNIT} (오즈 약 {np.exp(UNIT):.2f}배)", "점수": {v: {r["범주"]: int(r["점수"]) for _, r in PTS[PTS["변수"] == v].iterrows()} for v in SC_VARS},
      "총점_범위": [0, smax],
      "총점→확률": {"식": "p = 1 / (1 + exp(-(a + b × 총점)))", "주(2023 검증 연도 보정)": {"a": a_ca, "b": b_ca}, "학습 적합(2021–22)": {"a": a_tr, "b": b_tr}},
      "위험등급": {"낮음": "p < 0.10", "보통": "0.10 ≤ p < 0.25", "높음": "0.25 ≤ p < 0.50", "매우 높음": "p ≥ 0.50"},
      "층수3_정의": {"1층": "지상층수 1", "2~5층": "지상층수 2~5", "6층 이상": "지상층수 6 이상"},
      "주거유형_정의": "장소_소 14개를 6군으로 묶음(3단계 TYPE_MAP과 같음)", "구조군_정의": "C 자료 구조_조를 7군으로 묶은 값(전처리 단계 대응표)",
      "평가(2024 시험, D1 대전 제외, 시군구 군집 부트스트랩 2,000회)": {r["지표"]: [r["값"], r["하한"], r["상한"]] for _, r in tab[tab["모형"] == "정수 점수표"].iterrows()},
      "출처": "4_머신러닝/05_해석_SHAP_EBM_점수표.ipynb"}
mt.save_json(v1, CFG / "V1_M1점수표.json")
print("저장: 결과_표/V1_M1점수표_범주별점수.csv, 결과_표/V1_M1점수표_점수별확률.csv, 설정/V1_M1점수표.json")
"""),
("code", r"""
# 그림: 점수표
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
t = PTS.copy()
t["이름"] = t["변수"].str.replace("층수3", "층수") + " · " + t["범주"]
yy = np.arange(len(t))[::-1]
ax.barh(yy, t["점수"], color=[{"구조군": ORANGE, "층수3": BLUE, "주거유형": AQUA}[v] for v in t["변수"]])
for y_, s_ in zip(yy, t["점수"]):
    ax.text(s_ + 0.1, y_, f"{s_}", va="center", fontsize=8, color=INK2)
ax.set_yticks(yy, t["이름"])
ax.set_xlabel("점수(1점 = 로그 오즈 0.25)")
ax.set_title("M1 정수 점수표: 범주별 점수\n(다른 항목이 같을 때의 점수 · 주거유형끼리 위험 비교 아님)")
style(ax)
ax = axes[1]
st = SCORE_TAB
ax.plot(st["총점"], st["예측 확대 확률(2023 보정, 주)"] * 100, color=INK, lw=1.8, label="점수표 예측(2023 보정)")
obs = pd.DataFrame({"s": s_te, "y": te["확대"].to_numpy()}).groupby("s")["y"].agg(["mean", "size"])
ax.scatter(obs.index, obs["mean"] * 100, s=np.clip(obs["size"] / 15, 6, 120), color=ORANGE, alpha=0.7, label="2024 시험 관측 확대율(원 크기=건수)")
for th, c in [(10, AQUA), (25, YELLOW), (50, RED)]:
    ax.axhline(th, color=c, lw=0.8, ls="--")
ax.set_xlabel("총점")
ax.set_ylabel("확대 확률(%)")
ax.set_title("총점별 예측 확대 확률과 2024 관측")
ax.legend(frameon=False, fontsize=8, loc="upper left")
style(ax, "both")
fig.tight_layout()
save(fig, "F05f_M1_점수표.png")
"""),
("md", r"""
## 정리
- 해석은 모두 연관이다. 같은 자료에서 3단계가 강건으로 판정한 구조·층수 범주의 방향이 예측 모형에서도 같았다(독립 확인은 아님). 크기는 지역·연도를 넣지 않은 예측 모형이라 다르며, 요인 크기와 판정은 3단계 값을 따른다.
- 층수가 가장 큰 기여를 보이고, 구조와 주거유형의 몫은 재표본·알고리즘에 따라 바뀐다(층수·구조와 얽혀 있음).
- 지하층은 예측에는 쓰지만 요인으로 제시하지 않는다(3단계 '불분명', 여기서는 지역·연도를 보정하지 않은 값).
- 점수표는 현장에서 쓸 수 있게 단순화한 시제품이다. 총점 예: 조적계·1층·단독 = 2+6+2 = 10점(높음), 철근콘크리트계·6층 이상·아파트 = 0+0+2 = 2점(낮음). 성능은 위 2024 시험 평가 표를 기준으로 하고, 실제 점검 적용 전에는 유성구 건물 목록에서의 분포·검증이 필요하다.
"""),
]

if __name__ == "__main__":
    print(build(cells, "05_해석_SHAP_EBM_점수표.ipynb"))
