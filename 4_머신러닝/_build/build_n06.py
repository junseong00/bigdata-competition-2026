"""노트북 06: 분할 (b) 확장 변수(A 결합 2021–2023), 분할 (c) 최소 변수(C 자료 2021–2025)."""
from nbhelp4 import build

cells = [
("md", r"""
# 06. 분할 (b) 확장 변수 · 분할 (c) 최소 변수

**(b) 확장 변수 모형** — A 자료가 결합된 2021–2023년 행. 2021–22 학습 / 2023 **준시험**(2023은 (a)에서 모형 선택에 쓴 해), 대전 제외.
- 더하는 건물·위치 정보(P): 연면적, 건물상태(사용중·공가·공사·철거 중), 방화관리대상, 화재보험의무대상, 구조 양식(구조_식), 지붕(구조_즙), 소방서 거리.
  이 값들은 화재조사서에 적힌 기록이고 2021–2023에만 있다. 점검 대상 선정에 쓰려면 건축물대장·빈집 목록·소방서 위치 같은 사전 자료로 다시 만들어야 한다(3단계와 같은 주의).
- M2확장은 기상(기온·습도·풍속, S)을 더한다. M3확장(대응 기록 R과 도착 소요 시간을 더함)은 **참고: 사후 기록을 넣으면 생기는 겉보기 성능(정책·화면에 쓰지 않음)**이다.
- 학습 자료는 분할 (a)의 학습 자료와 같다(2021–22의 모든 행이 A 결합). 그래서 기본 모형(M0·M1·M2·M3)은 노트북 03에서 고정한 (a) 모형을 그대로 쓰고, 확장 모형만 2021–22 시간 순서 교차검증으로 새로 튜닝한다.
- **주의**: (b)의 시험 연도 2023은 (a)에서 검증 연도로 썼다. 확장 모형의 설정은 2023을 보지 않고 정했지만, 기본 모형의 2023 성능은 이미 본 값이다. 검증 연도가 따로 없어 확률 보정은 하지 않는다(원 확률).

**(c) 최소 변수 모형** — C 자료 변수만(층수·구조·지하층·발화요인·착화물·계절), 2021–24 학습 / 2025 시험.
- 2025년에는 주거유형·지역·접수시각이 없다. 그래서 M0는 주거유형 대신 **층수군별 평균 확대율**로 바꾸고, 시간대는 넣지 않는다. 대전을 가를 수 없어 전국 전체다.
- 튜닝은 2021–24 안의 시간 순서 교차검증(2023H2·2024H1·2024H2를 차례로 검증). 구간은 지역이 없어 **행 부트스트랩** 2,000회.
- 이 갈래는 C 자료만 쓰므로 A·B 결합(순서보정)의 영향을 받지 않는다. 2025년의 '동일내용' 행(작은 반복 화재)을 뺀 결과도 함께 본다.
- (a)와 변수·표본이 달라 (a)의 수치와 직접 비교하지 않는다. 구간은 행 부트스트랩이라 군집 부트스트랩보다 좁게 나온다.
- 2025년에는 지하층 기록 방식이 달라졌다('미상'이 2024년 16.0% → 2025년 2.6%, C1 기준). 지하층이 든 모형의 2025 값에는 이 변화가 섞여 있다.
"""),
("code", r"""
import joblib
cfg = mt.load_json(CFG / "최종설정_분할a.json")
assert mt.sha256_file(CFG / "최종설정_분할a.json") == (CFG / "최종설정_분할a.sha256").read_text().strip()
A_MODELS = {}
for k, r in cfg["모형"].items():                                   # 고정한 (a) 모형 파일의 SHA-256을 확인하고 읽는다
    assert mt.sha256_file(ML_DIR / r["파일"]) == r["파일_SHA256"], f"모형 파일이 바뀌었습니다: {r['파일']}"
    A_MODELS[k] = joblib.load(ML_DIR / r["파일"])
LOG = BUILD / "tuning_bc.log"
OUT = CFG / "튜닝_분할bc.json"
TUNE = mt.load_json(OUT) if OUT.exists() else {}
def run_tune(tag, d_train, fs, algo, n):
    key = f"{tag}/{fs}/{algo}"
    cols = mt.feature_cols(fs, algo)
    best, val, hist, sec = mt.tune(algo, cols, d_train, d_train["확대"].to_numpy(), n_trials=n, seed=SEED, log_path=LOG, tag=key)
    d0 = hist.loc[hist["number"] == 0].iloc[0]
    TUNE[key] = {"특성": cols, "params": best, "CV_logloss": float(val), "기본값_CV_logloss": float(d0["value"]), "시도": n, "초": round(sec, 1)}
    mt.save_json(TUNE, OUT)
    print(f"{key:24s} {sec:5.0f}s CV logloss {val:.4f} (기본값 {d0['value']:.4f})", flush=True)
    return key
def label(key):
    s, fs, a = key.split("/")
    return f"{fs}·{mt.ALGO_NAME[a]}"
"""),
("md", "## (b) 확장 변수"),
("code", r"""
pb = {s: mt.split_b(d) for s, d in {"D1": D1, "D_main": D_main}.items()}
pa = {s: mt.split_a(d) for s, d in {"D1": D1, "D_main": D_main}.items()}
for s in pb:   # (b) 학습 = (a) 학습 확인
    assert set(pb[s]["학습"]["조사서번호"]) == set(pa[s]["학습"]["조사서번호"])
    assert set(pb[s]["시험"]["조사서번호"]) == set(pa[s]["검증"]["조사서번호"])
print("확인: (b)의 학습·시험 행 = (a)의 학습·검증 행")
miss = pd.DataFrame({c: [pb["D1"]["학습"][c].isna().mean(), pb["D1"]["시험"][c].isna().mean()] for c in mt.PX_TREE + mt.SX_TREE + ["도착소요"]},
                    index=["학습 결측률", "시험 결측률"]).T
display(miss.round(4))
t0 = time.time()
for s, fs in [("D1", "M1확장"), ("D_main", "M2확장"), ("D_main", "M3확장")]:
    for algo, n in [("logit", 20), ("lgbm", 25)]:
        if f"b_{s}/{fs}/{algo}" not in TUNE:
            run_tune(f"b_{s}", pb[s]["학습"], fs, algo, n)
        else:
            print(f"b_{s}/{fs}/{algo}: 설정/튜닝_분할bc.json의 기존 튜닝 결과를 씀(다시 튜닝하지 않음)")
print(f"튜닝 {time.time()-t0:.0f}s")
"""),
("code", r"""
PB = {}
for s, fs in [("D1", "M1확장"), ("D_main", "M2확장"), ("D_main", "M3확장")]:
    for algo in ["logit", "lgbm"]:
        r = TUNE[f"b_{s}/{fs}/{algo}"]
        tr = pb[s]["학습"]
        m = mt.FireModel(algo, r["특성"], r["params"], SEED).fit(tr, tr["확대"].to_numpy())
        PB[f"{s}/{fs}/{algo}"] = m.predict(pb[s]["시험"])
        joblib.dump(m, MOD / f"분할b__{s}__{fs}__{algo}.joblib")
for k in ["D1/M0/m0", "D1/M1/logit", "D1/M1/lgbm", "D_main/M0/m0", "D_main/M1/logit", "D_main/M1/lgbm", "D_main/M2/logit", "D_main/M2/lgbm",
          "D_main/M3/logit", "D_main/M3/lgbm"]:
    PB[k] = A_MODELS[k].predict(pb[k.split("/")[0]]["시험"])          # 원 확률(보정 없음)
pairs = {"D1": [("D1/M1확장/logit", "D1/M1/logit"), ("D1/M1확장/lgbm", "D1/M1/lgbm"), ("D1/M1확장/lgbm", "D1/M1확장/logit"), ("D1/M1확장/logit", "D1/M0/m0")],
         "D_main": [("D_main/M2확장/logit", "D_main/M2/logit"), ("D_main/M2확장/lgbm", "D_main/M2/lgbm"), ("D_main/M3확장/logit", "D_main/M3/logit"),
                    ("D_main/M3확장/lgbm", "D_main/M3/lgbm"), ("D_main/M2확장/lgbm", "D_main/M2확장/logit")]}
rt, rd = [], []
for s in ["D1", "D_main"]:
    te = pb[s]["시험"]
    keys = [k for k in PB if k.startswith(s + "/")]
    tab, dif = mt.bootstrap(te["확대"].to_numpy(), {k: PB[k] for k in keys}, groups=te["시군구ID"], B=2000, seed=SEED, pairs=pairs[s])
    tab.insert(0, "표본", s)
    dif.insert(0, "표본", s)
    rt.append(tab)
    rd.append(dif)
    w = mt.wide_ci(tab.drop(columns="표본"), metrics=["AP", "ROC_AUC", "Brier", "포착10", "포착20", "O/E"])
    w.index = [label(k) for k in w.index]
    print(f"== (b) 2023 시험(대전 제외), 표본 {s}: {len(te):,}건, 확대율 {te['확대'].mean()*100:.1f}% | 원 확률")
    display(w)
T06a = pd.concat(rt, ignore_index=True)
T06a_d = pd.concat(rd, ignore_index=True)
save_table(T06a, "T06a_분할b_시험지표_2023.csv")
save_table(T06a_d, "T06a_분할b_모형간차이_2023.csv")
dd = T06a_d[T06a_d["지표"].isin(["AP", "ROC_AUC", "Brier", "포착20"])].copy()
dd["표기"] = [f"{v:+.3f} ({lo:+.3f}~{hi:+.3f})" for v, lo, hi in zip(dd["차이"], dd["하한"], dd["상한"])]
dd["비교이름"] = [f"{label(a)} − {label(b)}" for a, b in zip(dd["A"], dd["B"])]
display(dd.pivot_table(index=["표본", "비교이름"], columns="지표", values="표기", aggfunc="first", sort=False))
"""),
("code", r"""
# (b) 확장 변수의 기여: M1확장 로지스틱 오즈비와 LightGBM SHAP 중요도
mb = joblib.load(MOD / "분할b__D1__M1확장__logit.joblib")
coef, b0 = mt.logit_refcoded(mb, ref={**mt.REF, "건물상태3": "사용중", "방화관리": "N", "보험의무": "N", "구조식": "양식(옥)", "구조즙": "슬라브가",
                                       "연면적구간": "200~500㎡", "소방서거리구간": "2km 이하"})
T06b = coef[coef["변수"].isin(mt.PX_LOGIT)].copy()
display(T06b.round(3))
save_table(T06b, "T06b_분할b_확장변수_오즈비.csv")
ml = joblib.load(MOD / "분할b__D1__M1확장__lgbm.joblib")
sv, _ = mt.tree_shap(ml, pb["D1"]["시험"])
T06c = sv.abs().mean().sort_values(ascending=False).rename("평균 |SHAP|").reset_index().rename(columns={"index": "특성"})
display(T06c.round(4))
save_table(T06c, "T06c_분할b_M1확장_SHAP중요도.csv")
"""),
("md", "## (c) 최소 변수 (C 자료만, 2025 시험)"),
("code", r"""
pc_ = {s: mt.split_c(d) for s, d in {"C1": C1, "C_main": C_main}.items()}
t0 = time.time()
for s, fs in [("C1", "M1c"), ("C_main", "M1c"), ("C_main", "M2c")]:
    for algo, n in [("logit", 20), ("lgbm", 25)]:
        if f"c_{s}/{fs}/{algo}" not in TUNE:
            run_tune(f"c_{s}", pc_[s]["학습"], fs, algo, n)
        else:
            print(f"c_{s}/{fs}/{algo}: 설정/튜닝_분할bc.json의 기존 튜닝 결과를 씀(다시 튜닝하지 않음)")
print(f"튜닝 {time.time()-t0:.0f}s")
PC = {}
for s in ["C1", "C_main"]:
    tr = pc_[s]["학습"]
    m0 = mt.GroupMean("층수군").fit(tr, tr["확대"])
    PC[f"{s}/M0c/m0"] = m0.predict(pc_[s]["시험"])
for s, fs in [("C1", "M1c"), ("C_main", "M1c"), ("C_main", "M2c")]:
    for algo in ["logit", "lgbm"]:
        r = TUNE[f"c_{s}/{fs}/{algo}"]
        tr = pc_[s]["학습"]
        m = mt.FireModel(algo, r["특성"], r["params"], SEED).fit(tr, tr["확대"].to_numpy())
        PC[f"{s}/{fs}/{algo}"] = m.predict(pc_[s]["시험"])
        joblib.dump(m, MOD / f"분할c__{s}__{fs}__{algo}.joblib")
ALGO_C = {**mt.ALGO_NAME, "m0": "M0c(층수군 평균)"}
def label_c(key):
    s, fs, a = key.split("/")
    return f"{fs}·{ALGO_C[a]}"
pairs = {"C1": [("C1/M1c/logit", "C1/M0c/m0"), ("C1/M1c/lgbm", "C1/M0c/m0"), ("C1/M1c/lgbm", "C1/M1c/logit")],
         "C_main": [("C_main/M1c/logit", "C_main/M0c/m0"), ("C_main/M2c/logit", "C_main/M1c/logit"), ("C_main/M2c/lgbm", "C_main/M1c/lgbm"),
                    ("C_main/M2c/lgbm", "C_main/M2c/logit")]}
rt, rd = [], []
for subset in ["전체", "동일내용 제외"]:
    for s in ["C1", "C_main"]:
        te = pc_[s]["시험"]
        keep = np.ones(len(te), bool) if subset == "전체" else ~te["동일내용_다른조사서"].to_numpy(dtype=bool)
        keys = [k for k in PC if k.startswith(s + "/")]
        tab, dif = mt.bootstrap(te["확대"].to_numpy()[keep], {k: PC[k][keep] for k in keys}, groups=None, B=2000, seed=SEED, pairs=pairs[s])
        for t_ in (tab, dif):
            t_.insert(0, "표본", s)
            t_.insert(0, "시험자료", subset)
        rt.append(tab)
        rd.append(dif)
        w = mt.wide_ci(tab.drop(columns=["시험자료", "표본"]), metrics=["AP", "ROC_AUC", "Brier", "포착10", "포착20", "O/E"])
        w.index = [label_c(k) for k in w.index]
        print(f"== (c) 2025 시험 [{subset}] 표본 {s}: {int(keep.sum()):,}건, 확대율 {te['확대'].to_numpy()[keep].mean()*100:.1f}% | 원 확률, 행 부트스트랩")
        display(w)
T06d = pd.concat(rt, ignore_index=True)
T06d_d = pd.concat(rd, ignore_index=True)
save_table(T06d, "T06d_분할c_시험지표_2025.csv")
save_table(T06d_d, "T06d_분할c_모형간차이_2025.csv")
dd = T06d_d[T06d_d["지표"].isin(["AP", "ROC_AUC", "Brier", "포착20"])].copy()
dd["표기"] = [f"{v:+.3f} ({lo:+.3f}~{hi:+.3f})" for v, lo, hi in zip(dd["차이"], dd["하한"], dd["상한"])]
dd["비교이름"] = [f"{label_c(a)} − {label_c(b)}" for a, b in zip(dd["A"], dd["B"])]
display(dd.pivot_table(index=["시험자료", "표본", "비교이름"], columns="지표", values="표기", aggfunc="first", sort=False))
"""),
("code", r"""
# (c) 연도별 안정성: 같은 C 변수 모형(2021–24 학습)의 학습 연도별 적합도와 2025 시험 — 참고(학습 연도 값은 표본 안 값)
rows = []
for s, k in [("C1", "C1/M1c/logit"), ("C_main", "C_main/M2c/logit")]:
    m = joblib.load(MOD / f"분할c__{s}__{k.split('/')[1]}__logit.joblib")
    d = C1 if s == "C1" else C_main
    for yr, g in d.groupby("연도", observed=True):
        p = m.predict(g)
        y = g["확대"].to_numpy()
        rows.append({"표본": s, "모형": label_c(k), "연도": yr, "구분": "시험" if yr == "2025" else "학습(표본 안)", "화재": len(g),
                     "확대율": y.mean(), "평균예측": p.mean(), "AP": mt.average_precision(y, p), "ROC_AUC": mt.roc_auc(y, p), "O/E": y.sum() / p.sum()})
T06e = pd.DataFrame(rows)
display(T06e.round(3))
save_table(T06e, "T06e_분할c_연도별.csv")
"""),
("code", r"""
# 그림: (b) 확장 변수와 (c) 2025 시험의 AP 비교
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, tab, lab, title, keys in [
    (axes[0], T06a, label, "(b) 2023 시험: 기본 vs 확장 변수", ["D1/M0/m0", "D1/M1/logit", "D1/M1확장/logit", "D1/M1/lgbm", "D1/M1확장/lgbm",
                                                         "D_main/M2/logit", "D_main/M2확장/logit", "D_main/M2/lgbm", "D_main/M2확장/lgbm", "D_main/M3확장/lgbm"]),
    (axes[1], T06d[T06d["시험자료"] == "전체"], label_c, "(c) 2025 시험: C 자료 변수만", ["C1/M0c/m0", "C1/M1c/logit", "C1/M1c/lgbm", "C_main/M0c/m0",
                                                                               "C_main/M1c/logit", "C_main/M2c/logit", "C_main/M2c/lgbm"])]:
    t = tab[tab["지표"] == "AP"].set_index("모형").loc[keys]
    yy = np.arange(len(keys))[::-1]
    col = [BLUE if k.split("/")[0] in ("D1", "C1") else ORANGE for k in keys]
    ax.errorbar(t["값"], yy, xerr=[t["값"] - t["하한"], t["상한"] - t["값"]], fmt="none", ecolor=GRAY, lw=1.3)
    ax.scatter(t["값"], yy, c=col, s=22, zorder=3)
    ax.set_yticks(yy, [f"[{k.split('/')[0]}] {lab(k)}" for k in keys], fontsize=8)
    ax.set_xlabel("AP (95% 부트스트랩 구간)")
    ax.set_title(title)
    style(ax)
fig.tight_layout()
save(fig, "F06a_분할bc_AP.png")
"""),
("md", r"""
## 정리
- (b)는 '건물 정보를 더 알면 얼마나 나아지나'를 2023 **준시험**(모형 선택에 쓴 해)에서, (c)는 'C 자료 변수만으로 만든 모형이 다음 해(2025)에도 비슷하게 작동하나'를 본다. 수치는 위 표가 기준이다.
- M3확장은 참고: 사후 기록을 넣으면 생기는 겉보기 성능이며 정책·화면에 쓰지 않는다.
- (c)는 (a)와 변수·표본이 달라 수치를 직접 비교하지 않는다. 행 부트스트랩이라 구간이 좁게 나온다.
- (b)의 확장 변수는 조사서 기록이며 2021–2023에만 있다. 실제 점검 입력으로 쓰려면 같은 정보를 사전 자료(건축물대장 등)로 확보해야 한다.
"""),
]

if __name__ == "__main__":
    print(build(cells, "06_분할bc_확장변수_최소변수.ipynb"))
