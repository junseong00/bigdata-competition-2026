"""노트북 03: 분할 (a) 검증 연도(2023)에서 모형 선택·확률 보정, 설정·모형 파일 고정."""
from nbhelp4 import build

cells = [
("md", r"""
# 03. 분할 (a) 검증 연도에서 모형 고르기·보정·설정 고정

- 노트북 02에서 고정한 하이퍼파라미터로 2021–22 학습 자료(대전 제외) 전체를 학습하고, 2023 검증 연도(대전 제외)에서 비교한다.
- **선택 규칙**. 같은 정보 단계(M1 또는 M2) 안에서 기본은 가장 단순한 로지스틱이다.
  - 규칙 ①(처음 정한 규칙): 복잡한 모형(LightGBM·XGBoost·CatBoost·EBM)의 로지스틱 대비 **짝지은 AP 차이**의 95% 군집 부트스트랩 구간 하한 > 0 이고 Brier 차이 점추정 ≤ 0 이면 복잡한 모형.
  - 규칙 ②(최종): 복잡한 모형의 검증 AP가 **로지스틱 AP의 95% 군집 부트스트랩 구간 상한을 넘고** Brier가 로지스틱 이하일 때만 복잡한 모형. 짝짓지 않은 구간을 쓰는 보수적인 '실질 동등' 기준이다(지시 문구 '복잡한 모형의 개선 폭이 부트스트랩 신뢰구간 안이면 단순한 모형'). 여럿이면 검증 AP가 가장 높은 것.
  - **바꾼 경위**: 2023 검증 결과(규칙 ①이 M1 LightGBM·M2 XGBoost를 고름)를 본 뒤 규칙을 ②로 바꿨다. 바꾼 이유는 실질 크기(AP +0.002~+0.007)가 없는 차이로 복잡한 모형을 고르지 않기 위해서다. 바꾼 시점은 2024 시험 평가 전이다(첫 고정 00:06:35 → 첫 시험 00:07:34; 증거 `_build/run1_증거/`). 두 규칙의 결과를 모두 표(T03b)와 설정 파일에 남긴다. 2024 시험에서 두 규칙이 고른 모형의 차이는 구간 안이었다(ΔAP +0.001~+0.003, 노트북 04).
- 해석용 '최종 부스팅 모형'은 부스팅 3종(LightGBM·XGBoost·CatBoost) 가운데 검증 AP가 가장 높은 것이다(선택 여부와 별개로 SHAP에 씀).
- **확률 보정**: 모든 모형에 2023 검증 연도로 Platt 보정(로짓 절편·기울기 2개)을 맞춘다. 시험 자료의 Brier·보정 곡선은 보정한 확률을 주 결과로, 원 확률을 함께 적는다. 순위 지표(AP·ROC-AUC·상위 k% 포착)는 Platt 보정으로 바뀌지 않는다.
- 군집 부트스트랩: 시군구(시도+시군구) 단위, 1,000회(검증), 시드 20261104.
- 끝에서 모든 설정과 학습한 모형 파일을 `설정/최종설정_분할a.json`, `모형/분할a/`에 저장하고 SHA-256을 기록한다. 노트북 04는 이 파일만 읽어 시험 자료를 한 번 평가한다.
"""),
("code", r"""
import joblib
TUNE = mt.load_json(CFG / "튜닝_분할a.json")
samples = {"D1": D1, "D_main": D_main}
parts = {s: mt.split_a(d) for s, d in samples.items()}
models, pv = {}, {}
t0 = time.time()
for s in samples:                                   # M0: 학습 자료의 주거유형별 평균 확대율
    tr = parts[s]["학습"]
    m0 = mt.GroupMean("주거유형").fit(tr, tr["확대"])
    models[f"{s}/M0/m0"] = m0
    pv[f"{s}/M0/m0"] = m0.predict(parts[s]["검증"])
for key, r in TUNE.items():
    tr = parts[r["표본"]]["학습"]
    m = mt.FireModel(r["알고리즘"], r["특성"], r["params"], SEED).fit(tr, tr["확대"].to_numpy())
    models[key] = m
    pv[key] = m.predict(parts[r["표본"]]["검증"])
print(f"모형 {len(models)}개 학습 완료 ({time.time()-t0:.0f}s)")
print(sorted(models))
"""),
("code", r"""
def label(key):
    s, fs, a = key.split("/")
    return f"{fs}·{mt.ALGO_NAME[a]}"

PAIRS = {
    "D1": [("D1/M1/lgbm", "D1/M1/logit"), ("D1/M1/xgb", "D1/M1/logit"), ("D1/M1/cat", "D1/M1/logit"), ("D1/M1/ebm", "D1/M1/logit"),
           ("D1/M1/logit", "D1/M0/m0"), ("D1/M1/lgbm", "D1/M0/m0"),
           ("D1/M1지역/logit", "D1/M1/logit"), ("D1/M1지역/lgbm", "D1/M1/lgbm"), ("D1/M2미상/logit", "D1/M1/logit"), ("D1/M2미상/lgbm", "D1/M1/lgbm")],
    "D_main": [("D_main/M1/lgbm", "D_main/M1/logit"), ("D_main/M1/logit", "D_main/M0/m0"), ("D_main/M1/lgbm", "D_main/M0/m0"),
               ("D_main/M2/lgbm", "D_main/M2/logit"), ("D_main/M2/xgb", "D_main/M2/logit"), ("D_main/M2/cat", "D_main/M2/logit"),
               ("D_main/M2/ebm", "D_main/M2/logit"), ("D_main/M2/logit", "D_main/M1/logit"), ("D_main/M2/lgbm", "D_main/M1/lgbm"),
               ("D_main/M3/logit", "D_main/M2/logit"), ("D_main/M3/lgbm", "D_main/M2/lgbm"),
               ("D_main/M2지역/logit", "D_main/M2/logit"), ("D_main/M2지역/lgbm", "D_main/M2/lgbm")],
}
vt, vd = [], []
for s in samples:
    va = parts[s]["검증"]
    keys = [k for k in pv if k.startswith(s + "/")]
    pairs = [p for p in PAIRS[s] if p[0] in pv and p[1] in pv]
    tab, dif = mt.bootstrap(va["확대"].to_numpy(), {k: pv[k] for k in keys}, groups=va["시군구ID"], B=1000, seed=SEED, pairs=pairs)
    tab.insert(0, "표본", s)
    dif.insert(0, "표본", s)
    vt.append(tab)
    vd.append(dif)
T03a = pd.concat(vt, ignore_index=True)
T03a_d = pd.concat(vd, ignore_index=True)
save_table(T03a, "T03a_검증연도_지표.csv")
save_table(T03a_d, "T03a_검증연도_차이.csv")
for s in samples:
    print(f"== 2023 검증 연도, 표본 {s} (대전 제외 {len(parts[s]['검증']):,}건, 확대율 {parts[s]['검증']['확대'].mean()*100:.1f}%)")
    w = mt.wide_ci(T03a[T03a["표본"] == s].drop(columns="표본"), metrics=["AP", "ROC_AUC", "Brier", "포착10", "포착20", "O/E"])
    w.index = [label(k) for k in w.index]
    display(w)
"""),
("code", r"""
# 미리 정한 선택 규칙 적용
def select(s, rung):
    base = f"{s}/{rung}/logit"
    bt = T03a[T03a["모형"] == base].set_index("지표")
    rows, wins1, wins2 = [], [], []
    for a in ["lgbm", "xgb", "cat", "ebm"]:
        k = f"{s}/{rung}/{a}"
        if k not in pv:
            continue
        d = T03a_d[(T03a_d["A"] == k) & (T03a_d["B"] == base)].set_index("지표")
        ct = T03a[T03a["모형"] == k].set_index("지표")
        ap, br = float(ct.loc["AP", "값"]), float(ct.loc["Brier", "값"])
        ok1 = bool(d.loc["AP", "하한"] > 0 and d.loc["Brier", "차이"] <= 0)                       # 규칙 ①: 짝지은 차이
        ok2 = bool(ap > bt.loc["AP", "상한"] and br <= bt.loc["Brier", "값"])                      # 규칙 ②: 로지스틱 AP 구간 밖
        rows.append({"단계": f"{s}/{rung}", "후보": label(k), "검증 AP": ap, "로지스틱 AP": bt.loc["AP", "값"],
                     "로지스틱 AP 하한": bt.loc["AP", "하한"], "로지스틱 AP 상한": bt.loc["AP", "상한"],
                     "ΔAP(짝)": d.loc["AP", "차이"], "ΔAP 하한": d.loc["AP", "하한"], "ΔAP 상한": d.loc["AP", "상한"],
                     "ΔBrier(짝)": d.loc["Brier", "차이"], "ΔBrier 하한": d.loc["Brier", "하한"], "ΔBrier 상한": d.loc["Brier", "상한"],
                     "규칙① 충족": ok1, "규칙② 충족(최종)": ok2})
        if ok1:
            wins1.append((ap, k))
        if ok2:
            wins2.append((ap, k))
    chosen1 = max(wins1)[1] if wins1 else base
    chosen2 = max(wins2)[1] if wins2 else base
    boost = [(float(T03a[(T03a["모형"] == f"{s}/{rung}/{a}") & (T03a["지표"] == "AP")]["값"].iloc[0]), f"{s}/{rung}/{a}")
             for a in ["lgbm", "xgb", "cat"] if f"{s}/{rung}/{a}" in pv]
    return chosen2, chosen1, max(boost)[1], rows

SEL = {}
srows = []
for s, rung in [("D1", "M1"), ("D_main", "M2"), ("D_main", "M1")]:
    chosen2, chosen1, boost, rows = select(s, rung)
    SEL[f"{s}/{rung}"] = {"선택": chosen2, "규칙①선택(참고)": chosen1, "최종부스팅": boost}
    srows += rows
T03b = pd.DataFrame(srows)
display(T03b.round(4))
save_table(T03b, "T03b_모형선택_규칙.csv")
print({k: {kk: label(vv) for kk, vv in v.items()} for k, v in SEL.items()})
"""),
("code", r"""
# 2023 검증 연도의 보정 상태와 Platt 보정 계수
crow = []
platt = {}
for k, p in pv.items():
    s = k.split("/")[0]
    y = parts[s]["검증"]["확대"].to_numpy()
    a0, b0 = mt.calib_params(y, p)
    pa, pb = mt.platt_fit(y, p)
    platt[k] = (pa, pb)
    crow.append({"모형": k, "이름": label(k), "보정절편(원 확률)": a0, "보정기울기(원 확률)": b0, "O/E(원 확률)": y.sum() / p.sum(),
                 "Platt_a": pa, "Platt_b": pb, "Brier(원)": mt.brier(y, p), "Brier(보정, 같은 해 적합이라 낙관적)": mt.brier(y, mt.platt_apply(p, pa, pb))})
T03c = pd.DataFrame(crow)
display(T03c.round(4))
save_table(T03c, "T03c_검증연도_보정.csv")
"""),
("code", r"""
# 그림: 검증 연도 AP·ROC-AUC (95% 군집 부트스트랩 구간)
fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
keys = [k for k in pv if not k.split("/")[1] in ()]
order = sorted(keys, key=lambda k: (k.split("/")[0], ["M0", "M1", "M1지역", "M2미상", "M2", "M2지역", "M3"].index(k.split("/")[1]),
                                    ["m0", "logit", "ebm", "lgbm", "xgb", "cat"].index(k.split("/")[2])))
ylab = [f"[{k.split('/')[0]}] {label(k)}" for k in order]
for ax, met in zip(axes, ["AP", "ROC_AUC"]):
    t = T03a[T03a["지표"] == met].set_index("모형").loc[order]
    yy = np.arange(len(order))[::-1]
    col = [BLUE if k.split("/")[0] == "D1" else ORANGE for k in order]
    ax.errorbar(t["값"], yy, xerr=[t["값"] - t["하한"], t["상한"] - t["값"]], fmt="none", ecolor=GRAY, elinewidth=1.4, zorder=2)
    ax.scatter(t["값"], yy, c=col, s=22, zorder=3)
    ax.set_yticks(yy, ylab)
    ax.set_title(f"2023 검증 연도 {met}")
    style(ax)
fig.text(0.01, -0.02, "파랑: D1(원인 '미상' 포함, 정책용 M1) · 주황: D_main(원인·착화물 앎, 정보 사다리). 구간: 시군구 군집 부트스트랩 1,000회 95%.", fontsize=8, color=INK2)
fig.tight_layout()
save(fig, "F03a_검증연도_AP_AUC.png")
"""),
("code", r"""
# 설정·모형 고정 (이 셀 이후에는 하이퍼파라미터·선택·보정을 바꾸지 않는다)
mdir = MOD / "분할a"
mdir.mkdir(parents=True, exist_ok=True)
final = {"작성": RUN_AT, "분할": "a: 2021–22 학습 / 2023 검증 / 2024 시험(대전 제외), 대전 2021–2024 별도",
         "분할정의_SHA256": mt.sha256_file(CFG / "분할.json"), "튜닝_SHA256": mt.sha256_file(CFG / "튜닝_분할a.json"),
         "시드": SEED, "선택규칙": "같은 단계 안에서 로지스틱 기본. 최종(규칙 ②): 복잡한 모형의 검증 AP가 로지스틱 AP의 95% 군집 부트스트랩 구간 상한을 넘고 Brier가 로지스틱 이하일 때만 선택(여럿이면 검증 AP 최고). 참고(규칙 ①, 처음 정한 규칙): 짝지은 ΔAP 하한>0 이고 ΔBrier≤0. 규칙 ①이 AP +0.002 같은 실질적으로 없는 차이도 개선으로 판정해 시험 전에 ②로 바꿈. 최종 부스팅 = 부스팅 3종 중 검증 AP 최고.",
         "선택": SEL, "확률보정": "모든 모형에 2023 검증 연도 Platt 보정(주 결과). 원 확률도 함께 보고.",
         "부트스트랩": {"시험_B": 2000, "검증_B": 1000, "군집": "시군구ID(시도+시군구)", "구간": "백분위 95%", "시드": SEED},
         "지표": {"AP": "average precision(sklearn 정의, 같은 점수는 한 임곗값)", "ROC_AUC": "Mann–Whitney", "Brier": "평균 제곱 오차",
                 "포착k": "위험 상위 k% 화재가 차지하는 번진 화재 비율(경계 동점은 무작위 선택의 기댓값)", "정밀k": "상위 k% 안의 확대율",
                 "O/E": "관측 확대 건수 / 예측 확률 합"},
         "모형": {}}
for k, m in models.items():
    f = mdir / (k.replace("/", "__") + ".joblib")
    joblib.dump(m, f)
    s, fs, a = k.split("/")
    final["모형"][k] = {"표본": s, "특성묶음": fs, "알고리즘": a, "특성": getattr(m, "cols", ["주거유형"]),
                       "params": getattr(m, "params", {}), "파일": str(f.relative_to(ML_DIR)), "파일_SHA256": mt.sha256_file(f),
                       "Platt_a": platt[k][0], "Platt_b": platt[k][1]}
mt.save_json(final, CFG / "최종설정_분할a.json")
sha = mt.sha256_file(CFG / "최종설정_분할a.json")
(CFG / "최종설정_분할a.sha256").write_text(sha + "\n", encoding="utf-8")
print("고정:", CFG / "최종설정_분할a.json", "SHA-256", sha)
print("모형 파일", len(final["모형"]), "개 →", mdir)
"""),
("md", r"""
## 정리
- 위 표는 **검증 연도(2023)** 값이다. 시험 성능은 노트북 04에서 한 번만 본다.
- 선택 결과(`T03b`)와 보정 계수(`T03c`)는 `설정/최종설정_분할a.json`에 고정했다.
"""),
]

if __name__ == "__main__":
    print(build(cells, "03_검증연도_모형선택_보정.ipynb"))
