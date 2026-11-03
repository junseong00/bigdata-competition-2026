"""노트북 04: 분할 (a) 시험 연도(2024) 평가 — 고정한 설정·모형 파일만 읽어 한 번 평가한다."""
from nbhelp4 import build

cells = [
("md", r"""
# 04. 분할 (a) 시험 평가: 2024년(대전 제외)

- 노트북 03에서 고정한 `설정/최종설정_분할a.json`과 `모형/분할a/`의 모형 파일만 읽는다(SHA-256 확인). 이 노트북에서는 하이퍼파라미터·선택·보정을 바꾸지 않는다.
- 지표: AP(PR-AUC), ROC-AUC, Brier, 위험 상위 10%·20%가 잡아내는 번진 화재 비율(포착률)과 그 안의 확대율(정밀도), O/E(관측/예측 합), 보정 절편·기울기, 보정 곡선, 결정곡선, 주거유형별 성능.
- 구간: 시군구 군집 부트스트랩 2,000회 95% 백분위 구간(시드 20261104). 모형 간 차이는 같은 재표본으로 짝지어 계산한다.
- 확률: Brier·O/E·보정 곡선은 2023 Platt 보정 확률이 주 결과다(원 확률 값도 함께 적음). AP·ROC-AUC·포착률은 보정과 무관하다.
- 2024년은 원천(연간화재통계)이 달라 작은 반복 화재(순서보정·동일내용, 확대율 약 1%)가 20%를 차지한다. 이 행을 뺀 결과를 함께 본다.
- 두 표본: **D1**(원인 '미상' 포함, 정책용 M1 = 점검 때 아는 정보만) / **D_main**(원인·착화물을 아는 화재, 정보 사다리 M0~M3를 같은 행에서 비교).
"""),
("code", r"""
import joblib
FINAL = CFG / "최종설정_분할a.json"
sha = mt.sha256_file(FINAL)
assert sha == (CFG / "최종설정_분할a.sha256").read_text().strip(), "고정 설정 파일이 바뀌었습니다"
cfg = mt.load_json(FINAL)
models = {}
for k, r in cfg["모형"].items():
    f = ML_DIR / r["파일"]
    assert mt.sha256_file(f) == r["파일_SHA256"], f"모형 파일이 바뀌었습니다: {f}"
    models[k] = joblib.load(f)
print("설정 SHA-256 확인:", sha[:16], "… | 모형", len(models), "개 | 선택:", cfg["선택"])
parts = {s: mt.split_a(d) for s, d in {"D1": D1, "D_main": D_main}.items()}
pt, pc = {}, {}
for k, m in models.items():
    s = k.split("/")[0]
    p = m.predict(parts[s]["시험"])
    pt[k] = p
    pc[k] = mt.platt_apply(p, cfg["모형"][k]["Platt_a"], cfg["모형"][k]["Platt_b"])
for s in parts:
    te = parts[s]["시험"]
    print(f"시험 {s}: {len(te):,}건, 번진 {int(te['확대'].sum()):,}건 ({te['확대'].mean()*100:.1f}%), 시군구 {te['시군구ID'].nunique()}개, 작은반복 {int(te['작은반복'].sum()):,}건")

def label(key):
    s, fs, a = key.split("/")
    return f"{fs}·{mt.ALGO_NAME[a]}"
SEL = cfg["선택"]
"""),
("code", r"""
PAIRS = {
    "D1": [("D1/M1/logit", "D1/M0/m0"), ("D1/M1/lgbm", "D1/M0/m0"), ("D1/M1/xgb", "D1/M0/m0"), ("D1/M1/cat", "D1/M0/m0"), ("D1/M1/ebm", "D1/M0/m0"),
           ("D1/M1/lgbm", "D1/M1/logit"), ("D1/M1/xgb", "D1/M1/logit"), ("D1/M1/cat", "D1/M1/logit"), ("D1/M1/ebm", "D1/M1/logit"),
           ("D1/M1지역/logit", "D1/M1/logit"), ("D1/M1지역/lgbm", "D1/M1/lgbm"), ("D1/M2미상/logit", "D1/M1/logit"), ("D1/M2미상/lgbm", "D1/M1/lgbm")],
    "D_main": [("D_main/M1/logit", "D_main/M0/m0"), ("D_main/M1/lgbm", "D_main/M0/m0"), ("D_main/M2/logit", "D_main/M0/m0"), ("D_main/M2/lgbm", "D_main/M0/m0"),
               ("D_main/M1/lgbm", "D_main/M1/logit"), ("D_main/M2/logit", "D_main/M1/logit"), ("D_main/M2/lgbm", "D_main/M1/lgbm"),
               ("D_main/M2/lgbm", "D_main/M2/logit"), ("D_main/M2/xgb", "D_main/M2/logit"), ("D_main/M2/cat", "D_main/M2/logit"), ("D_main/M2/ebm", "D_main/M2/logit"),
               ("D_main/M3/logit", "D_main/M2/logit"), ("D_main/M3/lgbm", "D_main/M2/lgbm"),
               ("D_main/M2지역/logit", "D_main/M2/logit"), ("D_main/M2지역/lgbm", "D_main/M2/lgbm")],
}
B = cfg["부트스트랩"]["시험_B"]
res_t, res_d = [], []
t0 = time.time()
for subset in ["전체", "작은반복 제외"]:
    for s in parts:
        te = parts[s]["시험"]
        keep = np.ones(len(te), bool) if subset == "전체" else ~te["작은반복"].to_numpy()
        keys = [k for k in pc if k.startswith(s + "/")]
        pairs = [p for p in PAIRS[s] if p[0] in pc and p[1] in pc]
        for prob, P in [("보정", pc), ("원", pt)]:
            tab, dif = mt.bootstrap(te["확대"].to_numpy()[keep], {k: P[k][keep] for k in keys}, groups=te["시군구ID"].to_numpy()[keep],
                                    B=B, seed=SEED, pairs=pairs)
            for t_ in (tab, dif):
                t_.insert(0, "확률", prob)
                t_.insert(0, "표본", s)
                t_.insert(0, "시험자료", subset)
            res_t.append(tab)
            res_d.append(dif)
T04a = pd.concat(res_t, ignore_index=True)
T04b = pd.concat(res_d, ignore_index=True)
T04a.insert(4, "이름", T04a["모형"].map(label))
save_table(T04a, "T04a_시험지표_2024.csv")
save_table(T04b, "T04b_시험_모형간차이_2024.csv")
print(f"부트스트랩 완료 {time.time()-t0:.0f}s")
"""),
("code", r"""
def show(subset, s, prob="보정", metrics=("AP", "ROC_AUC", "Brier", "포착10", "포착20", "정밀10", "O/E")):
    t = T04a[(T04a["시험자료"] == subset) & (T04a["표본"] == s) & (T04a["확률"] == prob)].drop(columns=["시험자료", "표본", "확률", "이름"])
    w = mt.wide_ci(t, metrics=list(metrics))
    w.index = [label(k) for k in w.index]
    return w
for subset in ["전체", "작은반복 제외"]:
    for s in parts:
        te = parts[s]["시험"]
        n = len(te) if subset == "전체" else int((~te["작은반복"]).sum())
        print(f"== 2024 시험 [{subset}] 표본 {s}: {n:,}건 | Brier·O/E는 2023 Platt 보정 확률")
        display(show(subset, s))
"""),
("code", r"""
# 짝지은 차이(같은 재표본): 정보 단계·알고리즘·지역·'미상' 범주
d = T04b[(T04b["확률"] == "보정") & T04b["지표"].isin(["AP", "ROC_AUC", "Brier", "포착10", "포착20"])].copy()
d["표기"] = [f"{v:+.3f} ({lo:+.3f}~{hi:+.3f})" for v, lo, hi in zip(d["차이"], d["하한"], d["상한"])]
d["비교이름"] = [f"{label(a)} − {label(b)}" for a, b in zip(d["A"], d["B"])]
for subset in ["전체", "작은반복 제외"]:
    print(f"== [{subset}] 모형 간 차이 (A − B, 95% 군집 부트스트랩 구간)")
    display(d[d["시험자료"] == subset].pivot_table(index=["표본", "비교이름"], columns="지표", values="표기", aggfunc="first", sort=False)
            [["AP", "ROC_AUC", "Brier", "포착10", "포착20"]])
"""),
("code", r"""
# 보정: 원 확률 vs 2023 Platt 보정 확률의 보정 절편·기울기 (시군구 군집 부트스트랩 500회)
def calib_boot(y, p, groups, B=500, seed=SEED):
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(pd.Series(groups).astype(str))
    rows = [np.where(codes == g)[0] for g in range(len(uniq))]
    out = []
    for _ in range(B):
        idx = np.concatenate([rows[g] for g in rng.integers(0, len(uniq), len(uniq))])
        out.append(mt.calib_params(y[idx], p[idx]))
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5], axis=0)

CAL_KEYS = ["D1/M0/m0", "D1/M1/logit", "D1/M1/lgbm", SEL["D1/M1"]["선택"], SEL["D1/M1"]["최종부스팅"],
            "D_main/M0/m0", "D_main/M1/logit", "D_main/M1/lgbm", "D_main/M2/logit", "D_main/M2/lgbm", SEL["D_main/M2"]["선택"], SEL["D_main/M2"]["최종부스팅"], "D_main/M3/lgbm"]
CAL_KEYS = list(dict.fromkeys(CAL_KEYS))
crow = []
for k in CAL_KEYS:
    s = k.split("/")[0]
    te = parts[s]["시험"]
    y = te["확대"].to_numpy()
    for prob, P in [("원", pt), ("보정", pc)]:
        a, b = mt.calib_params(y, P[k])
        ci = calib_boot(y, P[k], te["시군구ID"].to_numpy())
        crow.append({"모형": k, "이름": label(k), "확률": prob, "보정절편": a, "절편 하한": ci[0, 0], "절편 상한": ci[1, 0],
                     "보정기울기": b, "기울기 하한": ci[0, 1], "기울기 상한": ci[1, 1], "평균예측": P[k].mean(), "관측확대율": y.mean()})
T04c = pd.DataFrame(crow)
display(T04c.round(3))
save_table(T04c, "T04c_시험_보정절편기울기.csv")
"""),
("code", r"""
# 그림: 누적 포착 곡선(위험 상위 k%가 잡아내는 번진 화재 비율)
def gains(y, p, grid):
    return [mt.top_k(y, p, g)[0] for g in grid]
grid = np.linspace(0.01, 1, 100)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, s, keys in [(axes[0], "D1", ["D1/M0/m0", "D1/M1/logit", SEL["D1/M1"]["최종부스팅"]]),
                    (axes[1], "D_main", ["D_main/M0/m0", "D_main/M1/logit", "D_main/M2/logit", SEL["D_main/M2"]["최종부스팅"], "D_main/M3/lgbm"])]:
    te = parts[s]["시험"]
    y = te["확대"].to_numpy()
    cols = [GRAY, BLUE, AQUA, ORANGE, PURPLE]
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--", label="무작위")
    for k, c in zip(list(dict.fromkeys(keys)), cols):
        ax.plot(np.r_[0, grid], np.r_[0, gains(y, pc[k], grid)], color=c, lw=1.8, label=label(k) + (" (참고: 사후 기록)" if "/M3/" in k else ""))
    for g in [0.1, 0.2]:
        ax.axvline(g, color=GRID, lw=0.8)
    ax.set_xlabel("위험 상위 비율(화재 기준)")
    ax.set_ylabel("위험 상위 화재에 든 번진 화재 비율")
    ax.set_title(f"2024 시험 누적 포착 곡선 ({s})")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "both")
fig.tight_layout()
save(fig, "F04a_누적포착곡선_2024.png")
"""),
("code", r"""
# 그림: 보정 곡선(예측 위험 10분위) — 원 확률 vs 2023 Platt 보정
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
for ax, k in zip(axes, ["D1/M1/logit", SEL["D1/M1"]["최종부스팅"], SEL["D_main/M2"]["선택"]]):
    s = k.split("/")[0]
    y = parts[s]["시험"]["확대"].to_numpy()
    ax.plot([0, 0.8], [0, 0.8], color=GRID, ls="--", lw=1)
    for prob, P, c in [("원 확률", pt, GRAY), ("2023 보정", pc, BLUE)]:
        cc = mt.calib_curve(y, P[k])
        ax.errorbar(cc["예측"], cc["관측"], yerr=[cc["관측"] - cc["관측_하한"], cc["관측_상한"] - cc["관측"]], fmt="o-", ms=3.5, lw=1.2, color=c, label=prob, capsize=0)
    ax.set_title(f"{label(k)} ({s})")
    ax.set_xlabel("평균 예측 확대 확률")
    ax.set_ylabel("관측 확대율")
    ax.legend(frameon=False, fontsize=8)
    style(ax, "both")
fig.tight_layout()
save(fig, "F04b_보정곡선_2024.png")
cc_rows = []
for k in CAL_KEYS:
    s = k.split("/")[0]
    y = parts[s]["시험"]["확대"].to_numpy()
    for prob, P in [("원", pt), ("보정", pc)]:
        cc = mt.calib_curve(y, P[k])
        cc.insert(0, "확률", prob)
        cc.insert(0, "모형", k)
        cc_rows.append(cc)
save_table(pd.concat(cc_rows, ignore_index=True), "T04g_보정곡선_10분위_2024.csv")
"""),
("code", r"""
# 결정곡선: 점검 대상 선정 임곗값별 순이익(net benefit). '모두 점검'·'점검 안 함'과 비교
th = np.round(np.arange(0.05, 0.71, 0.05), 2)
dc = []
for s, keys in [("D1", ["D1/M0/m0", "D1/M1/logit", SEL["D1/M1"]["최종부스팅"]]),
                ("D_main", ["D_main/M0/m0", "D_main/M1/logit", "D_main/M2/logit", SEL["D_main/M2"]["최종부스팅"]])]:
    y = parts[s]["시험"]["확대"].to_numpy()
    for k in dict.fromkeys(keys):
        t = mt.net_benefit(y, pc[k], th)
        t.insert(0, "모형", k)
        t.insert(0, "표본", s)
        dc.append(t)
T04f = pd.concat(dc, ignore_index=True)
save_table(T04f, "T04f_결정곡선_2024.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, s in zip(axes, ["D1", "D_main"]):
    t = T04f[T04f["표본"] == s]
    first = t[t["모형"] == t["모형"].iloc[0]]
    ax.plot(first["임곗값"], first["모두점검"], color=GRAY, ls="--", lw=1.2, label="모두 점검")
    ax.axhline(0, color=INK2, lw=0.8, label="점검 안 함")
    for (k, g), c in zip(t.groupby("모형", sort=False), [GRAY, BLUE, AQUA, ORANGE]):
        ax.plot(g["임곗값"], g["순이익"], color=c, lw=1.8, label=label(k))
    ax.set_ylim(-0.05, max(0.3, t["순이익"].max() + 0.02))
    ax.set_xlabel("임곗값(이 확률 이상이면 우선 점검)")
    ax.set_ylabel("순이익(화재 1건당)")
    ax.set_title(f"2024 결정곡선 ({s})")
    ax.legend(frameon=False, fontsize=8)
    style(ax, "both")
fig.tight_layout()
save(fig, "F04c_결정곡선_2024.png")
"""),
("code", r"""
# 주거유형별 성능(2024 시험): 유형 안 판별력과 보정
trow = []
for s, keys in [("D1", ["D1/M0/m0", "D1/M1/logit", SEL["D1/M1"]["최종부스팅"]]), ("D_main", ["D_main/M1/logit", "D_main/M2/logit", SEL["D_main/M2"]["최종부스팅"]])]:
    te = parts[s]["시험"]
    for typ, g in te.groupby("주거유형", observed=True):
        idx = te.index.get_indexer(g.index)
        y = g["확대"].to_numpy()
        for k in dict.fromkeys(keys):
            p = pc[k][idx]
            c20 = mt.top_k(te["확대"].to_numpy(), pc[k], 0.2)
            trow.append({"표본": s, "주거유형": typ, "모형": label(k), "화재": len(g), "번진": int(y.sum()), "관측 확대율": y.mean(),
                         "평균 예측": p.mean(), "O/E": y.sum() / p.sum(), "유형 안 ROC_AUC": mt.roc_auc(y, p), "유형 안 AP": mt.average_precision(y, p)})
T04e = pd.DataFrame(trow)
display(T04e.round(3))
save_table(T04e, "T04e_주거유형별_성능_2024.csv")
"""),
("code", r"""
# 1차 핵심 수치 모음(결과_요약.md에 옮길 값) — 보정 확률, 시험 전체
key_rows = []
for s, keys in [("D1", ["D1/M0/m0", "D1/M1/logit", "D1/M1/lgbm", SEL["D1/M1"]["선택"], SEL["D1/M1"]["최종부스팅"]]),
                ("D_main", ["D_main/M0/m0", "D_main/M1/logit", "D_main/M1/lgbm", "D_main/M2/logit", "D_main/M2/lgbm", SEL["D_main/M2"]["선택"],
                            SEL["D_main/M2"]["최종부스팅"], "D_main/M3/logit", "D_main/M3/lgbm"])]:
    for subset in ["전체", "작은반복 제외"]:
        t = T04a[(T04a["시험자료"] == subset) & (T04a["표본"] == s) & (T04a["확률"] == "보정") & T04a["모형"].isin(keys)]
        w = mt.wide_ci(t.drop(columns=["시험자료", "표본", "확률", "이름"]), metrics=["AP", "ROC_AUC", "Brier", "포착10", "포착20"])
        w.index = [label(k) for k in w.index]
        w.insert(0, "시험자료", subset)
        w.insert(0, "표본", s)
        key_rows.append(w)
T04h = pd.concat(key_rows)
display(T04h)
save_table(T04h.reset_index(names="모형"), "T04h_핵심표_2024.csv")
"""),
("md", r"""
## 정리
- 이 노트북의 수치가 분할 (a)의 시험 결과다(2024년, 대전 제외). 설정은 노트북 03에서 고정했고 여기서는 한 번만 평가했다.
- 해석은 `결과_요약.md`에 정리한다. 모형 선택은 검증 연도(노트북 03)에서 규칙 ②(복잡한 모형의 AP가 로지스틱 AP의 95% 구간 상한을 넘을 때만 복잡한 모형)로 했다. 이 시험에서 규칙 ①이 골랐을 모형(M1 LightGBM, M2 XGBoost)과 로지스틱의 차이는 구간 안이었다(ΔAP +0.001~+0.003).
"""),
]

if __name__ == "__main__":
    print(build(cells, "04_시험평가_분할a_2024.ipynb"))
