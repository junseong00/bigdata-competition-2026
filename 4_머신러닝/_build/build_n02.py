"""노트북 02: 분할 (a) 하이퍼파라미터 튜닝 (학습 기간 2021–22 안의 시간 순서 교차검증, Optuna)."""
from nbhelp4 import build

cells = [
("md", r"""
# 02. 분할 (a) 튜닝: 학습 기간 안의 시간 순서 교차검증

- 학습 기간(2021–22, 대전 제외) 안에서만 튜닝한다. 검증 연도(2023)·시험 연도(2024)·대전 자료는 쓰지 않는다.
- 교차검증: 반기 단위 확장 창. 2021H1 학습 → 2021H2 검증, 2021 학습 → 2022H1 검증, 2021–2022H1 학습 → 2022H2 검증(T01f).
- 목적함수: 세 폴드 평균 log loss(확률의 질을 함께 보는 적정 점수 규칙). AP·Brier는 참고로 기록한다.
- Optuna TPE, 시드 고정(20261104), 첫 시도는 미리 정한 기본 설정(`ml_tools.DEFAULTS`). 시도 횟수: 로지스틱 25, LightGBM·XGBoost 30, CatBoost 20, EBM 12.
- 재표본화(SMOTE 등)와 클래스 가중치는 쓰지 않는다(확률 왜곡을 피함).
- 진행 기록은 `_build/tuning_a.log`에 남는다.
"""),
("code", r"""
LOG = BUILD / "tuning_a.log"
OUT = CFG / "튜닝_분할a.json"
samples = {"D1": D1, "D_main": D_main}
RUNS = [  # (표본, 특성묶음, 알고리즘, 시도 횟수) — 1차 핵심(로지스틱·LightGBM)을 먼저 돌린다
    ("D1", "M1", "logit", 25), ("D1", "M1", "lgbm", 30),
    ("D_main", "M1", "logit", 25), ("D_main", "M1", "lgbm", 30),
    ("D_main", "M2", "logit", 25), ("D_main", "M2", "lgbm", 30),
    ("D1", "M1", "xgb", 30), ("D1", "M1", "cat", 20), ("D1", "M1", "ebm", 12),
    ("D_main", "M2", "xgb", 30), ("D_main", "M2", "cat", 20), ("D_main", "M2", "ebm", 12),
    ("D_main", "M3", "logit", 25), ("D_main", "M3", "lgbm", 30),
    ("D1", "M1지역", "logit", 25), ("D1", "M1지역", "lgbm", 30),
    ("D_main", "M2지역", "logit", 25), ("D_main", "M2지역", "lgbm", 30),
    ("D1", "M2미상", "logit", 25), ("D1", "M2미상", "lgbm", 30),
]
res = mt.load_json(OUT) if OUT.exists() else {}
hists = []
with open(LOG, "a", encoding="utf-8") as fh:
    fh.write(f"==== 시작 {RUN_AT} ====\n")
for samp, fs, algo, n in RUNS:
    key = f"{samp}/{fs}/{algo}"
    tr = mt.split_a(samples[samp])["학습"]
    y = tr["확대"].to_numpy()
    cols = mt.feature_cols(fs, algo)
    best, val, hist, sec = mt.tune(algo, cols, tr, y, n_trials=n, seed=SEED, log_path=LOG, tag=key)
    b = hist.loc[hist["value"].idxmin()]
    d0 = hist.loc[hist["number"] == 0].iloc[0]
    res[key] = {"표본": samp, "특성묶음": fs, "알고리즘": algo, "특성": cols, "params": best, "시도": n, "초": round(sec, 1),
               "CV_logloss": float(val), "CV_AP": float(b["user_attrs_AP"]), "CV_Brier": float(b["user_attrs_Brier"]),
               "기본값_CV_logloss": float(d0["value"]), "기본값_CV_AP": float(d0["user_attrs_AP"])}
    mt.save_json(res, OUT)                       # 한 묶음이 끝날 때마다 저장(중간 결과 보존)
    h = hist.copy()
    h.insert(0, "묶음", key)
    hists.append(h)
    print(f"{key:28s} {sec:6.0f}s  CV logloss {val:.4f} (기본값 {d0['value']:.4f})  CV AP {b['user_attrs_AP']:.4f}", flush=True)
H = pd.concat(hists, ignore_index=True)
H.to_csv(TAB / "T02a_튜닝_시도기록.csv", encoding="utf-8-sig", index=False)
"""),
("code", r"""
T02b = pd.DataFrame([{**{k: v for k, v in r.items() if k not in ("params", "특성")}, "params": json.dumps(r["params"], ensure_ascii=False)}
                     for r in res.values()])
display(T02b)
save_table(T02b, "T02b_튜닝_요약.csv")
print("저장:", OUT)
"""),
("md", r"""
## 정리
- 위 표의 `CV_logloss`는 학습 기간 안 시간 순서 교차검증 평균이며, 시험 성능이 아니다.
- 고정한 하이퍼파라미터는 `설정/튜닝_분할a.json`에 있다. 노트북 03이 이 값으로 2021–22 전체를 학습하고 2023 검증 연도에서 모형을 고른다.
"""),
]

if __name__ == "__main__":
    print(build(cells, "02_튜닝_분할a_시간순서CV.ipynb"))
