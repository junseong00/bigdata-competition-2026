"""노트북 08: 5단계 조회 화면용 자료(기계가 읽는 형식) 내보내기."""
from nbhelp4 import build

cells = [
("md", r"""
# 08. 조회 화면용 자료 내보내기

5단계 발표용 조회 화면(분석 시스템 시제품)이 그대로 읽을 수 있는 자료를 만든다. 화면 자체는 여기서 만들지 않는다.

| 번호 | 파일 | 내용 |
|---|---|---|
| V1 | `설정/V1_M1점수표.json`, `결과_표/V1_M1점수표_범주별점수.csv`, `결과_표/V1_M1점수표_점수별확률.csv` | M1 정수 점수표(노트북 05에서 만듦) |
| V2 | `결과_표/V2_M1_범주조합별_예측확률.csv` | 주거유형 × 층수 9구간 × 구조군 × 지하층 전체 조합의 예측 확대 확률(최종 M1·로지스틱·최종 부스팅), 조합별 학습 건수와 외삽 표시 |
| V2b | `결과_표/V2b_M1_층수3구간_예측확률.csv` | 화면 권장형: 주거유형 × 층수 3구간(1층·2~5층·6층 이상, 점수표와 같음) × 구조군 × 지하층(없음·있음·모름). 최종 M1 확률을 학습 자료 분포로 가중 평균 |
| V3 | `설정/V3_M2_로지스틱계수.json`, `설정/V3_M1_로지스틱계수.json` | 로지스틱 계수(범주 목록·기준 범주·절편·계수·2023 보정 계수) |
| V4 | `결과_표/V4_유성구_유형별_우선순위.csv` | 유성구 유형별 기대 확대 건수·점검 우선순위(노트북 07에서 만듦) |
| 목록 | `설정/V0_화면용_자료_목록.json` | 위 파일의 정의·출처·행 수·주의 |

**화면에서 지킬 주의**
- 층수 9구간 계수는 단조롭지 않다(6~10층 < 11~15층). '15층이 8층보다 위험'으로 읽히지 않도록 6층 이상은 하나로 묶어 보인다. 근거가 있는 것은 '1층 > 2~5층 > 6층 이상'의 세 계단뿐이다 → 화면은 V2b(층수 3구간)를 권장.
- 지하층 '미상'은 기록 대리 범주(조사서 빈칸)다. 입력 선택지에서 빼거나 '모름'으로 처리한다(V2b의 '모름').
- 주거유형 효과는 층수·구조가 같을 때의 보정 항이다. 유형만 떼어 '어느 유형이 더 위험'으로 읽지 않는다.
- 목록에 없는 범주는 입력할 수 없게 한다(선택지 제한).
"""),
("code", r"""
import joblib, itertools
cfg = mt.load_json(CFG / "최종설정_분할a.json")
assert mt.sha256_file(CFG / "최종설정_분할a.json") == (CFG / "최종설정_분할a.sha256").read_text().strip()
models = {}
for k, r in cfg["모형"].items():                                   # 고정한 모형 파일의 SHA-256을 확인하고 읽는다
    assert mt.sha256_file(ML_DIR / r["파일"]) == r["파일_SHA256"], f"모형 파일이 바뀌었습니다: {r['파일']}"
    models[k] = joblib.load(ML_DIR / r["파일"])
CAUTION_FLOOR = ("층수 9구간 계수는 단조롭지 않다(6~10층 < 11~15층). '15층이 8층보다 위험'으로 읽지 않도록 화면에서는 6층 이상을 하나로 묶어 보인다. "
                 "근거가 있는 것은 '1층 > 2~5층 > 6층 이상'의 세 계단뿐이다(층수 3구간 표 V2b 권장).")
CAUTION_BASEMENT = "지하층 '미상'은 기록 대리 범주(조사서 빈칸)다. 화면 입력에서 빼거나 '모름'으로 처리한다(V2b의 '모름' = 학습 자료 분포로 가중 평균)."
CAUTION_TYPE = "주거유형 효과는 층수·구조가 같을 때의 보정 항이다. '아파트가 다가구보다 위험' 같은 유형 단독 해석을 하지 않는다."
CAUTION_INPUT = "목록에 없는 범주는 입력할 수 없게 한다(선택지 제한)." 
SEL = cfg["선택"]
M1SEL, M1B = SEL["D1/M1"]["선택"], SEL["D1/M1"]["최종부스팅"]
parts = {s: mt.split_a(d) for s, d in {"D1": D1, "D_main": D_main}.items()}
tr = parts["D1"]["학습"]
def cal(k, p):
    return mt.platt_apply(p, cfg["모형"][k]["Platt_a"], cfg["모형"][k]["Platt_b"])
print("최종 M1:", M1SEL, "| 최종 부스팅:", M1B)
"""),
("code", r"""
# V2: 범주 조합 전체의 예측 확대 확률
LV = {c: [x for x in mt.ORDER[c] if x in set(D1[c].astype(object))] for c in ["주거유형", "층수9", "구조군", "지하층"]}
G = pd.DataFrame(list(itertools.product(*LV.values())), columns=list(LV))
# 트리·EBM 모형은 수치 층수를 쓰므로, 층수 9구간마다 학습 자료의 실제 층수 분포로 가중 평균한다(1~5층은 한 값)
fdist = tr.groupby(tr["층수9"].astype(object))["지상층수_수치"].value_counts(normalize=True).rename("w").reset_index()
G["_i"] = np.arange(len(G))
out = G.copy()
for k, name in [(M1SEL, "최종M1"), ("D1/M1/logit", "로지스틱"), (M1B, "최종부스팅")]:
    m = models[k]
    if "지상층수_수치" in m.cols:
        X = G.merge(fdist, on="층수9", how="left")                     # 조합 × 그 구간의 실제 층수 값(가중치 w)
        assert np.allclose(X.groupby("_i")["w"].sum(), 1.0)
        p = m.predict(X)
        praw = pd.Series(p * X["w"].to_numpy()).groupby(X["_i"]).sum().to_numpy()
        pc = pd.Series(cal(k, p) * X["w"].to_numpy()).groupby(X["_i"]).sum().to_numpy()
    else:
        praw = m.predict(G)
        pc = cal(k, praw)
    out[f"예측확률_{name}(2023 보정)"] = pc
    out[f"예측확률_{name}(원)"] = praw
# 조합별 건수
key = list(LV)
def counts(d, name):
    c = d.groupby([d[x].astype(object) for x in key]).agg(**{f"{name} 건수": ("확대", "size"), f"{name} 번진 건수": ("확대", "sum")}).reset_index()
    return c
out = out.merge(counts(tr, "학습(2021–22 전국, 대전 제외)"), on=key, how="left")
out = out.merge(counts(D1[~D1["대전여부"]], "전국 2021–24(대전 제외)"), on=key, how="left")
out = out.merge(counts(D1[D1["대전여부"]], "대전 2021–24"), on=key, how="left")
out = out.merge(counts(D1[D1["유성구여부"]], "유성구 2021–24"), on=key, how="left")
for c in out.columns:
    if c.endswith("건수"):
        out[c] = out[c].fillna(0).astype(int)
ntr = out["학습(2021–22 전국, 대전 제외) 건수"]
out["외삽 표시"] = np.select([ntr == 0, ntr < 10], ["학습 자료 없음(외삽)", "드묾(학습 10건 미만)"], "")
# 점수표 총점·등급(층수 9구간 → 3구간)
V1 = mt.load_json(CFG / "V1_M1점수표.json")
f3 = {"1층": "1층", "2층": "2~5층", "3층": "2~5층", "4층": "2~5층", "5층": "2~5층"}
out["층수3"] = out["층수9"].map(lambda x: f3.get(x, "6층 이상"))
out["점수표 총점"] = out["구조군"].map(V1["점수"]["구조군"]) + out["층수3"].map(V1["점수"]["층수3"]) + out["주거유형"].map(V1["점수"]["주거유형"])
ab = V1["총점→확률"]["주(2023 검증 연도 보정)"]
out["점수표 예측확률(2023 보정)"] = 1 / (1 + np.exp(-(ab["a"] + ab["b"] * out["점수표 총점"])))
out["점수표 등급"] = np.select([out["점수표 예측확률(2023 보정)"] < 0.10, out["점수표 예측확률(2023 보정)"] < 0.25, out["점수표 예측확률(2023 보정)"] < 0.50],
                          ["낮음", "보통", "높음"], "매우 높음")
out = out.rename(columns={"층수9": "층수 범주(9구간)"})
out = out.drop(columns="_i")
out.insert(0, "주의", CAUTION_FLOOR + " " + CAUTION_BASEMENT)
out.to_csv(TAB / "V2_M1_범주조합별_예측확률.csv", encoding="utf-8-sig", index=False)
print(f"V2 저장: {len(out):,}행(조합) | 학습 자료 없는 조합 {int((ntr == 0).sum())}개, 10건 미만 {int(((ntr > 0) & (ntr < 10)).sum())}개, 10건 이상 {int((ntr >= 10).sum())}개")
print(f"학습 10건 이상 조합이 차지하는 학습 화재 비율: {ntr[ntr >= 10].sum() / ntr.sum() * 100:.1f}%")
display(out.sort_values("학습(2021–22 전국, 대전 제외) 건수", ascending=False).head(12).round(3))
"""),
("code", r"""
# 검산: 로지스틱 조합 예측이 개별 화재 예측과 같은가(같은 범주면 같은 확률이어야 함)
te = parts["D1"]["시험"]
p_ind = cal("D1/M1/logit", models["D1/M1/logit"].predict(te))
look = out.set_index(["주거유형", "층수 범주(9구간)", "구조군", "지하층"])["예측확률_로지스틱(2023 보정)"]
p_tab = look.reindex(pd.MultiIndex.from_arrays([te[c].astype(object) for c in ["주거유형", "층수9", "구조군", "지하층"]])).to_numpy()
print("로지스틱: 조합표 vs 개별 예측 최대 차이", np.nanmax(np.abs(p_tab - p_ind)))
assert np.nanmax(np.abs(p_tab - p_ind)) < 1e-9
"""),
("code", r"""
# V2b(화면 권장형): 층수 3구간(1층·2~5층·6층 이상, 점수표와 같음) × 지하층(없음·있음·모름)
# 최종 M1(로지스틱)의 9구간 확률을 학습 자료(2021–22, 대전 제외)의 층수 분포로 가중 평균한다. 가중치는 같은 주거유형·층수3 안의 분포를 쓰고,
# 그 칸의 학습 화재가 10건 미만이면 층수3 전체 분포로 대신한다. '모름'은 같은 방식으로 지하층(없음·있음·미상) 분포를 가중 평균한 값이다.
F3 = {"1층": "1층", "2층": "2~5층", "3층": "2~5층", "4층": "2~5층", "5층": "2~5층"}
trw = pd.DataFrame({"주거유형": tr["주거유형"].astype(object), "층수9": tr["층수9"].astype(object), "지하층": tr["지하층"].astype(object)})
trw["층수3"] = trw["층수9"].map(lambda x: F3.get(x, "6층 이상"))
w9_full = trw.groupby(["주거유형", "층수3"])["층수9"].value_counts(normalize=True)
w9_marg = trw.groupby("층수3")["층수9"].value_counts(normalize=True)
wb_full = trw.groupby(["주거유형", "층수3"])["지하층"].value_counts(normalize=True)
wb_marg = trw.groupby("층수3")["지하층"].value_counts(normalize=True)
n_tf = trw.groupby(["주거유형", "층수3"]).size()
base = out.set_index(["주거유형", "층수 범주(9구간)", "구조군", "지하층"])["예측확률_최종M1(2023 보정)"]
base_raw = out.set_index(["주거유형", "층수 범주(9구간)", "구조군", "지하층"])["예측확률_최종M1(원)"]
rows = []
for typ in LV["주거유형"]:
    for f3 in ["1층", "2~5층", "6층 이상"]:
        use_full = n_tf.get((typ, f3), 0) >= 10
        w9 = w9_full.loc[(typ, f3)] if use_full else w9_marg.loc[f3]
        wb = wb_full.loc[(typ, f3)] if use_full else wb_marg.loc[f3]
        for st in LV["구조군"]:
            pb = {b: float(sum(w * base.loc[(typ, f9, st, b)] for f9, w in w9.items())) for b in LV["지하층"]}
            pr = {b: float(sum(w * base_raw.loc[(typ, f9, st, b)] for f9, w in w9.items())) for b in LV["지하층"]}
            lo9 = min(base.loc[(typ, f9, st, b)] for f9 in w9.index for b in LV["지하층"])
            hi9 = max(base.loc[(typ, f9, st, b)] for f9 in w9.index for b in LV["지하층"])
            for lab in ["없음", "있음", "모름"]:
                if lab == "모름":
                    p = float(sum(wb.get(b, 0.0) * pb[b] for b in LV["지하층"]))
                    p0 = float(sum(wb.get(b, 0.0) * pr[b] for b in LV["지하층"]))
                else:
                    p, p0 = pb[lab], pr[lab]
                assert lo9 - 1e-12 <= p <= hi9 + 1e-12          # 가중 평균은 그 구간 안 9구간 확률 사이에 있어야 한다
                rows.append({"주거유형": typ, "층수3": f3, "구조군": st, "지하층": lab,
                             "예측확률_최종M1(2023 보정)": p, "예측확률_최종M1(원)": p0,
                             "가중 기준": "같은 주거유형·층수3의 학습 분포" if use_full else "층수3 전체 학습 분포(이 유형·층수3 학습 화재 10건 미만)"})
V2b = pd.DataFrame(rows)
def counts3(d, name):
    x = pd.DataFrame({"주거유형": d["주거유형"].astype(object), "층수3": d["층수3"].astype(object), "구조군": d["구조군"].astype(object),
                      "지하층": d["지하층"].astype(object), "확대": d["확대"].to_numpy()})
    a = x.groupby(["주거유형", "층수3", "구조군", "지하층"])["확대"].agg(["size", "sum"]).reset_index()
    b = x.groupby(["주거유형", "층수3", "구조군"])["확대"].agg(["size", "sum"]).reset_index().assign(지하층="모름")   # 모름 = 지하층 기록과 무관한 전체
    c = pd.concat([a[a["지하층"].isin(["없음", "있음"])], b], ignore_index=True)
    return c.rename(columns={"size": f"{name} 건수", "sum": f"{name} 번진 건수"})
for d, name in [(tr, "학습(2021–22 전국, 대전 제외)"), (D1[~D1["대전여부"]], "전국 2021–24(대전 제외)"), (D1[D1["대전여부"]], "대전 2021–24"),
                (D1[D1["유성구여부"]], "유성구 2021–24")]:
    V2b = V2b.merge(counts3(d, name), on=["주거유형", "층수3", "구조군", "지하층"], how="left")
for c in V2b.columns:
    if c.endswith("건수"):
        V2b[c] = V2b[c].fillna(0).astype(int)
n3 = V2b["학습(2021–22 전국, 대전 제외) 건수"]
V2b["외삽 표시"] = np.select([n3 == 0, n3 < 10], ["학습 자료 없음(외삽)", "드묾(학습 10건 미만)"], "")
V2b["점수표 총점"] = V2b["구조군"].map(V1["점수"]["구조군"]) + V2b["층수3"].map(V1["점수"]["층수3"]) + V2b["주거유형"].map(V1["점수"]["주거유형"])
V2b["점수표 예측확률(2023 보정)"] = 1 / (1 + np.exp(-(ab["a"] + ab["b"] * V2b["점수표 총점"])))
V2b["점수표 등급"] = np.select([V2b["점수표 예측확률(2023 보정)"] < 0.10, V2b["점수표 예측확률(2023 보정)"] < 0.25, V2b["점수표 예측확률(2023 보정)"] < 0.50],
                           ["낮음", "보통", "높음"], "매우 높음")
V2b.insert(0, "주의", "층수는 근거가 있는 세 계단(1층 > 2~5층 > 6층 이상)으로 묶었다. " + CAUTION_BASEMENT + " " + CAUTION_TYPE)
V2b.to_csv(TAB / "V2b_M1_층수3구간_예측확률.csv", encoding="utf-8-sig", index=False)
print(f"V2b 저장: {len(V2b):,}행 | 유형·층수3 분포로 가중한 행 {int(V2b['가중 기준'].str.startswith('같은').sum())}, 층수3 전체 분포로 대신한 행 {int((~V2b['가중 기준'].str.startswith('같은')).sum())}"
      f" | 학습 자료 없음 {int((n3 == 0).sum())}, 10건 미만 {int(((n3 > 0) & (n3 < 10)).sum())}")
# 검산: 학습 자료의 칸(유형·층수3·구조군) 평균 예측과 V2b '모름' 확률의 차이(가중치가 구조군별 분포가 아니라 조금 다를 수 있다)
p_tr = cal("D1/M1/logit", models["D1/M1/logit"].predict(tr))
chk = pd.DataFrame({"주거유형": tr["주거유형"].astype(object), "층수3": tr["층수3"].astype(object), "구조군": tr["구조군"].astype(object), "p": p_tr})
chk = chk.groupby(["주거유형", "층수3", "구조군"])["p"].agg(["mean", "size"]).reset_index()
chk = chk.merge(V2b[V2b["지하층"] == "모름"][["주거유형", "층수3", "구조군", "예측확률_최종M1(2023 보정)"]], on=["주거유형", "층수3", "구조군"])
chk["차이"] = chk["예측확률_최종M1(2023 보정)"] - chk["mean"]
big = chk[chk["size"] >= 100]
print(f"학습 100건 이상 칸 {len(big)}개: V2b '모름' − 칸 평균 예측의 절댓값 중앙값 {big['차이'].abs().median():.4f}, 최대 {big['차이'].abs().max():.4f}")
display(V2b.sort_values("학습(2021–22 전국, 대전 제외) 건수", ascending=False).head(10).round(3))
"""),

("code", r"""
# V3: 로지스틱 계수 JSON(기준 범주 표기). 예측: p_원 = 1/(1+exp(-(절편 + Σ 계수[변수][범주]))), p = 1/(1+exp(-(a + b·logit(p_원))))
DEF = {"주거유형": "장소_소 14개를 6군으로 묶음(아파트·주상복합 → 아파트, 연립·다세대·기타 공동주택 → 연립·다세대, 다가구·다중 → 다가구·다중, 단독·기타 단독 → 단독, 상가주택, 기타 주택·비닐하우스·컨테이너·기숙사 → 기타)",
       "층수9": "지상층수: 1층, 2층, 3층, 4층, 5층, 6~10층, 11~15층, 16~20층, 21층 이상",
       "구조군": "C 자료 구조_조를 7군으로 묶음(철근콘크리트계, 조적계, 철골계, 목조계, 샌드위치패널, 가설·경량, 기타·혼합)",
       "지하층": "지하층수 0 → 없음, 1 이상 → 있음, 빈칸 → 미상(기록 대리 범주)",
       "발화요인": "발화요인_대(교통사고 → 기타)", "착화물": "최초착화물_대(간판·차양막, 자동차·철도차량·선박·항공기 → 기타)",
       "시간대": "기준일시의 시: 0~5시, 6~11시, 12~17시, 18~23시", "계절": "계절_통합(월_통합으로 만든 계절, 전처리 정의)"}
def coef_json(key, path, desc):
    m = models[key]
    t, b0 = mt.logit_refcoded(m)
    j = {"설명": desc, "모형": key, "알고리즘": "로지스틱 회귀(탄력망 벌점, 모든 범주를 넣고 학습한 뒤 기준 범주 표기로 바꿈. 예측값은 같다)",
         "학습자료": {"D1/M1/logit": "D1 2021–2022, 대전 제외(원인 '미상' 포함) 19,869건", "D_main/M2/logit": "D_main 2021–2022, 대전 제외(원인·착화물을 아는 화재) 17,664건"}[key],
         "벌점": m.params, "특성": m.cols, "범주": {c: list(m.levels[c]) for c in m.cols},
         "기준범주": {c: t.loc[t["변수"] == c, "기준 범주"].iloc[0] for c in m.cols}, "절편": b0,
         "계수": {c: {r["범주"]: r["계수(로그 오즈)"] for _, r in t[t["변수"] == c].iterrows()} for c in m.cols},
         "확률보정(2023 검증 연도 Platt)": {"a": cfg["모형"][key]["Platt_a"], "b": cfg["모형"][key]["Platt_b"]},
         "예측식": "z = 절편 + Σ_변수 계수[변수][범주];  p_원 = 1/(1+exp(-z));  p = 1/(1+exp(-(a + b·z)))  (z는 p_원의 로짓)",
         "범주정의": {c: DEF[c] for c in m.cols}, "목록에 없는 범주": "입력할 수 없음(선택지 제한). 화면은 '범주' 목록의 값만 고르게 한다.", "해석": "오즈비 = exp(계수). 연관이며 원인 효과가 아니다. 벌점 때문에 0쪽으로 줄어 있다.",
         "주의": [CAUTION_FLOOR, CAUTION_BASEMENT, CAUTION_TYPE],
         "출처": "4_머신러닝/03_검증연도_모형선택_보정.ipynb(학습·고정), 08_화면용_자료.ipynb(내보내기)"}
    mt.save_json(j, path)
    # 검산: JSON 식으로 계산한 확률 = 모형 예측
    d = parts[key.split("/")[0]]["시험"]
    z = j["절편"] + sum(d[c].astype(object).map(j["계수"][c]).astype(float) for c in m.cols)
    p_json = 1 / (1 + np.exp(-(j["확률보정(2023 검증 연도 Platt)"]["a"] + j["확률보정(2023 검증 연도 Platt)"]["b"] * z)))
    p_mod = cal(key, m.predict(d))
    err = np.nanmax(np.abs(p_json.to_numpy() - p_mod))
    print(f"{path.name}: JSON 식 vs 모형 예측 최대 차이 {err:.2e}")
    assert err < 1e-6
coef_json("D_main/M2/logit", CFG / "V3_M2_로지스틱계수.json", "M2(건물 정보 + 화재 상황) 로지스틱. 화재가 났을 때 번질 확률(시나리오 이해용, 점검 대상 선정 입력 아님)")
coef_json("D1/M1/logit", CFG / "V3_M1_로지스틱계수.json", "M1(건물 정보) 로지스틱. 화재가 났을 때 번질 확률(점검 때 아는 정보만)")
"""),
("code", r"""
# 목록(V0)
files = {
    "V1_점수표_JSON": ("설정/V1_M1점수표.json", "M1 정수 점수표: 변수·범주별 점수, 총점→확률 식(2023 보정 a·b), 위험 등급 기준, 2024 시험 평가", "05_해석_SHAP_EBM_점수표.ipynb"),
    "V1_범주별점수": ("결과_표/V1_M1점수표_범주별점수.csv", "점수표의 변수·범주별 점수, 계수, 학습 건수·확대율", "05_해석_SHAP_EBM_점수표.ipynb"),
    "V1_점수별확률": ("결과_표/V1_M1점수표_점수별확률.csv", "총점별 예측 확대 확률(2023 보정·학습 적합), 위험 등급, 학습·2023 건수와 관측 확대율", "05_해석_SHAP_EBM_점수표.ipynb"),
    "V2_조합별확률": ("결과_표/V2_M1_범주조합별_예측확률.csv", "주거유형×층수 9구간×구조군×지하층 전체 조합의 예측 확대 확률(최종 M1, 로지스틱, 최종 부스팅; 2023 보정·원), 조합별 학습·전국·대전·유성구 건수, 외삽 표시, 점수표 총점·등급. 층수 9구간은 단조롭지 않아 화면에는 V2b 권장", "08_화면용_자료.ipynb"),
    "V2b_층수3구간확률": ("결과_표/V2b_M1_층수3구간_예측확률.csv", "화면 권장형: 주거유형×층수 3구간×구조군×지하층(없음·있음·모름) 조합의 최종 M1 확률(9구간 확률을 학습 자료 분포로 가중 평균), 조합별 건수, 외삽 표시, 점수표 총점·등급", "08_화면용_자료.ipynb"),
    "V3_M2계수": ("설정/V3_M2_로지스틱계수.json", "M2 로지스틱 계수: 범주 목록·기준 범주·절편·계수·2023 Platt 보정 계수·예측식", "08_화면용_자료.ipynb"),
    "V3_M1계수": ("설정/V3_M1_로지스틱계수.json", "M1 로지스틱 계수(같은 형식)", "08_화면용_자료.ipynb"),
    "V4_유성구우선순위": ("결과_표/V4_유성구_유형별_우선순위.csv", "유성구 화재(2021–2024)의 구조군×층수 3구간×주거유형별 화재 수, 관측 번진 수, 평균 예측 확률, 기대 확대 건수(전국 기준·대전 보정·부스팅), 부담·위험 순위, 순위 흔들림(포아송), 점수표 총점·등급", "07_대전_유성구_적용.ipynb"),
}
man = {"작성": RUN_AT, "예측대상": "화재가 났을 때 발화지점 밖으로 번질 확률(확대 = 연소확대범위가 '발화지점만 연소'가 아님). 분모는 화재 건수. 연관 기반 예측이며 원인 효과가 아니다.",
       "확률보정": "모든 확률은 2021–22 학습 모형을 2023 검증 연도로 Platt 보정한 값이 주 결과다(원 확률 열도 있음).",
       "최종M1": M1SEL, "최종부스팅_M1": M1B,
       "주의": {"층수": CAUTION_FLOOR, "지하층": CAUTION_BASEMENT, "주거유형": CAUTION_TYPE, "입력": CAUTION_INPUT,
               "유성구표": "V4는 실제 건물 목록이 아닌 유형 단위 우선순위다. 두 순위는 쓰임이 다르다(건당 위험 순위 = 점검 대상 유형, 부담 순위 = 점검 분량 배분). 대전 보정 기대값은 유성구 관측을 포함한 대전 자료로 맞춘 표본 안 값이다."},
       "파일": {}}
for k, (path, desc, src) in files.items():
    f = ML_DIR / path
    rows = len(pd.read_csv(f, encoding="utf-8-sig")) if f.suffix == ".csv" else None
    man["파일"][k] = {"경로": f"4_머신러닝/{path}", "내용": desc, "행수": rows, "출처 노트북": src, "SHA256": mt.sha256_file(f)}
mt.save_json(man, CFG / "V0_화면용_자료_목록.json")
display(pd.DataFrame(man["파일"]).T[["경로", "행수", "출처 노트북"]])
"""),
]

if __name__ == "__main__":
    print(build(cells, "08_화면용_자료.ipynb"))
