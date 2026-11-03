"""노트북 01: 자료 준비·분할·정보 시점·누수 점검."""
from nbhelp4 import build

cells = [
("md", r"""
# 01. 자료 준비·분할·누수 점검

**예측 대상**: 화재가 났을 때 발화지점 밖으로 번질 확률(확대 = 연소확대범위가 '발화지점만 연소'가 아닌 화재). 화재가 날 확률이 아니다. 분모는 화재 건수다.

이 노트북에서 하는 일
1. 결과변수 정의를 다시 확인한다.
2. 세 갈래 분할((a) 공통 변수, (b) 확장 변수, (c) 최소 변수)의 표본 수·확대율을 정하고 `설정/분할.json`, `설정/분할_행목록.csv`로 고정한다.
3. 정보 시점 사다리(M0~M3)의 특성 목록을 데이터 사전의 정보 시점(P·S·R·O)과 대조해 `설정/특성묶음.json`으로 고정한다.
4. 누수 점검: 금지 열 확인, 단일 변수 판별력(학습 연도에서 맞추고 검증 연도에서 잼), 원인 '미상'의 결과 의존, 분할 간 행 겹침, 작은 반복 화재(순서보정·동일내용)의 연도별 분포, 학습에 없는 범주.
"""),
("code", r"""
# 1. 결과변수 정의 확인
t = pd.crosstab(df["연소확대범위"], df["확대"], margins=True)
display(t)
assert (df["확대"] == (df["연소확대범위"] != "발화지점만 연소").astype(int)).all()
print("확대 = 연소확대범위가 '발화지점만 연소'가 아님 → 확인. 전체 확대율", f"{df['확대'].mean()*100:.1f}%")
"""),
("md", r"""
## 2. 분할 정의

| 갈래 | 표본 | 학습 / 검증 / 시험 | 비고 |
|---|---|---|---|
| (a) 공통 변수 | D1(정책용 M1, 원인 '미상' 포함)·D_main(정보 사다리, 원인·착화물을 앎) | 2021–22 / 2023 / 2024 | 대전은 학습·검증·전국 시험에서 빼고 2021–2024 전체를 따로 평가 |
| (b) 확장 변수 | D1·D_main 중 A 결합 행(2021–2023) | 2021–22 / — / 2023 | 연면적·건물상태·방화관리대상·소방서 거리·기상·도착 시간. 대전 제외 |
| (c) 최소 변수 | C1·C_main(2021–2025, C 자료 변수만) | 2021–24 / — / 2025 | 2025년은 지역·주거유형·접수시각이 없다. 대전을 가를 수 없어 전국 전체 |

- 튜닝은 각 학습 기간 안의 시간 순서 교차검증(반기 단위 확장 창, 마지막 반기 3개를 차례로 검증)으로만 한다.
- (b)의 시험 연도 2023은 (a)에서 검증 연도로 쓴다. (b)의 확장 변수 설정은 2021–22 교차검증으로만 정하지만, (a)에서 2023 성능을 이미 본 상태이므로 (b)의 2023 수치는 완전히 처음 보는 시험값은 아니다(README에 적음).
"""),
("code", r"""
spl = {
    "a_D1": mt.split_a(D1), "a_Dmain": mt.split_a(D_main),
    "b_D1": mt.split_b(D1), "b_Dmain": mt.split_b(D_main),
    "c_C1": mt.split_c(C1), "c_Cmain": mt.split_c(C_main),
}
rows = []
for k, parts in spl.items():
    for part, d in parts.items():
        rows.append({"분할": k, "부분": part, "기간": "–".join(sorted(set(d["연도"].astype(str)))[:1] + sorted(set(d["연도"].astype(str)))[-1:]),
                     "화재": len(d), "번진 화재": int(d["확대"].sum()), "확대율(%)": round(d["확대"].mean() * 100, 2),
                     "대전 행": int(d["대전여부"].sum()), "작은반복 행": int(d["작은반복"].sum()),
                     "시군구 수": int(d["시군구ID"].nunique()) if d["시군구ID"].notna().any() else 0})
T01a = pd.DataFrame(rows)
display(T01a)
save_table(T01a, "T01a_분할_표본.csv")
"""),
("code", r"""
# 분할 고정: 정의 + 표본 수 + 행 목록(조사서번호)의 SHA-256
import hashlib
def ids_hash(d):
    s = "\n".join(sorted(d["조사서번호"].astype(str)))
    return hashlib.sha256(s.encode()).hexdigest()

assert df["조사서번호"].is_unique
split_cfg = {"작성": RUN_AT, "자료": str(DATA.name), "자료_SHA256": mt.sha256_file(DATA), "시드": SEED,
             "결과변수": "확대 = 연소확대범위 != '발화지점만 연소' (C 자료)",
             "표본": {"D": "지역정보_있음(2021–2024)", "D1": "D 중 지상층수 1 이상(층수 미상·0층 제외), 원인 '미상' 포함",
                    "D_main": "D1 중 발화요인_대·최초착화물_대가 모두 '미상'이 아님", "C1": "2021–2025 중 지상층수 1 이상",
                    "C_main": "C1 중 원인·착화물 '미상' 제외"},
             "분할": {"a": "2021–22 학습 / 2023 검증 / 2024 시험, 대전여부=True는 학습·검증·시험에서 빼고 '대전'으로 따로",
                    "b": "결합원천=A_화재현황(2021–2023)만, 2021–22 학습 / 2023 시험, 대전 제외",
                    "c": "2021–24 학습 / 2025 시험(C 자료 변수만, 전국 전체)"},
             "시간순서CV": "학습 기간 안에서 반기(연도×상·하반기, 월_통합 기준) 확장 창: 마지막 3개 반기를 차례로 검증, 그 앞 전체로 학습",
             "행수": {}}
id_rows = []
for k, parts in spl.items():
    for part, d in parts.items():
        split_cfg["행수"][f"{k}/{part}"] = {"n": len(d), "확대": int(d["확대"].sum()), "조사서번호_SHA256": ids_hash(d)}
        id_rows.append(pd.DataFrame({"조사서번호": d["조사서번호"].astype(str), "분할": k, "부분": part}))
mt.save_json(split_cfg, CFG / "분할.json")
ids = pd.concat(id_rows, ignore_index=True)
ids.to_csv(CFG / "분할_행목록.csv", encoding="utf-8-sig", index=False)
print("저장:", CFG / "분할.json", "|", CFG / "분할_행목록.csv", f"({len(ids):,}행)")

# 시간 순서 교차검증 폴드(분할 a·b의 학습 기간 2021–22, 분할 c의 학습 기간 2021–24)
fold_rows = []
for k in ["a_D1", "a_Dmain", "c_C1", "c_Cmain"]:
    d = spl[k]["학습"]
    for i, (tr, va) in enumerate(mt.time_folds(d), 1):
        fold_rows.append({"분할": k, "폴드": i, "학습 반기": f"{mt.half_label(d['반기'].iloc[tr].min())}~{mt.half_label(d['반기'].iloc[tr].max())}",
                          "검증 반기": mt.half_label(d["반기"].iloc[va].min()), "학습 n": len(tr), "검증 n": len(va),
                          "검증 확대율(%)": round(d["확대"].iloc[va].mean() * 100, 1)})
T01f = pd.DataFrame(fold_rows)
display(T01f)
save_table(T01f, "T01f_시간순서CV_폴드.csv")
"""),
("md", r"""
## 3. 특성 묶음과 정보 시점

- **M0**: 학습 자료의 주거유형별 평균 확대율(분할 (c)는 주거유형이 없어 층수군별 평균).
- **M1 (P)**: 주거유형, 층수, 구조군, 지하층. 점검 때 알 수 있는 건물 정보. 정책용 입력.
- **M2 (P+S)**: M1 + 발화요인·착화물·시간대·계절. 화재가 난 뒤에야 아는 상황. 시나리오 이해용.
- **M3 (P+S+R)**: M2 + 자동화재탐지설비·초기소화활동·자동소화설비 기록. 성능 상한을 보는 참고용이며 정책 입력이 아니다.
- 비교용: M1·M2 + 시도(지역 기록 관행이 섞여 있어 정책용 입력에서는 뺌), M2 + 원인 '미상' 범주(누수 민감도).
- 로지스틱은 모두 범주형(층수는 9구간), 트리·EBM은 층수를 수치로 넣는다. 연도·시군구는 어느 모형에도 넣지 않는다.
- **넣지 않는 것**: 연소확대사유·연소확대물(번진 뒤의 서술), 인명·재산피해·그을음 면적(결과), 출동·도착·초진 시각(분할 (b)의 M3 참고 모형만), 결합방식·품질 표시 열.
"""),
("code", r"""
dic = pd.read_csv(BASE.parent / "처리_기록" / "분석용_데이터사전.csv", encoding="utf-8-sig")
info = dict(zip(dic["열이름"], dic["정보시점"]))
SRC = {"주거유형": "장소_소", "층수9": "지상층수", "지상층수_수치": "지상층수", "구조군": "구조_조", "지하층": "지하층수",
       "발화요인": "발화요인_대", "착화물": "최초착화물_대", "시간대": "기준시각", "계절": "계절_통합",
       "자탐": "자동화재탐지설비", "초기소화": "초기소화활동", "자동소화": "자동소화설비", "시도": "시도",
       "건물상태3": "건물상태", "방화관리": "방화관리대상", "보험의무": "화재보험의무대상", "구조식": "구조_식", "구조즙": "구조_즙",
       "연면적구간": "연면적_m2", "log연면적": "연면적_m2", "소방서거리구간": "소방서거리_km", "소방서거리": "소방서거리_km",
       "기온구간": "기온_C", "기온": "기온_C", "습도구간": "습도_pct", "습도": "습도_pct", "풍속3": "풍속구간",
       "도착구간": "도착소요_분", "도착소요": "도착소요_분"}
frows = []
for fs, spec in mt.FEATS.items():
    for kind in ["logit", "tree"]:
        for c in spec[kind]:
            frows.append({"특성묶음": fs, "모형종류": kind, "특성": c, "원천 열": SRC[c], "정보시점": info.get(SRC[c], "?"),
                          "형태": "수치" if c in mt.NUMERIC else "범주"})
T01b = pd.DataFrame(frows)
pv = T01b.drop_duplicates(["특성묶음", "특성"]).groupby("특성묶음")["정보시점"].agg(lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().items()))
display(pv.to_frame("정보시점 구성"))
save_table(T01b, "T01b_특성목록_정보시점.csv")

# 누수 점검 ①: M1·M2 계열에는 P·S만 들어간다(M2지역의 시도는 P, 비교용). R·P*·O·ID·QA는 없어야 한다.
for fs in ["M1", "M2", "M1지역", "M2지역", "M2미상", "M1확장", "M2확장", "M1c", "M2c"]:
    t = T01b[T01b["특성묶음"] == fs]
    bad = t[~t["정보시점"].isin(["P", "S"])]
    assert bad.empty, (fs, bad)
    assert not set(t["특성"]) & set(mt.FORBIDDEN_IN_M1M2), fs
print("확인: M1·M2 계열 특성은 모두 정보시점 P 또는 S이고 금지 열(결과·대응·연소확대사유·결합·품질 표시)이 없다.")
print("M3·M3확장(참고용)의 R·P* 특성:", sorted(set(T01b.loc[T01b["특성묶음"].isin(["M3", "M3확장"]) & ~T01b["정보시점"].isin(["P", "S"]), "특성"])))
mt.save_json({k: {"logit": v["logit"], "tree": v["tree"], "정보": v["info"]} for k, v in mt.FEATS.items()}, CFG / "특성묶음.json")
"""),
("md", r"""
## 4. 누수 점검

### 4.1 단일 변수 판별력
특성 하나만으로 학습 연도(2021–22, 대전 제외)의 범주별 평균 확대율(수치형은 값 그대로)을 맞추고, 검증 연도(2023)에서 ROC-AUC를 잰다.
한 변수의 AUC가 0.80을 넘으면 결과가 새어 들어온 것이 아닌지 따로 본다. 원인 '미상' 범주와 사후 기록(R)이 얼마나 강한지도 함께 본다.
"""),
("code", r"""
def uni_auc(tr, va, col):
    ytr, yva = tr["확대"].to_numpy(), va["확대"].to_numpy()
    if col in mt.NUMERIC:
        x = pd.to_numeric(va[col], errors="coerce")
        ok = x.notna().to_numpy()
        a = mt.roc_auc(yva[ok], x[ok].to_numpy())
        return max(a, 1 - a), ok.mean()
    m = tr.groupby(tr[col].astype(object))["확대"].agg(["sum", "size"])
    prior = ytr.mean()
    enc = ((m["sum"] + 20 * prior) / (m["size"] + 20)).to_dict()      # 20건 상당의 평활
    p = va[col].astype(object).map(enc).fillna(prior).to_numpy(dtype=float)
    return mt.roc_auc(yva, p), 1.0

urows = []
for samp, d in [("D1(원인 '미상' 포함)", D1), ("D_main(원인·착화물 앎)", D_main)]:
    parts = mt.split_a(d)
    tr, va = parts["학습"], parts["검증"]
    tr = tr.assign(원인미상표시=tr["원인미상"].map({True: "미상", False: "앎"}))
    va = va.assign(원인미상표시=va["원인미상"].map({True: "미상", False: "앎"}))
    for col, grp in [("주거유형", "P"), ("층수9", "P"), ("지상층수_수치", "P"), ("구조군", "P"), ("지하층", "P"), ("시도", "P(지역)"),
                     ("발화요인", "S"), ("착화물", "S"), ("시간대", "S"), ("계절", "S"), ("원인미상표시", "S의 결측"),
                     ("자탐", "R"), ("초기소화", "R"), ("자동소화", "P*")]:
        if col == "원인미상표시" and samp.startswith("D_main"):
            continue
        a, cov = uni_auc(tr, va, col)
        urows.append({"표본": samp, "특성": col, "정보시점": grp, "검증 AUC": round(a, 3), "적용 비율": round(cov, 3)})
T01c = pd.DataFrame(urows)
display(T01c.pivot(index=["특성", "정보시점"], columns="표본", values="검증 AUC"))
save_table(T01c, "T01c_단일변수_판별력.csv")
print("AUC 0.80 초과:", T01c.loc[T01c["검증 AUC"] > 0.80, ["표본", "특성", "검증 AUC"]].to_dict("records"))
"""),
("code", r"""
# 4.2 원인 '미상'은 결과에 의존한다 (3단계와 같은 확인, 분할 (a) 학습 자료)
tr = mt.split_a(D1)["학습"]
t = tr.groupby("확대")["원인미상"].mean().rename("원인 '미상' 비율").to_frame()
t.index = ["번지지 않음", "번짐"]
display((t * 100).round(1))
print(f"'미상' 화재의 확대율: {tr.loc[tr['원인미상'], '확대'].mean()*100:.1f}% (아는 화재 {tr.loc[~tr['원인미상'], '확대'].mean()*100:.1f}%)")
print("→ '미상'을 입력 범주로 쓰면 결과가 새어 들어온다. M2는 원인을 아는 화재(D_main)로 학습·평가하고, '미상' 포함(M2미상)은 민감도로만 둔다.")
T01g = pd.DataFrame({"구분": ["학습(2021–22) 번지지 않음", "학습(2021–22) 번짐"], "원인 '미상' 비율(%)": (t.iloc[:, 0] * 100).round(2).to_numpy()})
save_table(T01g, "T01g_원인미상_결과의존.csv")
"""),
("code", r"""
# 4.3 분할 사이 행 겹침·대전 분리·연도 확인
for k in ["a_D1", "a_Dmain", "b_D1", "b_Dmain", "c_C1", "c_Cmain"]:
    parts = spl[k]
    keys = [p for p in parts if p != "대전"]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ov = set(parts[keys[i]]["조사서번호"]) & set(parts[keys[j]]["조사서번호"])
            assert not ov, (k, keys[i], keys[j], len(ov))
    if "대전" in parts:
        for p in keys:
            assert not parts[p]["대전여부"].any(), (k, p)
    print(k, {p: sorted(set(parts[p]["연도"].astype(str))) for p in parts})
print("확인: 학습·검증·시험 사이에 겹치는 조사서번호가 없고, 대전 행은 (a)·(b)의 학습·검증·시험에 없다.")
"""),
("code", r"""
# 4.4 작은 반복 화재(순서보정·동일내용)의 연도별 분포: 2024 시험 자료에 몰려 있다
t = D1.groupby("연도", observed=True).agg(화재=("확대", "size"), 순서보정=("결합방식", lambda s: int((s == "순서보정").sum())),
                                          동일내용=("동일내용_다른조사서", "sum"), 작은반복=("작은반복", "sum"))
t["작은반복 비율(%)"] = (t["작은반복"] / t["화재"] * 100).round(1)
t["작은반복 확대율(%)"] = D1.groupby("연도", observed=True).apply(lambda g: g.loc[g["작은반복"], "확대"].mean() * 100).round(2)
t["그 외 확대율(%)"] = D1.groupby("연도", observed=True).apply(lambda g: g.loc[~g["작은반복"], "확대"].mean() * 100).round(2)
display(t)
save_table(t.reset_index(), "T01d_작은반복_연도별.csv")
print("→ 2024 시험 성능은 이 행들을 뺀 값도 함께 보고한다(노트북 04).")
"""),
("code", r"""
# 4.5 시험·대전 자료에 있으나 학습 자료에 없는 범주(있으면 모형이 '결측'으로 처리)
crow = []
for k, cols in [("a_D1", mt.FEATS["M1"]["logit"] + ["시도"]), ("a_Dmain", mt.FEATS["M3"]["logit"]),
                ("b_Dmain", mt.FEATS["M3확장"]["logit"]), ("c_Cmain", mt.FEATS["M2c"]["logit"])]:
    parts = spl[k]
    for part in [p for p in parts if p != "학습"]:
        for c in cols:
            unseen = set(parts[part][c].dropna().astype(str)) - set(parts["학습"][c].dropna().astype(str))
            if unseen:
                crow.append({"분할": k, "부분": part, "특성": c, "학습에 없는 범주": ", ".join(sorted(unseen)),
                             "행수": int(parts[part][c].astype(str).isin(unseen).sum())})
T01e = pd.DataFrame(crow, columns=["분할", "부분", "특성", "학습에 없는 범주", "행수"])
display(T01e)
save_table(T01e, "T01e_학습에없는범주.csv")
"""),
("md", r"""
## 5. 정리

- 분할과 특성 묶음을 `설정/분할.json`, `설정/분할_행목록.csv`, `설정/특성묶음.json`으로 고정했다. 이후 노트북은 이 정의를 그대로 쓴다.
- M1·M2 계열 입력은 모두 정보시점 P 또는 S이고, 결과·대응·연소확대사유·결합·품질 표시 열은 들어가지 않는다(코드로 확인).
- 단일 변수 판별력(T01c)에서 결과 의존이 드러나는 것은 원인 '미상' 표시와 사후 기록(R: 자동화재탐지설비의 '소규모화재로 미작동' 등)이다. 그래서 M2는 D_main으로, R은 참고용 M3에만 넣는다.
- 2024년은 작은 반복 화재 비율이 다른 해보다 훨씬 높다(T01d). 시험 성능은 이 행을 뺀 값도 함께 낸다.
- 값은 실행 결과 표를 보고 확인한다(이 칸의 문장은 설계 의도이며 수치는 위 출력이 기준이다).
"""),
]

if __name__ == "__main__":
    p = build(cells, "01_자료준비_분할_누수점검.ipynb")
    print(p)
