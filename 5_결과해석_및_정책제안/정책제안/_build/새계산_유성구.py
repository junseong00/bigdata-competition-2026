"""5단계 정책 제안 문서의 '새 계산' 값 (2026-11-04, AI 에이전트 작성).

원칙
- 4단계 결과 표(V4, T07e)만 읽는다. 원자료·가공 데이터(data/)는 읽지 않는다.
- 새 모형을 맞추지 않는다. 표에 있는 건수·기대값을 더하고 나누기만 한다.
- 결과는 이 폴더의 새계산_결과.csv에 저장한다(본문·출처표에서 '새 계산'으로 표시).

실행
  PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python -B 새계산_유성구.py
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[2]  # .../경진대회_메인
T4 = MAIN / "4_머신러닝" / "결과_표"
OUT = HERE / "새계산_결과.csv"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """이항 비율의 Wilson 95% 구간."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def main() -> None:
    v4 = pd.read_csv(T4 / "V4_유성구_유형별_우선순위.csv", encoding="utf-8-sig")
    t7e = pd.read_csv(T4 / "T07e_유성구_변수별_기대확대.csv", encoding="utf-8-sig")

    col_n = "유성구 화재(2021–2024)"
    col_o = "관측 번진 화재"
    col_e = "기대 확대 건수(전국 기준)"
    col_g = "점수표 등급"
    col_s = "점수표 총점"

    n_all = int(v4[col_n].sum())
    o_all = int(v4[col_o].sum())
    e_all = float(v4[col_e].sum())
    assert n_all == 242 and o_all == 22, (n_all, o_all)

    rows: list[dict] = []

    def add(name, value, definition, unit=""):
        rows.append({"항목": name, "값": value, "정의·조건": definition, "단위": unit})

    # 1) 점수표 등급별 유성구 화재·관측 번진·기대 확대 건수
    order = ["낮음", "보통", "높음", "매우 높음"]
    g = (
        v4.groupby(col_g)
        .agg(칸수=(col_n, "size"), 화재=(col_n, "sum"), 관측번진=(col_o, "sum"), 기대E=(col_e, "sum"),
             총점_최소=(col_s, "min"), 총점_최대=(col_s, "max"))
        .reindex(order)
    )
    for grade, r in g.iterrows():
        n, o, e = int(r["화재"]), int(r["관측번진"]), float(r["기대E"])
        lo, hi = wilson(o, n)
        add(f"등급 {grade}: 칸 수", int(r["칸수"]), f"V4 17칸 중 점수표 등급이 '{grade}'인 칸(총점 {int(r['총점_최소'])}~{int(r['총점_최대'])}점)", "칸")
        add(f"등급 {grade}: 유성구 화재", n, "유성구 주거화재 2021–2024, 등급별 합", "건")
        add(f"등급 {grade}: 화재 비중", round(100 * n / n_all, 1), "등급별 화재 / 유성구 화재 242건", "%")
        add(f"등급 {grade}: 관측 번진 화재", o, "유성구 기록에서 번진 화재(관측)", "건")
        add(f"등급 {grade}: 관측 확대율", round(100 * o / n, 1), f"관측 번진 / 화재, Wilson 95% 구간 {100*lo:.1f}~{100*hi:.1f}%", "%")
        add(f"등급 {grade}: 기대 확대 건수 E", round(e, 1), "전국 M1 로지스틱(2023 보정) 예측 확률의 합(모형 계산값)", "건")

    hi_mask = v4[col_g].isin(["높음", "매우 높음"])
    n_hi, o_hi, e_hi = int(v4.loc[hi_mask, col_n].sum()), int(v4.loc[hi_mask, col_o].sum()), float(v4.loc[hi_mask, col_e].sum())
    lo, hi = wilson(o_hi, o_all)
    add("높음 이상: 유성구 화재", n_hi, "점수표 등급 '높음'·'매우 높음' 칸(총점 7점 이상)의 화재 합", "건")
    add("높음 이상: 화재 비중", round(100 * n_hi / n_all, 1), "높음 이상 화재 / 242건", "%")
    add("높음 이상: 관측 번진 화재", o_hi, "높음 이상 칸의 관측 번진 화재 합", "건")
    add("높음 이상: 번진 화재 중 비중", round(100 * o_hi / o_all, 1),
        f"높음 이상 칸의 관측 번진 / 유성구 관측 번진 22건, Wilson 95% 구간 {100*lo:.1f}~{100*hi:.1f}%", "%")
    lo2, hi2 = wilson(o_hi, n_hi)
    add("높음 이상: 관측 확대율", round(100 * o_hi / n_hi, 1), f"Wilson 95% 구간 {100*lo2:.1f}~{100*hi2:.1f}%", "%")
    n_lo, o_lo = n_all - n_hi, o_all - o_hi
    lo3, hi3 = wilson(o_lo, n_lo)
    add("낮음·보통: 관측 확대율", round(100 * o_lo / n_lo, 1), f"{o_lo}/{n_lo}건, Wilson 95% 구간 {100*lo3:.1f}~{100*hi3:.1f}%", "%")
    add("높음 이상: 기대 확대 건수 E", round(e_hi, 1), "모형 계산값(전국 M1, 2023 보정)", "건")
    add("높음 이상: E 비중", round(100 * e_hi / e_all, 1), "높음 이상 E / 유성구 전체 E 35.4건", "%")

    # 1-1) 등급 묶음별 관측/기대 비(O/E, 정확 포아송 구간; E는 고정값으로 봄 — 2·3단계와 같은 방식)
    from scipy.stats import chi2

    def poisson_ci(o: int) -> tuple[float, float]:
        lo_ = 0.0 if o == 0 else chi2.ppf(0.025, 2 * o) / 2
        hi_ = chi2.ppf(0.975, 2 * (o + 1)) / 2
        return lo_, hi_

    for name, o, e in [("높음 이상", o_hi, e_hi), ("낮음·보통", o_lo, e_all - e_hi)]:
        plo, phi = poisson_ci(o)
        add(f"{name}: 관측/기대 비(O/E)", round(o / e, 2),
            f"관측 번진 {o}건 / 기대 {e:.1f}건, 정확 포아송 95% 구간 {plo/e:.2f}~{phi/e:.2f} (탐색적 하위 묶음, 건수 작음)", "")

    # 2) 철근콘크리트계가 아닌 구조(T07e 구조군 합)
    s = t7e[t7e["변수"] == "구조군"]
    nonrc = s[s["범주"] != "철근콘크리트계"]
    add("비철근콘크리트 구조: 유성구 화재", int(nonrc["화재"].sum()), "T07e 구조군 중 철근콘크리트계를 뺀 5개 군의 합(조적·가설·목조·철골·샌드위치; 유성구에 기타·혼합 0건)", "건")
    add("비철근콘크리트 구조: 관측 번진 화재", int(nonrc["관측_번진"].sum()), "같은 칸들의 관측 번진 합", "건")
    add("비철근콘크리트 구조: 기대 확대 건수 E", round(float(nonrc["E"].sum()), 1), "모형 계산값", "건")
    add("비철근콘크리트 구조: E 비중", round(float(nonrc["E 비중(%)"].sum()), 1), "T07e E 비중 합", "%")

    # 3) 1층 건물(T07e 층수3)의 관측 번진 비중
    f1 = t7e[(t7e["변수"] == "층수3") & (t7e["범주"] == "1층")].iloc[0]
    lo4, hi4 = wilson(int(f1["관측_번진"]), o_all)
    add("1층 건물: 번진 화재 중 비중", round(100 * f1["관측_번진"] / o_all, 1),
        f"1층 건물 화재 {int(f1['화재'])}건의 관측 번진 {int(f1['관측_번진'])}건 / 22건, Wilson 95% 구간 {100*lo4:.1f}~{100*hi4:.1f}%", "%")

    # 4) 주택용소방시설 설치 대상 유형(소방청 안내: 단독·다중·다가구, 연립·다세대)의 화재 비중
    h = t7e[t7e["변수"] == "주거유형"].set_index("범주")
    tgt = ["단독", "다가구·다중", "연립·다세대"]
    n_tgt = int(h.loc[tgt, "화재"].sum())
    add("주택용소방시설 대상 유형: 유성구 화재", n_tgt, "분석 주거유형 묶음 중 단독(32)+다가구·다중(91)+연립·다세대(12). 분석 묶음 기준이며 법적 대상 판정이 아님", "건")
    add("주택용소방시설 대상 유형: 화재 비중", round(100 * n_tgt / n_all, 1), "위 화재 / 242건", "%")

    # 4-1) 2024 시험(전국, 대전 제외)에서 점수표 '높음' 이상 등급의 화재·번진 화재 비중(T05j 건수 합)
    t5j = pd.read_csv(T4 / "T05j_점수표_등급별_2024.csv", encoding="utf-8-sig").set_index("등급")
    hi_g = ["높음", "매우 높음"]
    n_fire, n_spread = int(t5j["화재"].sum()), int(t5j["번진"].sum())
    add("2024 시험: 높음 이상 등급의 화재 비중", round(100 * t5j.loc[hi_g, "화재"].sum() / n_fire, 1),
        f"T05j 건수 합: ({int(t5j.loc['높음','화재'])}+{int(t5j.loc['매우 높음','화재'])}) / {n_fire}건", "%")
    add("2024 시험: 높음 이상 등급의 번진 화재 비중", round(100 * t5j.loc[hi_g, "번진"].sum() / n_spread, 1),
        f"T05j 건수 합: ({int(t5j.loc['높음','번진'])}+{int(t5j.loc['매우 높음','번진'])}) / {n_spread}건", "%")

    # 5) 단순 산술
    add("유성구 관측 번진 화재 연평균", round(o_all / 4, 1), "2021–2024년 22건 / 4년", "건/년")
    top2 = v4.sort_values("부담 순위(기대 확대 건수)").head(2)
    add("부담 순위 1·2위 칸의 화재 비중", round(100 * top2[col_n].sum() / n_all, 1),
        "철근콘크리트계 2~5층 다가구·다중(89) + 철근콘크리트계 6층 이상 아파트(102) / 242건", "%")
    add("부담 순위 1·2위 칸의 관측 번진 화재", int(top2[col_o].sum()), "6 + 4건", "건")

    # ---------------- 검증 ② 반영으로 더한 계산 (2026-11-04) ----------------
    from scipy.stats import beta, binomtest, poisson

    # 6) 두 등급 묶음 O/E의 비: 관측 22건을 고정한 조건부 이항(정확) 구간과 양측 p
    e_lo = e_all - e_hi
    p0 = e_hi / (e_hi + e_lo)
    cp_lo = beta.ppf(0.025, o_hi, o_all - o_hi + 1)
    cp_hi = beta.ppf(0.975, o_hi + 1, o_all - o_hi)
    to_ratio = lambda p: (p / (1 - p)) * (e_lo / e_hi)
    ratio = (o_hi / e_hi) / (o_lo / e_lo)
    from scipy.stats import binom
    pval = binomtest(o_hi, o_all, p0).pvalue
    p_dbl = min(1.0, 2 * binom.sf(o_hi - 1, o_all, p0))
    add("O/E 비(7점 이상 / 7점 미만)", round(ratio, 2),
        f"정확 95% 구간 {to_ratio(cp_lo):.2f}~{to_ratio(cp_hi):.2f}, 양측 p {pval:.2f}(최소 우도 방식)·{p_dbl:.2f}(단측 두 배) "
        f"(관측 22건 고정 조건부 이항, 귀무 몫 E 비율 {p0:.3f}; 탐색적)", "")

    # 7) 대상 기준(총점 문턱) 민감도와 건당 위험 순위의 일치
    col_r = "건당 위험 순위(평균 예측 확률)"
    for thr in [5, 6, 7, 8, 9]:
        m = v4[col_s] >= thr
        add(f"총점 {thr}점 이상: 칸·화재·관측 번진·E", f"{int(m.sum())}칸, {int(v4.loc[m, col_n].sum())}건, "
            f"{int(v4.loc[m, col_o].sum())}건, {float(v4.loc[m, col_e].sum()):.1f}건", "유성구 V4 17칸 기준 문턱 민감도", "")
    hi9 = set(v4.loc[v4[col_s] >= 7].index)
    top9 = set(v4.loc[v4[col_r] <= len(hi9)].index)
    add("7점 이상 칸 = 건당 위험 순위 상위 칸", "예" if hi9 == top9 else "아니오",
        f"7점 이상 {len(hi9)}칸과 건당 위험 순위 1~{len(hi9)}위 칸이 같은지(V4)", "")
    has6 = bool((v4[col_s] == 6).any())
    add("유성구 칸에 총점 6점 칸이 있는가", "예" if has6 else "아니오", "V4 17칸의 점수표 총점", "")

    # 8) 검정력(가정 기반): 7점 이상 유형 번진 화재 연 2.75건(4년 11건)이 절반으로 줄 때,
    #    정확 포아송 단측 검정(α 0.05)으로 감소를 확인할 확률
    lam0 = o_hi / 4
    for yrs in [2, 3, 5, 10]:
        mu0, mu1 = lam0 * yrs, lam0 * yrs / 2
        c = -1
        while poisson.cdf(c + 1, mu0) <= 0.05:
            c += 1
        power = poisson.cdf(c, mu1) if c >= 0 else 0.0
        add(f"검정력 {yrs}년", round(power, 2),
            f"가정: 기준 연 {lam0:.2f}건, 절반 감소, 정확 포아송 단측 α 0.05(기각 문턱 {c}건 이하)", "")

    # 9) 유성구 비중의 정확 이항 검정(기준 비율은 고정값으로 봄)
    for name, k, n, refs in [("0~5시 화재", 46, 242, [("전국(대전 제외)", 0.148), ("대전", 0.174)]),
                             ("전기적 요인", 97, 242, [("전국(대전 제외)", 0.295)])]:
        lo_, hi_ = wilson(k, n)
        add(f"유성구 {name} 비중", round(100 * k / n, 1), f"{k}/{n}건, Wilson 95% 구간 {100*lo_:.1f}~{100*hi_:.1f}%", "%")
        for rn, rp in refs:
            add(f"유성구 {name} 대 {rn} {100*rp:.1f}%: 양측 p", round(binomtest(k, n, rp).pvalue, 4),
                "정확 이항 검정, 건물 구성 미보정(탐색적)", "")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(g.to_string())
    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
