"""상관관계·통계 분석 노트북(01~07)이 함께 쓰는 계산 함수.

- 연관성: 편향 보정 Cramér's V, BH 보정, 범주별 비율·위험차·오즈비(조정 전)
- 로지스틱 회귀: 군집 강건(시군구) 표준오차, 오즈비 표, 변수별 결합 Wald 검정(F 보정), 일반화 VIF
- 주변 표준화(g-계산): 조정 위험(%)과 위험차(%p), 델타법 95% 신뢰구간(가중 표준화 가능)
- 층화 분석: Mantel-Haenszel 오즈비(RGB 분산)와 위험차(Sato 분산), 공통 지지, 시군구 군집 부트스트랩
- 분위수 회귀 군집 강건 공분산(Parente-Santos Silva), 두 단계 EB용 Paule-Mandel τ²와 시군구 로짓 이동량
- 가중(역확률 가중) 로지스틱과 군집 샌드위치 공분산
- 중첩 무작위 절편 혼합효과 로지스틱(라플라스 근사 최대우도)

모든 함수는 pandas DataFrame을 받아 표(DataFrame 또는 dict)를 돌려준다. 그림은 노트북에서 그린다.
"""
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

Z975 = stats.norm.ppf(0.975)


# ---------------------------------------------------------------- 연관성
def cramers_v(x, y):
    """카이제곱 독립성 검정과 편향 보정 Cramér's V(Bergsma 2013).

    표본이 크면 보정 전후 값이 거의 같다. 범주가 많은 변수끼리는 보정 전 값이 부풀 수 있어 보정 값을 쓴다.
    """
    tab = pd.crosstab(x, y)
    tab = tab.loc[tab.sum(axis=1) > 0, tab.sum(axis=0) > 0]
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    n = tab.values.sum()
    r, k = tab.shape
    phi2c = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    v = np.sqrt(phi2c / min(kc - 1, rc - 1)) if min(kc, rc) > 1 else np.nan
    return {"카이제곱": float(chi2), "자유도": int(dof), "p": float(p), "V": float(v), "n": int(n)}


def bh(pvalues):
    """Benjamini-Hochberg 보정 q값. 결측 p값은 보정에서 빼고 결측으로 둔다."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def woolf_or(k1, n1, k0, n0):
    """조정 전 오즈비와 Woolf 95% CI. 칸에 0이 있으면 모든 칸에 0.5를 더한다."""
    a, b, c, d = float(k1), float(n1 - k1), float(k0), float(n0 - k0)
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    lor = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return float(np.exp(lor)), float(np.exp(lor - Z975 * se)), float(np.exp(lor + Z975 * se))


def level_table(d, factor, y, ref, order=None):
    """범주별 사건 비율(Wilson 95% CI)과 기준 범주 대비 위험차(Newcombe 95% CI)·오즈비(Woolf 95% CI). 결과가 결측인 행은 뺀다."""
    d = d[d[y].notna()]
    g = d.groupby(factor, observed=True)[y].agg(n="size", k="sum")
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    g["k"] = g["k"].astype(int)
    lo, hi = proportion_confint(g["k"], g["n"], alpha=0.05, method="wilson")
    k0, n0 = int(g.loc[ref, "k"]), int(g.loc[ref, "n"])
    rows = []
    for lvl, r in g.iterrows():
        k1, n1 = int(r["k"]), int(r["n"])
        row = {"변수": factor, "범주": lvl, "n": n1, "사건": k1, "비율(%)": k1 / n1 * 100,
               "비율_하한": lo[lvl] * 100, "비율_상한": hi[lvl] * 100, "기준": lvl == ref}
        if lvl == ref:
            row.update({"위험차(%p)": 0.0, "위험차_하한": np.nan, "위험차_상한": np.nan, "OR": 1.0, "OR_하한": np.nan, "OR_상한": np.nan})
        else:
            l, h = confint_proportions_2indep(k1, n1, k0, n0, method="newcomb", compare="diff")
            o, ol, oh = woolf_or(k1, n1, k0, n0)
            row.update({"위험차(%p)": (k1 / n1 - k0 / n0) * 100, "위험차_하한": l * 100, "위험차_상한": h * 100,
                        "OR": o, "OR_하한": ol, "OR_상한": oh})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 로지스틱 회귀
def fit_logit(formula, d, cluster="시군구ID", cov_type="cluster"):
    """로지스틱 회귀.

    cov_type="cluster": 시군구 군집 강건(sandwich) 표준오차(기본). 같은 시군구 화재끼리 닮은 점을 반영한다.
    cov_type="nonrobust" 또는 "HC1": 군집 정보가 없거나(2025년) 군집 하나로만 식별되는 계수를 볼 때.
    d에는 모형에 쓰는 열의 결측이 없어야 한다(행이 빠지면 군집 번호가 어긋나므로 확인한다).
    """
    kw = {}
    if cov_type == "cluster":
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": pd.factorize(d[cluster])[0]}}
    elif cov_type != "nonrobust":
        kw = {"cov_type": cov_type}
    res = smf.logit(formula, data=d).fit(disp=0, maxiter=300, method="newton", **kw)
    assert int(res.nobs) == len(d), "모형에서 결측으로 빠진 행이 있습니다"
    assert res.mle_retvals.get("converged", True), "최대우도 추정이 수렴하지 않았습니다"
    return res


def design_info(res):
    """식(formula)으로 만든 설계 행렬 정보. statsmodels 0.15부터는 model_spec에 들어 있다."""
    md = res.model.data
    di = getattr(md, "design_info", None)
    return di if di is not None else md.model_spec


def var_of_term(term):
    """patsy 항 이름에서 변수 이름을 뽑는다. 예: "C(주거유형, Treatment('아파트'))" → "주거유형"."""
    if ":" in term:
        return ":".join(var_of_term(t) for t in term.split(":"))
    if term.startswith("C("):
        return term[2:].split(",")[0].split(")")[0].strip()
    return term


def level_of_column(col):
    """설계 행렬 열 이름에서 범주 이름을 뽑는다. 예: "C(주거유형, ...)[T.단독]" → "단독"."""
    if ":" in col:
        return ":".join(level_of_column(c) for c in col.split(":"))
    return col.split("[T.", 1)[1][:-1] if "[T." in col else col


def or_table(res, model_name=None, exp=True):
    """회귀계수를 오즈비(95% CI)로 바꾼 표. exp=False면 계수 그대로(선형 회귀 등)."""
    di = design_info(res)
    ci = res.conf_int()
    f = np.exp if exp else (lambda v: v)
    rows = []
    for term, sl in di.term_name_slices.items():
        if term == "Intercept":
            continue
        for col in di.column_names[sl]:
            b = res.params[col]
            rows.append({"모형": model_name, "변수": var_of_term(term), "범주": level_of_column(col),
                         "OR": f(b), "OR_하한": f(ci.loc[col, 0]), "OR_상한": f(ci.loc[col, 1]),
                         "p": float(res.pvalues[col]), "계수": float(b), "표준오차": float(res.bse[col])})
    return pd.DataFrame(rows)


def term_wald(res, model_name=None):
    """변수(항)별 결합 Wald 검정(적합에 쓴 공분산 그대로). 범주가 여러 개인 변수의 '전체 효과'를 본다."""
    t = res.wald_test_terms(skip_single=False, scalar=True).table
    t = t.drop(index="Intercept", errors="ignore")
    return pd.DataFrame({"모형": model_name, "변수": [var_of_term(i) for i in t.index],
                         "Wald 카이제곱": t["statistic"].astype(float).values,
                         "자유도": t["df_constraint"].astype(int).values, "p": t["pvalue"].astype(float).values})


def gvif(res):
    """일반화 분산팽창계수(Fox & Monette 1992). GVIF^(1/(2·자유도))가 2를 넘으면 다중공선성이 크다고 본다."""
    di = design_info(res)
    X = pd.DataFrame(res.model.exog, columns=res.model.exog_names)
    keep = [c for c in X.columns if c != "Intercept"]
    R = np.corrcoef(X[keep].values, rowvar=False)
    _, logdet_all = np.linalg.slogdet(R)
    pos = {c: i for i, c in enumerate(keep)}
    rows = []
    for term, sl in di.term_name_slices.items():
        if term == "Intercept":
            continue
        idx = [pos[c] for c in di.column_names[sl]]
        oth = [i for i in range(len(keep)) if i not in idx]
        _, ld1 = np.linalg.slogdet(R[np.ix_(idx, idx)])
        _, ld2 = np.linalg.slogdet(R[np.ix_(oth, oth)])
        g = float(np.exp(ld1 + ld2 - logdet_all))
        rows.append({"변수": var_of_term(term), "자유도": len(idx), "GVIF": g, "GVIF^(1/(2·자유도))": g ** (1 / (2 * len(idx)))})
    return pd.DataFrame(rows)


def std_risks(res, d, var, ref, levels=None, model_name=None, weights=None):
    """주변 표준화(g-계산). d의 모든 행에서 var만 한 범주로 바꿔 예측한 평균 위험과, 기준 범주 대비 위험차.

    다른 변수의 분포는 d 그대로 둔다(d를 하위 집단으로 넘기면 그 집단에 표준화한 값).
    weights를 주면 가중 평균(예: 역확률 가중으로 전체 표본에 맞춘 표준화)으로 계산한다.
    신뢰구간은 델타법이며 res의 공분산(보통 군집 강건)을 쓴다.
    """
    di = design_info(res)
    b = res.params.values
    V = res.cov_params().values
    cats = d[var].cat.categories
    levels = list(cats) if levels is None else list(levels)
    risk, grad = {}, {}
    for lvl in levels:
        dd = d.copy()
        dd[var] = pd.Categorical([lvl] * len(dd), categories=cats)
        X = np.asarray(patsy.build_design_matrices([di], dd)[0])
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
        risk[lvl] = np.average(p, weights=w)
        grad[lvl] = np.average(X * (p * (1 - p))[:, None], axis=0, weights=w)
    rows = []
    for lvl in levels:
        se_r = np.sqrt(grad[lvl] @ V @ grad[lvl])
        g = grad[lvl] - grad[ref]
        se = np.sqrt(max(g @ V @ g, 0.0))
        rd = risk[lvl] - risk[ref]
        rows.append({"모형": model_name, "변수": var, "범주": lvl, "n": len(d), "조정 위험(%)": risk[lvl] * 100,
                     "위험_하한": (risk[lvl] - Z975 * se_r) * 100, "위험_상한": (risk[lvl] + Z975 * se_r) * 100,
                     "조정 위험차(%p)": rd * 100,
                     "위험차_하한": (rd - Z975 * se) * 100 if lvl != ref else np.nan,
                     "위험차_상한": (rd + Z975 * se) * 100 if lvl != ref else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 층화 분석
def mh_compare(d, exposed, reference, strata, y):
    """비슷한 화재끼리 비교: strata의 모든 조합(층)을 만들고, 두 집단이 함께 있는 층만으로 Mantel-Haenszel 추정을 한다.

    exposed·reference: d와 같은 길이의 불리언 Series(비교할 두 집단, 겹치면 안 됨).
    돌려주는 값: 조정 전 OR·위험차, MH OR(RGB 95% CI), MH 위험차(Sato 95% CI), CMH 검정 p, 공통 지지 비율.
    """
    exposed, reference = exposed.fillna(False).astype(bool), reference.fillna(False).astype(bool)
    assert not (exposed & reference).any(), "비교군과 기준군이 겹칩니다"
    assert d.loc[exposed | reference, strata + [y]].notna().all().all(), "층 변수나 결과에 결측이 있습니다"
    sub = d.loc[exposed | reference, strata + [y]].copy()
    sub["_e"] = exposed[exposed | reference].astype(int).values
    g = sub.groupby(strata + ["_e"], observed=True)[y].agg(["sum", "size"]).unstack("_e")
    both = g[("size", 1)].notna() & g[("size", 0)].notna()
    gg = g[both]
    a, n1 = gg[("sum", 1)].to_numpy(float), gg[("size", 1)].to_numpy(float)
    c, n0 = gg[("sum", 0)].to_numpy(float), gg[("size", 0)].to_numpy(float)
    N = n1 + n0
    tables = np.stack([np.stack([a, n1 - a], axis=1), np.stack([c, n0 - c], axis=1)], axis=1)   # (층, 2, 2)
    st = StratifiedTable(tables.transpose(1, 2, 0))
    or_lo, or_hi = st.oddsratio_pooled_confint()
    # MH 위험차와 Sato(1989) 분산: 층이 작고 많아도(희소 자료) 일치하는 분산 추정량
    W = (n1 * n0 / N).sum()
    rd = ((a * n0 - c * n1) / N).sum() / W
    P = (n1 ** 2 * c - n0 ** 2 * a + n1 * n0 * (n0 - n1) / 2) / N ** 2
    Q = (a * (n0 - c) + c * (n1 - a)) / (2 * N)
    se_rd = np.sqrt(max((rd * P.sum() + Q.sum()) / W ** 2, 0.0))
    k1, m1 = float(sub.loc[sub["_e"] == 1, y].sum()), int((sub["_e"] == 1).sum())
    k0, m0 = float(sub.loc[sub["_e"] == 0, y].sum()), int((sub["_e"] == 0).sum())
    o, ol, oh = woolf_or(k1, m1, k0, m0)
    return {
        "비교군 n": m1, "기준군 n": m0, "비교군 비율(%)": k1 / m1 * 100, "기준군 비율(%)": k0 / m0 * 100,
        "조정 전 위험차(%p)": (k1 / m1 - k0 / m0) * 100, "조정 전 OR": o, "조정 전 OR_하한": ol, "조정 전 OR_상한": oh,
        "층 수(두 집단 모두 있음)": int(both.sum()), "비교군 공통지지(%)": n1.sum() / m1 * 100, "기준군 공통지지(%)": n0.sum() / m0 * 100,
        "MH OR": float(st.oddsratio_pooled), "MH OR_하한": float(or_lo), "MH OR_상한": float(or_hi),
        "CMH p": float(st.test_null_odds(correction=False).pvalue),
        "MH 위험차(%p)": rd * 100, "MH 위험차_하한": (rd - Z975 * se_rd) * 100, "MH 위험차_상한": (rd + Z975 * se_rd) * 100,
    }


# ---------------------------------------------------------------- 검정 보정
def wald_F(wald_table, n_clusters):
    """군집 강건 Wald 카이제곱(q 자유도)을 F = χ²/q, 자유도 (q, G−1)로 바꾼 p값을 붙인다(군집 수 G가 유한할 때의 보정)."""
    t = wald_table.copy()
    t["F"] = t["Wald 카이제곱"] / t["자유도"]
    t["p(F)"] = stats.f.sf(t["F"], t["자유도"], n_clusters - 1)
    return t


# ---------------------------------------------------------------- 층화 분석: 군집 부트스트랩
def mh_cluster_boot(d, exposed, reference, strata, y, cluster="시군구ID", B=500, seed=20261103):
    """MH 오즈비·위험차의 시군구 군집 부트스트랩 95% 백분위 구간.

    시군구를 복원 추출하고, 뽑힌 시군구의 층별 집계를 다시 더해 MH 값을 계산한다.
    층 정의와 '두 집단이 함께 있는 층만 쓴다'는 규칙은 mh_compare와 같다(부트스트랩 표본마다 다시 적용).
    """
    exposed, reference = exposed.fillna(False).astype(bool), reference.fillna(False).astype(bool)
    keep = exposed | reference
    assert d.loc[keep, strata + [y, cluster]].notna().all().all(), "층·결과·군집 변수에 결측이 있습니다"
    sub = d.loc[keep, strata + [y, cluster]].copy()
    e = exposed[keep].to_numpy()
    sid = sub.groupby(strata, observed=True, sort=False).ngroup().to_numpy()
    cid, _ = pd.factorize(sub[cluster])
    yy = sub[y].to_numpy(float)
    C, S = cid.max() + 1, sid.max() + 1
    def mat(mask, val):
        m = np.zeros((C, S))
        np.add.at(m, (cid[mask], sid[mask]), val[mask])
        return m
    A_ = mat(e, yy); N1 = mat(e, np.ones_like(yy)); C_ = mat(~e, yy); N0 = mat(~e, np.ones_like(yy))
    rng = np.random.default_rng(seed)
    out = np.full((B, 2), np.nan)
    for b in range(B):
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
        a, n1, c, n0 = w @ A_, w @ N1, w @ C_, w @ N0
        ok = (n1 > 0) & (n0 > 0)
        a, n1, c, n0 = a[ok], n1[ok], c[ok], n0[ok]
        N = n1 + n0
        num, den = (a * (n0 - c) / N).sum(), ((n1 - a) * c / N).sum()
        W = (n1 * n0 / N).sum()
        out[b] = [num / den if den > 0 else np.nan, ((a * n0 - c * n1) / N).sum() / W * 100]
    lo, hi = np.nanpercentile(out, [2.5, 97.5], axis=0)
    return {"MH OR_부트_하한": lo[0], "MH OR_부트_상한": hi[0], "MH 위험차_부트_하한": lo[1], "MH 위험차_부트_상한": hi[1], "부트스트랩 횟수": B}


# ---------------------------------------------------------------- 분위수 회귀: 군집 강건 공분산
def qr_cluster_cov(res, groups, kernel_A=True):
    """분위수 회귀의 군집 강건 공분산(Parente & Santos Silva 2016).

    V = A⁻¹ B A⁻¹. B = Σ_군집 (Σ ψ_i x_i)(Σ ψ_i x_i)ᵀ, ψ = q − 1{잔차<0}.
    A = (1/h) Σ K(잔차/h) x xᵀ (Powell 커널 추정). kernel_A=False면 statsmodels 'robust'와 같은 f̂(0)·XᵀX를 쓴다.
    커널(Epanechnikov)과 대역폭(Hall-Sheather, 척도 min(sd(y), IQR(잔차)/1.34))은 statsmodels QuantReg와 같게 맞췄다.
    """
    X = np.asarray(res.model.exog, float)
    yv = np.asarray(res.model.endog, float)
    e = np.asarray(res.resid, float)
    q = res.q
    n = len(e)
    z = stats.norm.ppf(q)
    hs = n ** (-1 / 3) * stats.norm.ppf(0.975) ** (2 / 3) * ((1.5 * stats.norm.pdf(z) ** 2) / (2 * z ** 2 + 1)) ** (1 / 3)
    iqr = np.subtract(*np.percentile(e, [75, 25]))
    h = min(np.std(yv), iqr / 1.34) * (stats.norm.ppf(q + hs) - stats.norm.ppf(q - hs))
    epa = lambda u: 0.75 * (1 - u ** 2) * (np.abs(u) <= 1)
    if kernel_A:
        A = (X * (epa(e / h) / h)[:, None]).T @ X
    else:
        A = epa(e / h).sum() / (n * h) * (X.T @ X)
    psi = q - (e < 0)
    groups = pd.Series(groups)
    assert groups.notna().all(), "군집 변수에 결측이 있습니다"
    gid, _ = pd.factorize(groups)
    G = gid.max() + 1
    Sg = np.zeros((G, X.shape[1]))
    np.add.at(Sg, gid, X * psi[:, None])
    Ai = np.linalg.pinv(A)
    corr = G / (G - 1) if G < n else 1.0          # 유한 군집 보정(군집이 관측 하나씩이면 statsmodels 'robust'와 같게 보정 없음)
    return corr * Ai @ (Sg.T @ Sg) @ Ai


# ---------------------------------------------------------------- 메타분석식 분산 추정(두 단계 EB)
def pm_tau2(est, var, tol=1e-10, maxit=500):
    """Paule-Mandel 방법의 단위 간 분산 τ²와 가중 평균 μ. est: 단위별 추정치, var: 단위별 표본분산."""
    est, var = np.asarray(est, float), np.asarray(var, float)
    k = len(est)
    def Q(t2):
        w = 1 / (var + t2)
        mu = (w * est).sum() / w.sum()
        return (w * (est - mu) ** 2).sum() - (k - 1), mu
    if Q(0.0)[0] <= 0:
        return 0.0, Q(0.0)[1]
    lo, hi = 0.0, 1.0
    while Q(hi)[0] > 0:
        hi *= 2
    for _ in range(maxit):
        mid = (lo + hi) / 2
        if Q(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    t2 = (lo + hi) / 2
    return t2, Q(t2)[1]


def unit_logit_shift(y, n, offset, units):
    """단위(시군구)마다 오프셋(지역 없는 모형의 선형예측)에 더해지는 로짓 이동량 δ와 그 분산(1/Σnp(1−p)).

    관측이 0건이거나 전부인 단위가 있어 양쪽에 0.5건씩 가상 관측을 더한다(단위 평균 오프셋에서).
    """
    df_ = pd.DataFrame({"y": y, "n": n, "o": offset, "u": units})
    rows = []
    for u, g in df_.groupby("u", sort=False):
        yy, nn, oo = g["y"].to_numpy(float), g["n"].to_numpy(float), g["o"].to_numpy(float)
        o_bar = np.average(oo, weights=nn)
        yy, nn, oo = np.r_[yy, 0.5], np.r_[nn, 1.0], np.r_[oo, o_bar]
        dlt = 0.0
        for _ in range(50):
            p = 1 / (1 + np.exp(-(oo + dlt)))
            g1 = (yy - nn * p).sum()
            h1 = (nn * p * (1 - p)).sum()
            step = g1 / h1
            dlt += step
            if abs(step) < 1e-10:
                break
        p = 1 / (1 + np.exp(-(oo + dlt)))
        rows.append({"단위": u, "δ": dlt, "분산": 1 / (nn * p * (1 - p)).sum(), "O": g["y"].sum(), "n": g["n"].sum()})
    return pd.DataFrame(rows).set_index("단위")


# ---------------------------------------------------------------- 혼합효과 로지스틱(라플라스 근사)
def _expit(x):
    return 1 / (1 + np.exp(-x))


class NestedLogitGLMM:
    """이항 로짓 + 중첩된 무작위 절편 2개(상위: 시도, 하위: 시군구)를 라플라스 근사 최대우도로 적합한다.

    logit p = Xβ + u[상위] + v[하위],  u ~ N(0, σ1²), v ~ N(0, σ2²)
    - 분산 모수 θ = (log σ1, log σ2)를 주면 (β, u, v)의 결합 최빈값을 뉴턴법으로 구하고(벌점 우도 최대화),
      그 점에서 무작위 효과를 라플라스 근사로 적분한 로그우도를 계산한다(lme4의 nAGQ=0과 같은 방식).
    - 바깥에서는 θ 두 개만 Nelder-Mead로 최적화한다.
    - 자료는 (설명변수 조합 × 하위 단위)별로 집계한 이항 자료(성공 y, 시행 n)를 받는다.
    """

    def __init__(self, y, n, X, g_up, g_low, xnames=None):
        self.y, self.n, self.X = np.asarray(y, float), np.asarray(n, float), np.asarray(X, float)
        self.g1, self.g2 = np.asarray(g_up, int), np.asarray(g_low, int)
        self.S, self.G, self.k = self.g1.max() + 1, self.g2.max() + 1, self.X.shape[1]
        self.xnames = xnames
        # 하위 단위가 하나의 상위 단위에만 속하는지 확인(중첩)
        pair = pd.DataFrame({"a": self.g1, "b": self.g2}).drop_duplicates()
        assert pair["b"].is_unique, "하위 단위가 여러 상위 단위에 걸쳐 있습니다(중첩 구조가 아님)"
        from scipy.special import gammaln
        self.const = (gammaln(self.n + 1) - gammaln(self.y + 1) - gammaln(self.n - self.y + 1)).sum()
        self.beta = np.zeros(self.k)
        self.u, self.v = np.zeros(self.S), np.zeros(self.G)

    def _eta(self, beta, u, v):
        return self.X @ beta + u[self.g1] + v[self.g2]

    def _hessian(self, w, s1, s2):
        X, g1, g2, k, S, G = self.X, self.g1, self.g2, self.k, self.S, self.G
        Xw = X * w[:, None]
        H = np.zeros((k + S + G, k + S + G))
        H[:k, :k] = X.T @ Xw
        M1 = np.zeros((S, k)); np.add.at(M1, g1, Xw)
        M2 = np.zeros((G, k)); np.add.at(M2, g2, Xw)
        H[k:k + S, :k] = M1; H[:k, k:k + S] = M1.T
        H[k + S:, :k] = M2; H[:k, k + S:] = M2.T
        H[k:k + S, k:k + S] = np.diag(np.bincount(g1, w, minlength=S) + 1 / s1 ** 2)
        H[k + S:, k + S:] = np.diag(np.bincount(g2, w, minlength=G) + 1 / s2 ** 2)
        C12 = np.zeros((S, G)); np.add.at(C12, (g1, g2), w)
        H[k:k + S, k + S:] = C12; H[k + S:, k:k + S] = C12.T
        return H

    def _penalized(self, beta, u, v, s1, s2):
        eta = self._eta(beta, u, v)
        ll = (self.y * eta - self.n * np.logaddexp(0, eta)).sum()
        return ll - 0.5 * (u @ u / s1 ** 2 + v @ v / s2 ** 2)

    def mode(self, s1, s2, maxit=100, tol=1e-9):
        """θ 고정 시 (β, u, v)의 결합 최빈값(벌점 우도 최대화, 뉴턴법 + 단계 절반)."""
        beta, u, v = self.beta.copy(), self.u.copy(), self.v.copy()
        k, S = self.k, self.S
        f_old = self._penalized(beta, u, v, s1, s2)
        for _ in range(maxit):
            eta = self._eta(beta, u, v)
            p = _expit(eta)
            r = self.y - self.n * p
            w = self.n * p * (1 - p)
            grad = np.r_[self.X.T @ r, np.bincount(self.g1, r, minlength=S) - u / s1 ** 2,
                         np.bincount(self.g2, r, minlength=self.G) - v / s2 ** 2]
            H = self._hessian(w, s1, s2)
            step = np.linalg.solve(H, grad)
            t = 1.0
            while True:
                nb, nu, nv = beta + t * step[:k], u + t * step[k:k + S], v + t * step[k + S:]
                f_new = self._penalized(nb, nu, nv, s1, s2)
                if f_new >= f_old - 1e-12 or t < 1e-6:
                    break
                t /= 2
            beta, u, v = nb, nu, nv
            if abs(f_new - f_old) < tol * (1 + abs(f_old)):
                f_old = f_new
                break
            f_old = f_new
        self.beta, self.u, self.v = beta, u, v
        return f_old

    def laplace_loglik(self, theta):
        s1, s2 = np.exp(theta)
        pen = self.mode(s1, s2)
        p = _expit(self._eta(self.beta, self.u, self.v))
        w = self.n * p * (1 - p)
        H = self._hessian(w, s1, s2)
        Hbb = H[self.k:, self.k:]
        _, logdet = np.linalg.slogdet(Hbb)
        return self.const + pen - 0.5 * logdet - 0.5 * (self.S * np.log(s1 ** 2) + self.G * np.log(s2 ** 2))

    def fit(self, starts=((0.3, 0.3), (0.1, 0.5), (0.6, 0.15)), bounds=(-7.0, 2.0)):
        """σ 시작값 여러 개에서 Nelder-Mead로 최적화하고, 수렴한 해 중 라플라스 로그우도가 가장 큰 해를 고른다."""
        import warnings as _w
        from scipy.optimize import minimize
        f = lambda th: -self.laplace_loglik(np.clip(th, *bounds))
        best = None
        self.starts_tried = []
        for s0 in starts:
            self.beta, self.u, self.v = np.zeros(self.k), np.zeros(self.S), np.zeros(self.G)
            r = minimize(f, np.log(np.asarray(s0, float)), method="Nelder-Mead",
                         options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 1500})
            self.starts_tried.append({"시작 σ": s0, "수렴": bool(r.success), "로그우도": -r.fun, "σ": tuple(np.exp(np.clip(r.x, *bounds)))})
            if r.success and (best is None or r.fun < best.fun):
                best = r
        if best is None:
            _w.warn("혼합효과 모형: 어떤 시작값에서도 최적화가 수렴하지 않았습니다")
            best = min((minimize(f, np.log(np.asarray(s0, float)), method="Nelder-Mead", options={"maxiter": 1500}) for s0 in starts), key=lambda r_: r_.fun)
        r = best
        self.theta = np.clip(r.x, *bounds)
        self.loglik = -r.fun
        self.opt = r
        self.laplace_loglik(self.theta)          # 최적점에서 최빈값을 다시 맞춘다
        # θ의 표준오차: 로그 σ 척도에서 수치 헤시안
        hstep = 1e-3
        Hth = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                ei, ej = np.eye(2)[i] * hstep, np.eye(2)[j] * hstep
                Hth[i, j] = (f(self.theta + ei + ej) - f(self.theta + ei - ej) - f(self.theta - ei + ej) + f(self.theta - ei - ej)) / (4 * hstep ** 2)
        self.laplace_loglik(self.theta)
        try:
            self.theta_cov = np.linalg.inv(Hth)
        except np.linalg.LinAlgError:
            self.theta_cov = np.full((2, 2), np.nan)
        s1, s2 = np.exp(self.theta)
        p = _expit(self._eta(self.beta, self.u, self.v))
        H = self._hessian(self.n * p * (1 - p), s1, s2)
        self.cov = np.linalg.inv(H)               # (β, u, v)의 근사 공분산(θ 불확실성은 넣지 않음)
        self.sigma = np.exp(self.theta)
        return self

    def summary(self):
        se = np.sqrt(np.diag(self.theta_cov)) if np.all(np.isfinite(self.theta_cov)) else np.full(2, np.nan)
        s = self.sigma
        tot = s[0] ** 2 + s[1] ** 2
        return {"σ_상위": s[0], "σ_상위_하한": np.exp(self.theta[0] - Z975 * se[0]), "σ_상위_상한": np.exp(self.theta[0] + Z975 * se[0]),
                "σ_하위": s[1], "σ_하위_하한": np.exp(self.theta[1] - Z975 * se[1]), "σ_하위_상한": np.exp(self.theta[1] + Z975 * se[1]),
                "σ_합성": np.sqrt(tot), "ICC(잠재척도)": tot / (tot + np.pi ** 2 / 3),
                "MOR": float(np.exp(np.sqrt(2 * tot) * stats.norm.ppf(0.75))), "로그우도(라플라스)": self.loglik}

    def unit_effects(self, nsim=4000, seed=20261103):
        """하위 단위별 합친 효과(u+v)의 최빈값, 근사 SD, 모의실험 순위 구간(낮은 쪽 1위)."""
        k, S, G = self.k, self.S, self.G
        idx_u = k + self.g_up_of_low()
        idx_v = k + S + np.arange(G)
        mean = self.u[self.g_up_of_low()] + self.v
        Cuu = self.cov[np.ix_(idx_u, idx_u)]
        Cvv = self.cov[np.ix_(idx_v, idx_v)]
        Cuv = self.cov[np.ix_(idx_u, idx_v)]
        cov = Cuu + Cvv + Cuv + Cuv.T
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(cov + 1e-10 * np.eye(G))
        draws = mean + (rng.standard_normal((nsim, G)) @ L.T)
        ranks = draws.argsort(axis=1).argsort(axis=1) + 1
        return pd.DataFrame({"효과": mean, "SD": sd, "순위": pd.Series(mean).rank(method="min").astype(int).to_numpy(),
                             "순위_하한": np.percentile(ranks, 2.5, axis=0), "순위_상한": np.percentile(ranks, 97.5, axis=0),
                             "평균보다_낮을_확률": (draws < 0).mean(axis=0)})

    def g_up_of_low(self):
        m = pd.DataFrame({"a": self.g1, "b": self.g2}).drop_duplicates().set_index("b")["a"]
        return m.reindex(np.arange(self.G)).to_numpy()


# ---------------------------------------------------------------- 가중 로지스틱(역확률 가중 민감도)
class WeightedLogitResult:
    """가중 로지스틱의 결과(점추정은 statsmodels GLM, 공분산은 직접 계산한 군집 강건 샌드위치)."""

    def __init__(self, glmres, V):
        self.model = glmres.model
        self.params = glmres.params
        idx = self.params.index
        self._V = pd.DataFrame(V, index=idx, columns=idx)
        self.bse = pd.Series(np.sqrt(np.diag(V)), index=idx)
        self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.params / self.bse)), index=idx)
        self.nobs = glmres.nobs

    def cov_params(self):
        return self._V

    def conf_int(self):
        return pd.DataFrame({0: self.params - Z975 * self.bse, 1: self.params + Z975 * self.bse})


def fit_logit_weighted(formula, d, weights, cluster="시군구ID"):
    """가중(예: 역확률 가중) 로지스틱. 공분산은 가중 점수의 군집 합으로 만든 샌드위치(CR1 소표본 보정 포함).

    statsmodels GLM은 가중치와 군집 공분산을 함께 쓸 때 '완전 지원 아님' 경고를 내므로 공분산을 직접 계산한다.
    가중치 추정의 불확실성은 넣지 않는다(민감도 분석 용도).
    """
    import warnings as _w
    import statsmodels.api as sm
    w = np.asarray(weights, float)
    assert d[cluster].notna().all() and np.isfinite(w).all(), "군집 변수나 가중치에 결측이 있습니다"
    with _w.catch_warnings():
        _w.filterwarnings("ignore", message=".*cov_type not fully supported.*")
        r = smf.glm(formula, data=d, family=sm.families.Binomial(), var_weights=w).fit(maxiter=300)
    assert int(r.nobs) == len(d), "모형에서 결측으로 빠진 행이 있습니다"
    assert r.converged, "가중 로지스틱이 수렴하지 않았습니다"
    X, y, p = np.asarray(r.model.exog), np.asarray(r.model.endog), np.asarray(r.fittedvalues)
    H = X.T @ (X * (w * p * (1 - p))[:, None])
    gid, _ = pd.factorize(d[cluster])
    Sg = np.zeros((gid.max() + 1, X.shape[1]))
    np.add.at(Sg, gid, X * (w * (y - p))[:, None])
    G, N, K = gid.max() + 1, X.shape[0], X.shape[1]
    Hi = np.linalg.inv(H)
    V = G / (G - 1) * (N - 1) / (N - K) * Hi @ (Sg.T @ Sg) @ Hi
    return WeightedLogitResult(r, V)
