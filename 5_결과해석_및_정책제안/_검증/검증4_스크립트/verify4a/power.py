# 검증 4a 3부: 검정력(기준 연 건수 고정, 절반 감소, 정확 포아송 단측 α=0.05) + 민감도
import numpy as np
from scipy import stats

ALPHA = 0.05

def crit_fixed(mu0, alpha=ALPHA):
    """P(X <= c | mu0) <= alpha 인 가장 큰 c (없으면 -1)."""
    c = -1
    x = 0
    while stats.poisson.cdf(x, mu0) <= alpha:
        c = x; x += 1
    return c

def power_fixed(lam0, T, ratio=0.5, alpha=ALPHA):
    mu0 = lam0 * T; mu1 = lam0 * ratio * T
    c = crit_fixed(mu0, alpha)
    size = stats.poisson.cdf(c, mu0) if c >= 0 else 0.0
    pw = stats.poisson.cdf(c, mu1) if c >= 0 else 0.0
    return c, size, pw

def power_fixed_midp(lam0, T, ratio=0.5, alpha=ALPHA):
    mu0 = lam0 * T; mu1 = lam0 * ratio * T
    c = -1; x = 0
    while stats.poisson.cdf(x - 1, mu0) + 0.5 * stats.poisson.pmf(x, mu0) <= alpha:
        c = x; x += 1
    return c, (stats.poisson.cdf(c, mu1) if c >= 0 else 0.0)

def power_two_sample(lam0, T, pre_years=4, ratio=0.5, alpha=ALPHA, ymax_sd=10):
    """기준 기간(4년) 관측도 포아송 잡음이 있는 경우: 조건부 이항 정확 검정(단측)."""
    mu_pre = lam0 * pre_years; mu_post = lam0 * ratio * T
    pi0 = T / (T + pre_years)
    xs = np.arange(0, int(mu_post + ymax_sd * np.sqrt(mu_post) + 20))
    ys = np.arange(0, int(mu_pre + ymax_sd * np.sqrt(mu_pre) + 20))
    px = stats.poisson.pmf(xs, mu_post); py = stats.poisson.pmf(ys, mu_pre)
    pw = 0.0
    for x, pxx in zip(xs, px):
        n = x + ys
        pv = stats.binom.cdf(x, n, pi0)   # 단측: 사후 건수가 적을수록
        pw += pxx * float((py * (pv <= alpha)).sum())
    return pw

def power_nb_fixed(lam0, T, ratio=0.5, phi=2.0, alpha=ALPHA, nsim=200000, seed=1):
    """해마다 변동(과산포, 분산 = phi × 평균)을 둔 경우: 고정 기준 포아송 검정을 그대로 쓸 때의 검정력(모의실험)."""
    rng = np.random.default_rng(seed)
    mu1 = lam0 * ratio * T
    # 음이항: 평균 mu1, 분산 phi*mu1 → r = mu1/(phi-1), p = 1/phi
    r = mu1 / (phi - 1); p = 1 / phi
    x = rng.negative_binomial(r, p, size=nsim)
    c = crit_fixed(lam0 * T, alpha)
    return float((x <= c).mean())

cases = [("유성구", 2.75, 1), ("유성구", 2.75, 2), ("유성구", 2.75, 3), ("유성구", 2.75, 4),
         ("대전", 15.5, 1), ("대전", 15.5, 2), ("대전", 15.5, 3)]
print("구분, 기준 연 건수, 기간, 임계값 c, 실제 크기(≤0.05), 검정력(고정 기준), 검정력(mid-p), 검정력(기준 4년 관측도 잡음), 검정력(과산포 φ=2, 고정 기준 검정)")
for nm, lam, T in cases:
    c, size, pw = power_fixed(lam, T)
    cm, pwm = power_fixed_midp(lam, T)
    pw2 = power_two_sample(lam, T)
    pwnb = power_nb_fixed(lam, T)
    print(f"{nm}, {lam}, {T}년, c={c}, size={size:.4f}, {pw:.4f}, {pwm:.4f}, {pw2:.4f}, {pwnb:.4f}")

# 거꾸로: 연 15.5건 기준에서 검정력 0.8 이 되려면 필요한 감소율(1년·2년)
print()
for nm, lam, T in [("대전", 15.5, 1), ("대전", 15.5, 2), ("유성구", 2.75, 2)]:
    for ratio in [0.4, 0.5, 0.6, 0.7, 0.75, 0.8]:
        c, size, pw = power_fixed(lam, T, ratio)
        print(f"{nm} {T}년, 비율 {ratio:.2f}(감소 {1-ratio:.0%}): 검정력 {pw:.3f}")
    print()
