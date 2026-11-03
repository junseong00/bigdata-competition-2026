# -*- coding: utf-8 -*-
import math
from scipy import stats
def wil(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round((c - h) * 100, 1), round((c + h) * 100, 1)
print("0~5시 46/242 vs 전국(대전 제외) 14.8%: p =", round(stats.binomtest(46, 242, 0.148).pvalue, 3), "Wilson", wil(46, 242))
print("0~5시 46/242 vs 대전 17.4%: p =", round(stats.binomtest(46, 242, 0.174).pvalue, 3))
k2 = round(0.401 * 242)
print("전기적 요인", k2, "/242 vs 29.5%: p =", f"{stats.binomtest(k2, 242, 0.295).pvalue:.5f}", "Wilson", wil(k2, 242))
k3 = round(0.149 * 242)
print("절연열화 단락", k3, "/242 vs 5.5%: p =", f"{stats.binomtest(k3, 242, 0.055).pvalue:.2e}")
print("0~5시 확대 4/46 Wilson", wil(4, 46))
