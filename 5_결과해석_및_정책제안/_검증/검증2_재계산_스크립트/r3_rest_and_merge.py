# -*- coding: utf-8 -*-
"""독립 재계산 3: 노트북 출력(N084·N086~N088), 새 계산(N066·N067·N095~N101·N120)을 대조하고
r2 결과와 합쳐 출처표 120행 전체의 대조 상태를 만든다. 법령(N117~N119)은 웹 확인 결과를 따로 적는다."""
import json, math
import pandas as pd
import numpy as np
from scipy import stats

ROOT = "/home/junseong/work/빅데이터_경진대회/경진대회_메인"
OUT = "/tmp/claude-1004/-home-junseong-work----------/ed58cdea-7de7-4e74-93e7-87e98ffe42bd/scratchpad/verify2"
S4 = f"{ROOT}/4_머신러닝/결과_표"
nb = json.load(open(f"{ROOT}/2_EDA/02_EDA_대전_유성구_비교.ipynb", encoding="utf-8"))
def cell_out(i):
    s = []
    for o in nb["cells"][i].get("outputs", []):
        if "text" in o: s.append("".join(o["text"]))
        if "data" in o and "text/plain" in o["data"]: s.append("".join(o["data"]["text/plain"]))
    return "\n".join(s)
c6, c22, c24 = cell_out(6), cell_out(22), cell_out(24)
rows = []
def chk(n, item, doc, calc, ok=None):
    if ok is None: ok = str(doc).strip() == str(calc).strip()
    rows.append(dict(번호=n, 항목=item, 문서=doc, 재계산=calc, 일치=bool(ok)))
import re
def find_line(txt, key, nfield=None):
    for ln in txt.splitlines():
        if ln.strip().startswith(key):
            parts = re.split(r"\s{2,}", ln.strip())
            if nfield is None or len(parts) == nfield:
                return parts
    return None
l = find_line(c6, "전기적 요인")
chk("N086", "전기적 요인 비중 유성구·전국(대전 제외) [셀6]", "40.1; 29.5", f"{l[3]}; {l[1]}")
l1 = find_line(c24, "절연열화에 의한 단락"); l2 = find_line(c24, "기기(전기, 기계 등) 사용.설치부주의")
chk("N087", "절연열화 단락·기기 부주의 유성구(전국) [셀24]", "14.9 (5.5); 10.3 (5.6)", f"{l1[3]} ({l1[1]}); {l2[3]} ({l2[1]})")
a = find_line(c24, "0~5시 화재 비중(%)"); b_ = find_line(c24, "0~5시 확대율(%)"); c = find_line(c24, "0~5시 화재 수")
chk("N088", "0~5시 비중 유성구(건)·전국·대전; 유성구 확대율 [셀24]", "19.0 (46); 14.8; 17.4; 8.7", f"{a[3]} ({c[3]}); {a[1]}; {a[2]}; {b_[3]}", ok=(a[3] == "19.0" and c[3] in ("46.0", "46") and a[1] == "14.8" and a[2] == "17.4" and b_[3] == "8.7"))
u = find_line(c22, "유성구", 4); n_ = find_line(c22, "전국(대전 제외)", 4); d = find_line(c22, "대전", 4)
chk("N084", "소방서 거리 중앙값 유성구·대전·전국; 유성구 n [셀22]", "6.9; 3.5; 4.8; 190", f"{u[2]}; {d[2]}; {n_[2]}; {u[3]}", ok=(u[2] == "6.9" and d[2] == "3.5" and n_[2] == "4.8" and u[3].startswith("190")))

# ---- 새 계산
v4 = pd.read_csv(f"{S4}/V4_유성구_유형별_우선순위.csv")
t7e = pd.read_csv(f"{S4}/T07e_유성구_변수별_기대확대.csv")
n = v4["유성구 화재(2021–2024)"]; o = v4["관측 번진 화재"]; e = v4["기대 확대 건수(전국 기준)"]; sc = v4["점수표 총점"]; g = v4["점수표 등급"]
hi = sc >= 7
def pois(k):
    return stats.chi2.ppf(0.025, 2 * k) / 2, stats.chi2.ppf(0.975, 2 * (k + 1)) / 2
def wil(k, m, z=1.959963984540054):
    p = k / m; den = 1 + z * z / m; cc = (p + z * z / (2 * m)) / den; h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return cc - h, cc + h
Oh, Eh, Nh = int(o[hi].sum()), e[hi].sum(), int(n[hi].sum()); Ol, El, Nl = int(o[~hi].sum()), e[~hi].sum(), int(n[~hi].sum())
lo, up = pois(Oh); chk("N066", "높음 이상 O/E", "25; 11 / 11.2; 0.98 (0.49~1.75)", f"{Nh}; {Oh} / {Eh:.1f}; {Oh/Eh:.2f} ({lo/Eh:.2f}~{up/Eh:.2f})")
lo, up = pois(Ol); chk("N067", "낮음·보통 O/E", "217; 11 / 24.2; 0.45 (0.23~0.81)", f"{Nl}; {Ol} / {El:.1f}; {Ol/El:.2f} ({lo/El:.2f}~{up/El:.2f})")
top = v4.sort_values("기대 확대 건수(전국 기준)", ascending=False).head(2)
chk("N095", "부담 1·2위 비중·번진", "78.9 (191); 10", f"{top['유성구 화재(2021–2024)'].sum()/242*100:.1f} ({top['유성구 화재(2021–2024)'].sum()}); {top['관측 번진 화재'].sum()}")
w = wil(Oh, 22)
chk("N096", "7점 이상 화재(비중)·번진 비중 CI", "25 (10.3); 11/22 (50.0, 30.7~69.3)", f"{Nh} ({Nh/242*100:.1f}); {Oh}/22 ({Oh/22*100:.1f}, {w[0]*100:.1f}~{w[1]*100:.1f})")
w1 = wil(Oh, Nh); w2 = wil(Ol, Nl)
chk("N097", "관측 확대율 7점 이상·미만", "44.0 (26.7~62.9); 5.1 (11/217, 2.9~8.8)", f"{Oh/Nh*100:.1f} ({w1[0]*100:.1f}~{w1[1]*100:.1f}); {Ol/Nl*100:.1f} ({Ol}/{Nl}, {w2[0]*100:.1f}~{w2[1]*100:.1f})")
chk("N098", "7점 이상 E·비중", "11.2 (31.7)", f"{Eh:.1f} ({Eh/e.sum()*100:.1f})")
r1 = t7e[(t7e["변수"] == "층수3") & (t7e["범주"] == "1층")].iloc[0]
chk("N099", "1층 화재(비중)·번진", "21 (8.7); 11 (50.0)", f"{int(r1['화재'])} ({r1['화재']/242*100:.1f}); {int(r1['관측_번진'])} ({r1['관측_번진']/22*100:.1f})")
chk("N100", "연평균 번진", "5.5", f"{o.sum()/4:.1f}")
tt = t7e[t7e["변수"] == "주거유형"].set_index("범주")["화재"]
k = int(tt[["단독", "다가구·다중", "연립·다세대"]].sum())
chk("N101", "주택용소방시설 대상 유형", "135 (55.8)", f"{k} ({k/242*100:.1f})")
G = ["낮음", "보통", "높음", "매우 높음"]
f_ = "/".join(f"{n[g == x].sum()/242*100:.1f}" for x in G); o_ = "/".join(f"{o[g == x].sum()/22*100:.1f}" for x in G); e_ = "/".join(f"{e[g == x].sum()/e.sum()*100:.1f}" for x in G)
chk("N120", "그림1 구성비 화재; 번진; 기대", "44.6/45.0/8.3/2.1; 18.2/31.8/40.9/9.1; 27.8/40.5/23.5/8.2", f"{f_}; {o_}; {e_}")
oc = "·".join(str(int(o[g == x].sum())) for x in G); ec = "·".join(f"{e[g == x].sum():.1f}" for x in G)
chk("N120", "그림1 등급별 번진 건수·기대 건수", "4·7·9·2; 9.9·14.3·8.3·2.9", f"{oc}; {ec}")
# N077 은 r2에서 확인
new = pd.DataFrame(rows)
r2 = pd.read_csv(f"{OUT}/r2_checks.csv")
allc = pd.concat([r2, new], ignore_index=True)
allc.to_csv(f"{OUT}/r3_all_checks.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 300)
print(new.to_string())
src = pd.read_csv(f"{ROOT}/5_결과해석_및_정책제안/정책제안/수치_출처표.csv")
done = set(allc["번호"])
missing = [x for x in src["번호"] if x not in done]
print("\n출처표 행 수:", len(src), "| 대조한 번호:", len(done & set(src['번호'])), "| 대조 안 한 번호:", missing)
st = allc.groupby("번호")["일치"].all()
print("번호 단위 불일치:", st[~st].index.tolist())
print("세부 대조 항목 수:", len(allc), "불일치 항목:", int((~allc['일치']).sum()))
