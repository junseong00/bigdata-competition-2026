import pandas as pd, numpy as np
x = pd.read_csv("r9_대조표.csv", encoding="utf-8-sig")
loc = {24: "개요 3 데이터", 31: "개요 4 접근", 38: "개요 넷째 줄", 52: "설명 1절", 80: "설명 2절(유성구)", 98: "표 2", 99: "표 2", 101: "표 2 주석",
       105: "3절", 106: "3절 대전 평가", 107: "3절", 120: "4절 도입", 135: "표 3 합계", 136: "표 3 전체", 138: "표 3 주석",
       140: "4절 글머리 1", 141: "4절 글머리 2", 142: "4절 글머리 3", 143: "4절 시제품", 155: "표 4 핵심①", 157: "표 4 지원③", 158: "표 4 지원④",
       162: "실행 단계", 163: "기대효과", 191: "한계"}
for l in range(126, 135): loc[l] = "표 3 행"
def fmt(v):
    v = float(v)
    if abs(v - round(v)) < 1e-9 and abs(v) >= 1: return f"{int(round(v)):,}"
    return f"{v:.4g}"
# 원래 항목 순서 유지: 같은 줄·같은 출처가 연속되면 한 묶음
x["grp"] = (x[["줄", "출처"]].astype(str).agg("|".join, axis=1) != x[["줄", "출처"]].astype(str).agg("|".join, axis=1).shift()).cumsum()
lines = ["| md 줄 | 위치 | 제안서 표기 | 재계산·원값 | 근거 | 판정 |", "|---|---|---|---|---|---|"]
for _, gg in x.groupby("grp", sort=False):
    l = int(gg.줄.iloc[0])
    lines.append(f"| {l} | {loc.get(l, '')} | {' · '.join(gg.제안서.astype(str))} | {' · '.join(fmt(v) for v in gg.원값)} | {gg.출처.iloc[0]} | {'일치' if (gg.일치 == '일치').all() else '불일치'} ({len(gg)}개) |")
open("r9_대조표_묶음.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(len(lines) - 2, "묶음,", len(x), "수치")
