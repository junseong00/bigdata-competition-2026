"""그림 1: 유성구 주거화재의 점수표 등급 구성 (새 계산, 4단계 V4만 읽음).

세 막대(유성구 화재 242건 / 관측 번진 화재 22건 / 기대 확대 건수 35.4건)를
점수표 등급(낮음·보통·높음·매우 높음) 구성비로 나눠 보인다.
색: 순서형 한 색상(파랑) 4단계, dataviz 검사(--ordinal, light) 통과: #86b6ef #3987e5 #1c5cab #0d366b.

실행: PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python -B 그림1_유성구_등급구성.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[2]
V4 = MAIN / "4_머신러닝" / "결과_표" / "V4_유성구_유형별_우선순위.csv"
OUT = HERE.parent / "그림" / "그림1_유성구_점수표등급_구성.png"

FONT = "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#55554f"
GRADES = ["낮음", "보통", "높음", "매우 높음"]
COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
TEXT_ON = [INK, "#ffffff", "#ffffff", "#ffffff"]


def main() -> None:
    v4 = pd.read_csv(V4, encoding="utf-8-sig")
    g = v4.groupby("점수표 등급").agg(
        화재=("유성구 화재(2021–2024)", "sum"),
        번진=("관측 번진 화재", "sum"),
        기대=("기대 확대 건수(전국 기준)", "sum"),
    ).reindex(GRADES)
    rows = [
        ("유성구 화재\n242건", g["화재"], "건", 0),
        ("유성구 기록에서\n번진 화재 22건(관측)", g["번진"], "건", 0),
        ("기대 확대 건수\n35.4건(전국 모형 계산값)", g["기대"], "건", 1),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ys = [2, 1, 0]
    for (label, ser, unit, nd), y in zip(rows, ys):
        tot = float(ser.sum())
        left = 0.0
        narrow = 0
        for k, grade in enumerate(GRADES):
            v = float(ser[grade])
            w = 100 * v / tot
            ax.barh(y, w, left=left, height=0.56, color=COLORS[k], edgecolor=SURFACE, linewidth=2)
            if w >= 9:
                txt = f"{w:.1f}%\n({v:.{nd}f}{unit})"
                ax.text(left + w / 2, y, txt, ha="center", va="center", fontsize=8.6, color=TEXT_ON[k])
            else:  # 좁은 조각: 막대 위·아래에 번갈아 비율만 적는다(m18)
                dy = 0.40 if narrow % 2 == 0 else -0.40
                ax.text(left + w / 2, y + dy, f"{w:.1f}%", ha="center", va="center", fontsize=7.6, color=INK2)
                narrow += 1
            left += w
        hi = float(ser["높음"] + ser["매우 높음"])
        ax.text(101.5, y, f"높음 이상\n{100*hi/tot:.1f}% ({hi:.{nd}f}{unit})", ha="left", va="center",
                fontsize=9, color=INK, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.2, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color=INK2)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, length=3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    labels = ["낮음(0~2점)", "보통(3~6점)", "높음(7~10점)", "매우 높음(11점 이상)"]
    ax.legend(handles, labels, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False,
              fontsize=8.8, handlelength=1.2, columnspacing=1.4, title="점수표 등급", title_fontsize=8.8,
              alignment="left")
    fig.suptitle("유성구 주거화재(2021~2024)의 점수표 등급 구성", x=0.015, ha="left", y=0.985,
                 fontsize=12, color=INK, fontweight="bold")
    fig.text(0.015, 0.015,
             "자료: 4단계 V4(유성구 17칸)를 점수표 등급으로 묶은 새 계산. 번진 화재는 유성구 기록(관측), 기대 확대 건수는 전국 M1 모형의 예측 확률 합.\n"
             "막대는 각 행 합계를 100%로 본 구성비다(관측 22건, 기대 35.4건). 관측/기대는 7점 이상 0.98, 7점 미만 0.45이며, 두 값의 차이는 통계적으로\n"
             "확인되지 않았다(O/E 비 2.15, 95% CI 0.85~5.48). 유성구는 건수가 작아 참고값이다. 분모는 화재 건수다. 결과는 '화재가 났을 때 번질 가능성'과의 연관이며 원인이 아니다.",
             fontsize=7.4, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.215, right=0.86, top=0.77, bottom=0.25)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=SURFACE)
    print(OUT)
    print(g.round(2).to_string())


if __name__ == "__main__":
    main()
