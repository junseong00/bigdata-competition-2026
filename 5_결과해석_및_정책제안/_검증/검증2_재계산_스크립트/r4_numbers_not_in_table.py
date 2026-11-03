# -*- coding: utf-8 -*-
"""본문·핵심 문장의 숫자 가운데 수치_출처표(값·정의·조건 열)에 없는 것을 줄 번호와 함께 뽑는다.
문서 작성 에이전트의 점검(숫자가 출처표 어딘가에 있는지)과 달리, 각 숫자를 '값' 열과 '정의·조건' 열에서 따로 찾고,
연도·절 번호·표 번호·단계 번호 같은 비수치 숫자는 문맥 규칙으로 걸러 낸 뒤 사람이 볼 목록을 만든다."""
import re
import pandas as pd

ROOT = "/home/junseong/work/빅데이터_경진대회/경진대회_메인/5_결과해석_및_정책제안/정책제안"
src = pd.read_csv(f"{ROOT}/수치_출처표.csv")
val_text = " ".join(src["값"].astype(str))
def_text = " ".join(src["정의·조건"].astype(str))
def norm(s):
    return s.replace(",", "").replace("−", "-").replace("–", "-")
VAL = norm(val_text); DEF = norm(def_text)
num_re = re.compile(r"(?<![\w.])[-−+]?\d[\d,]*(?:\.\d+)?")
skip_ctx = re.compile(r"(표 ?\d+|그림 ?\d+|\d+절|\d+단계|부록|K\d\d|N\d{3}|제\d+조|제\d+호|①|②|③|④|20\d\d|\d+월|\d+일|cell|셀 ?\d+|\d+\.\d+절|분할|M[0-3]|[A-C]\d|11/\d+|11·\d+)")
rows = []
for fname in ["결과해석_정책제안_20261104.md", "핵심문장_제안서_발표용.md"]:
    for ln, line in enumerate(open(f"{ROOT}/{fname}", encoding="utf-8"), 1):
        if line.startswith("|---"):
            continue
        for m in num_re.finditer(line):
            tok = m.group(0)
            t = norm(tok).lstrip("+")
            if re.fullmatch(r"-?\d", t):  # 한 자리 정수(순위·개수 등)는 건너뜀
                continue
            if re.fullmatch(r"20\d\d", t.lstrip("-")):
                continue
            # 주변 문맥
            a, b = max(0, m.start() - 12), min(len(line), m.end() + 12)
            ctx = line[a:b].replace("\n", " ")
            if re.search(r"(\d+)\.(\d+)절|\d+\.\d+ ?절|^#+ ", line[max(0, m.start()-1):m.end()+2]):
                continue
            core = t.lstrip("-")
            inval = core in VAL
            indef = core in DEF
            if not inval and not indef:
                rows.append(dict(파일=fname, 줄=ln, 숫자=tok, 문맥=ctx))
df = pd.DataFrame(rows).drop_duplicates(subset=["파일", "줄", "숫자"])
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 60)
print(df.to_string())
df.to_csv("/tmp/claude-1004/-home-junseong-work----------/ed58cdea-7de7-4e74-93e7-87e98ffe42bd/scratchpad/verify2/r4_not_in_table.csv", index=False, encoding="utf-8-sig")
