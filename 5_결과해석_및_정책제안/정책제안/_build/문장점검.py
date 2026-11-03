"""5단계 정책 제안 문서 자체 점검 (AI 에이전트 작성, 독립 검증 아님).

1) 금지 문장·주의 표현 검색: 3단계 보고서 10절, 4단계 README 정직성 메모, 5단계 지시의 '쓰지 않는 문장'.
   부정문·주의 문구 안에서 나온 경우도 모두 출력하고, 사람이(또는 작성 에이전트가) 문맥을 확인한다.
2) 수치 대조: 본문과 핵심 문장의 숫자가 수치_출처표.csv(값·정의·조건 열)에 있는지 확인한다.
   연도·절 번호·표 번호 같은 숫자는 걸러 내고, 출처표에 없는 숫자만 출력한다.

실행: PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python -B 문장점검.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = [HERE.parent / "결과해석_정책제안_20261104.md", HERE.parent / "핵심문장_제안서_발표용.md"]
TABLE = HERE.parent / "수치_출처표.csv"

FORBIDDEN = [
    r"번째로\s*안전",
    r"단독주택\s*거주자가\s*가장\s*위험",
    r"설비가\s*있는\s*건물은\s*번지지\s*않",
    r"설비\s*기록이\s*있으면\s*더\s*번",
    r"야간\s*발견\s*지연이\s*확대의\s*원인",
    r"확대를\s*막으면\s*사망",
    r"상위\s*20%를\s*점검하면",
    r"개별\s*건물\s*위험\s*예측",
    r"아파트가\s*다가구보다\s*위험",
    r"15층이\s*8층보다\s*위험",
]
CAUTION = [
    r"덜\s*번진다", r"덜\s*번진", r"막는다", r"막을", r"줄어든다", r"감소", r"원인이다", r"달성", r"입증", r"최초", r"유일",
    r"안전하다", r"가장\s*위험",
    # 검증 ② 지적 표현(2026-11-04 추가)
    r"덜\s*번졌", r"더\s*번졌", r"(?<!단독경보형)감지기", r"포착", r"건물\s*위험\s*조회", r"기온이\s*낮고", r"건조한\s*(시기|조건|때)",
    r"가장\s*크게", r"갈랐", r"가른",
]


def scan_phrases() -> None:
    print("=" * 70)
    print("1) 금지 문장 검색")
    for doc in DOCS:
        lines = doc.read_text(encoding="utf-8").splitlines()
        for pat in FORBIDDEN:
            for i, line in enumerate(lines, 1):
                if re.search(pat, line):
                    print(f"  [금지] {doc.name}:{i}: {pat} :: {line.strip()[:120]}")
    print("   (출력이 없으면 금지 문장 없음)")
    print("-" * 70)
    print("   주의 표현(문맥 확인용)")
    for doc in DOCS:
        lines = doc.read_text(encoding="utf-8").splitlines()
        for pat in CAUTION:
            for i, line in enumerate(lines, 1):
                for m in re.finditer(pat, line):
                    a, b = max(0, m.start() - 45), min(len(line), m.end() + 35)
                    print(f"  [주의] {doc.name}:{i}: '{m.group(0)}' … {line[a:b].strip()}")


NUM = re.compile(r"(?<![\w.])[−+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[−+-]?\d+(?:\.\d+)?")


def norm(x: str) -> str:
    return x.replace(",", "").replace("−", "-").lstrip("+-")


def scan_numbers() -> None:
    print("=" * 70)
    print("2) 수치 대조: 출처표(값·정의·조건)에 없는 숫자")
    with TABLE.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    pool = " ".join(r["값"] + " " + r["정의·조건"] + " " + r["출처(파일·표/절)"] for r in rows)
    have = {norm(m.group(0)) for m in NUM.finditer(pool)}
    skip_int = {str(i) for i in range(0, 21)}  # 절·표·순번·칸 번호 등 작은 정수는 따로 본다
    years = {str(y) for y in range(2017, 2027)}
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        missing: dict[str, list[int]] = {}
        for i, line in enumerate(text.splitlines(), 1):
            # 파일 이름·경로·출처 번호는 건너뜀
            line2 = re.sub(r"`[^`]*`", " ", line)
            line2 = re.sub(r"\bN\d{3}\b|\bK\d{2}\b|\bT\d{2}[a-z]?\b|\bV\d[a-z]?\b|\bM\d\b|\bD1\b|\bF\d{2}[a-z]?\b|\bS\d{1,2}\b", " ", line2)
            line2 = re.sub(r"https?://\S+", " ", line2)
            for m in NUM.finditer(line2):
                v = norm(m.group(0))
                if v in years or v in skip_int or v in have:
                    continue
                missing.setdefault(v, []).append(i)
        print(f"  {doc.name}: 출처표에 없는 숫자 {len(missing)}개")
        for v, ls in sorted(missing.items(), key=lambda kv: kv[1][0]):
            print(f"    {v}  (줄 {', '.join(map(str, ls[:6]))}{' …' if len(ls) > 6 else ''})")


def scan_first_floor() -> None:
    """절마다 '1층'이 처음 나오는 줄을 보여 준다('지상 1층(단층)'으로 밝혔는지 사람이 확인)."""
    print("=" * 70)
    print("3) 절별 '1층' 첫 등장(지상 1층(단층) 표기 확인용)")
    for doc in DOCS:
        sec, seen = "(머리말)", set()
        for i, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("#"):
                sec = line.strip("# ").strip()
                continue
            if "|" in line and line.lstrip().startswith("| K"):
                sec = line.split("|")[1].strip()  # 핵심 문장은 문장 번호마다 따로 본다
            if sec in seen:
                continue
            m = re.search(r"1층|단층", line)
            if m:
                seen.add(sec)
                ok = "지상 1층(단층)" in line[: m.end() + 8] or line[max(0, m.start() - 8): m.start()].endswith("지상 ")
                flag = "OK " if ok or m.group(0) == "단층" and "지상 1층(단층)" in line else "확인"
                a_, b_ = max(0, m.start() - 30), min(len(line), m.end() + 20)
                print(f"  [{flag}] {doc.name}:{i} [{sec[:28]}] … {line[a_:b_].strip()}")


if __name__ == "__main__":
    scan_phrases()
    scan_numbers()
    scan_first_floor()
