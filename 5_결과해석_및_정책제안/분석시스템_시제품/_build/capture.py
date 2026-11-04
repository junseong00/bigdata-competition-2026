#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""주요 화면을 headless Chrome으로 캡처해 화면_캡처/에 PNG로 저장한다.

- 화면 캡처: 뷰포트 크기 그대로(발표 화면과 같은 배치).
- 제안서 그림(검증 ① 지적 13, 메인 지시 6): 주소 끝 '&fig'(그림 모드: 글자 크기 고정, 결과 영역만)로 열고
  deviceScaleFactor 2로 찍는다. 먼저 페이지가 잰 내용 높이·글자 크기·넘침을 읽고, A4 본문 폭 16.5 cm에 넣었을 때의
  글자 크기(pt)를 추정해 캡처_목록.json에 적는다. 넘침이 있거나 핵심 글자가 6 pt 미만이면 멈춘다.

실행: STAGE5_TMP=<임시 폴더> PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python _build/capture.py
이 서버에는 맑은 고딕이 없어 캡처는 Noto Sans CJK KR로 그려진다(Windows 발표 노트북에서는 맑은 고딕으로 보인다).
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chrome_util as cu  # noqa: E402

OUT_DIR = HERE.parent
HTML_PATH = OUT_DIR / "화재확대위험_조회_시제품.html"
CAP = OUT_DIR / "화면_캡처"
A4_BODY_PT = 16.5 / 2.54 * 72          # A4 본문 폭 16.5 cm = 467.7 pt

# (파일 이름, 주소 조각, 너비, 높이, 설명). 조각의 숫자는 범주 순서 번호(화면 버튼 순서와 같음).
SHOTS = [
    ("01_건물유형조회_단독1층조적계_1600x1000.png", "#lookup=3,0,1,2", 1600, 1000,
     "단독 · 1층 · 조적계 · 지하층 모름 조회 결과(확률·기준선 대비·게이지·점수표·근거 건수)"),
    ("02_건물유형조회_외삽경고_1600x1000.png", "#lookup=0,1,3,2", 1600, 1000,
     "외삽 경고 예시: 아파트 · 2~5층 · 목조계 · 지하층 모름(학습 0건·전국 0건, 헤드라인 흐림, M1과 점수표 등급이 같은 조합)"),
    ("03_유성구_건당위험순위정렬_1600x1000.png", "#yuseong=risk", 1600, 1000, "유성구 17칸, 건당 위험 순위로 정렬"),
    ("04_유성구_부담순위정렬_1600x1000.png", "#yuseong=burden", 1600, 1000, "유성구 17칸, 부담 순위로 정렬"),
    ("05_화재상황보기_1600x1000.png", "#scenario=1,4,1,3", 1600, 1000,
     "M2 상황 예시: 전기적 요인 · 침구,직물류 · 0~5시 · 겨울(기준 상황 대비 오즈 배수, 확률 환산 예)"),
    ("06_근거와주의_1600x1000.png", "#evidence", 1600, 1000, "T33 판정 행렬, 성능 문구, 기준선·SHA, 한계"),
    ("07_건물유형조회_모형관측차이_1600x1000.png", "#lookup=0,0,0,2", 1600, 1000,
     "모형–관측 차이 표시 예시: 아파트 · 1층 · 철근콘크리트계 · 지하층 모름(모형 28.2%, 관측 10/87건, 오즈비 0.33, 차이 −16.7%p)"),
    ("11_건물유형조회_1920x1080.png", "#lookup=3,0,1,2", 1920, 1080, "발표자료(16:9)용"),
    ("12_유성구_건당위험순위정렬_1920x1080.png", "#yuseong=risk", 1920, 1080, "발표자료(16:9)용"),
    ("13_유성구_부담순위정렬_1920x1080.png", "#yuseong=burden", 1920, 1080, "발표자료(16:9)용"),
    ("14_화재상황보기_1920x1080.png", "#scenario=1,4,1,3", 1920, 1080, "발표자료(16:9)용"),
    ("15_근거와주의_1920x1080.png", "#evidence", 1920, 1080, "발표자료(16:9)용"),
    ("21_건물유형조회_1366x768.png", "#lookup=3,0,1,2", 1366, 768, "1366×768 노트북 전체 화면 확인용"),
]
# 제안서 그림: (파일 이름, 주소 조각, CSS 폭, 설명, 6 pt 이상이어야 하는 글자)
FIGS = [
    ("제안서_그림6_건물유형조회.png", "#lookup=3,0,1,2&fig", 800,   # v2.1: 860→800(인쇄 글자 키움)
     "제안서 그림 6: 단독 · 1층 · 조적계 · 지하층 모름 조회 결과(결과 영역, 고정 문구 포함)",
     ["헤드라인 확률", "헤드라인 배수", "표 글자(점수표·근거 건수)", "측정값·모형 계산값 꼬리표", "외삽·차이 꼬리표", "바닥 고정 문구"]),
    ("제안서_그림7_유성구우선순위.png", "#yuseong=cell&fig", 1040,
     "제안서 그림 7: 유성구 17칸, 처음 상태인 '칸 순서' 정렬(어느 순위도 기본이 아님)",
     ["표 글자", "표 머리글", "측정값·모형 계산값 꼬리표", "요약 줄", "쓰임 상자", "비고(5건 미만)", "바닥 고정 문구"]),
]


def main():
    CAP.mkdir(exist_ok=True)
    base = HTML_PATH.as_uri()
    listing = []
    for name, frag, w, h, desc in SHOTS:
        p = cu.screenshot(base + frag, w, h, CAP / name, url_base=base)
        listing.append({"파일": name, "주소 조각": frag, "뷰포트(CSS px)": f"{w}×{h}", "픽셀": f"{w}×{h}", "설명": desc,
                        "바이트": p.stat().st_size})
        print(f"  {name}  {w}×{h}  {p.stat().st_size:,} B")
    for name, frag, w, desc, key_fonts in FIGS:
        m = cu.page_json(base + frag, w, 3000, url_base=base)
        if not m.get("fig") or m["overflow"] or m["docScrollW"] > m["innerW"]:
            sys.exit(f"[멈춤] 그림 모드 넘침: {name} {m.get('overflow')} 폭 {m.get('docScrollW')}/{m.get('innerW')}")
        h = int(m["h"])
        p = cu.screenshot(base + frag, w, h, CAP / name, url_base=base, dsf=2)
        pt = {k: (None if v is None else round(v * A4_BODY_PT / w, 1)) for k, v in m["fonts"].items()}
        absent = [k for k in key_fonts if pt.get(k) is None]          # 이 그림에 없는 요소(예: 꼬리표가 붙지 않는 조합)
        low = [k for k in key_fonts if pt.get(k) is not None and pt[k] < 6.0]
        if low:
            sys.exit(f"[멈춤] {name}: 16.5 cm 폭에서 6 pt 미만인 핵심 글자 {low}")
        if len(absent) == len(key_fonts):
            sys.exit(f"[멈춤] {name}: 핵심 글자를 하나도 재지 못했다")
        pt = {k: ("이 그림에 없음" if v is None else v) for k, v in pt.items()}
        listing.append({"파일": name, "주소 조각": frag, "뷰포트(CSS px)": f"{w}×{h}", "픽셀": f"{2 * w}×{2 * h}(deviceScaleFactor 2)",
                        "설명": desc, "바이트": p.stat().st_size,
                        "A4 본문 폭 16.5 cm에 넣을 때": {"1 CSS px": f"{A4_BODY_PT / w:.3f} pt", "글자 크기(CSS px)": m["fonts"],
                                                       "글자 크기 추정(pt)": pt, "6 pt 이상이어야 하는 글자": key_fonts}})
        print(f"  {name}  CSS {w}×{h} → {2 * w}×{2 * h} px  {p.stat().st_size:,} B  | " +
              ", ".join(f"{k} {v}" + ("pt" if isinstance(v, float) else "") for k, v in pt.items()))
    (CAP / "캡처_목록.json").write_text(json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8")
    left = cu.leftover_chrome()
    print("남은 Chrome 프로세스:", len(left))
    if left:
        sys.exit(1)


if __name__ == "__main__":
    main()
