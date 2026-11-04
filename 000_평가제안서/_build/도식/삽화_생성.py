# -*- coding: utf-8 -*-
"""사용자 시나리오 그림의 삽화 5장을 Gemini 이미지 모델(Nano Banana)로 만든다. 글자 없는 삽화만 만든다.

- 키: 권한 600 파일에서만 읽는다(기본 ~/.config/gemini/api_key, 없으면 ~/.config/gemini/key; 바꾸려면 환경 변수 GEMINI_API_KEY_FILE).
- 2026-11-04: 이 키는 무료 등급이라 이미지 모델 할당량이 0(429)이었다. 그래서 삽화는 Gemini 앱에서 만든다(삽화_프롬프트_Gemini앱.md).
  키 값은 출력하거나 다른 파일에 쓰지 않는다. 권한이 600이 아니면 멈춘다.
- 실행(이미지 전용 가상환경):
    /home/junseong/work/빅데이터_경진대회/.venv_img/bin/python -B 삽화_생성.py --list          # 쓸 수 있는 이미지 모델 보기
    /home/junseong/work/빅데이터_경진대회/.venv_img/bin/python -B 삽화_생성.py --model <이름> [s1 s3 ...]
- 출력: 삽화/s1.png ~ s5.png, 삽화/생성기록.json(모델·프롬프트·시각; AI 생성 이미지라는 내부 기록)
"""
import argparse
import json
import os
import stat
import sys
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "삽화"
_KEY_DIR = Path.home() / ".config" / "gemini"
_KEY_DEFAULT = next((f for f in (_KEY_DIR / "api_key", _KEY_DIR / "key") if f.exists()), _KEY_DIR / "api_key")
KEY_FILE = Path(os.environ.get("GEMINI_API_KEY_FILE", str(_KEY_DEFAULT)))

STYLE = ("Flat vector illustration in a clean, modern public-service infographic style. Soft muted palette: navy "
         "(#1F3864), sky blue (#2E75B6), warm orange accent (#D9622B), light gray. Plain white background, simple shapes, "
         "friendly but professional. Absolutely no text, no letters, no numbers, no writing on any sign, paper, screen "
         "or uniform, no logos, no watermarks. Wide 3:2 composition, subject centered with generous margin.")
PROMPTS = {
    "s1": "A Korean district office official sitting at a desk, looking at a laptop that shows simple bar charts and an "
          "abstract map of small low-rise houses, with a stack of plain building registry folders beside the laptop.",
    "s2": "A Korean fire-safety inspector in a navy uniform visiting a small single-story brick house, standing at the open "
          "door with an elderly resident and pointing up at a white smoke alarm on the ceiling; a small red fire "
          "extinguisher stands by the door.",
    "s3": "A four-story reinforced-concrete multi-family house next to a tall apartment block; a building manager placing "
          "plain blank safety leaflets into a row of mailboxes; small simple icons of an electric plug and a folded "
          "blanket float nearby.",
    "s4": "A fire investigator holding a clipboard with a checklist of empty boxes and blank lines, standing in front of a "
          "small house with light smoke stains around one window; calm and non-graphic, no flames, no injured people.",
    "s5": "A small team of district officials and firefighters around a table reviewing simple line and bar charts on a "
          "large screen, with a circular arrow symbol suggesting a yearly update cycle and an abstract map shape with "
          "five softly colored regions in the background.",
}


def read_key() -> str:
    if not KEY_FILE.exists():
        sys.exit(f"키 파일이 없다: {KEY_FILE}")
    mode = stat.S_IMODE(KEY_FILE.stat().st_mode)
    if mode != 0o600:
        sys.exit(f"키 파일 권한이 600이 아니다({oct(mode)}). chmod 600 {KEY_FILE} 뒤 다시 실행한다.")
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        sys.exit("키 파일이 비어 있다.")
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("ids", nargs="*")
    args = ap.parse_args()

    from google import genai
    from google.genai import types
    client = genai.Client(api_key=read_key())

    if args.list:
        for m in client.models.list():
            name = getattr(m, "name", "")
            if "image" in name.lower():
                print(name)
        return
    if not args.model:
        sys.exit("--model 로 이미지 모델 이름을 준다(--list 로 확인).")

    OUT.mkdir(exist_ok=True)
    log_path = OUT / "생성기록.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    for sid in (args.ids or list(PROMPTS)):
        prompt = f"{PROMPTS[sid]} {STYLE}"
        try:
            cfg = types.GenerateContentConfig(response_modalities=["IMAGE"],
                                              image_config=types.ImageConfig(aspect_ratio="3:2"))
        except Exception:
            cfg = types.GenerateContentConfig(response_modalities=["IMAGE"])
        saved = False
        try:
            resp = client.models.generate_content(model=args.model, contents=[prompt], config=cfg)
            parts = resp.candidates[0].content.parts
        except Exception as e:   # 할당량(429) 등: 오류 종류만 남기고 다음 장면으로
            print(f"{sid}: 실패 {type(e).__name__} {str(e)[:120]}")
            parts = []
        for part in parts:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                im = Image.open(BytesIO(part.inline_data.data)).convert("RGB")
                im.save(OUT / f"{sid}.png")
                saved = True
                print(f"{sid}: 저장 {im.size}")
                break
        if not saved:
            print(f"{sid}: 이미지 없음(응답에 이미지 부분이 없음)")
        log.append({"id": sid, "model": args.model, "prompt": prompt, "saved": saved,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
