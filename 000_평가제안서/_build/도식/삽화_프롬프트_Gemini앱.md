# 그림 7 삽화: Gemini 앱(gemini.google.com)용 프롬프트

API 키가 무료 등급이라 이미지 모델 할당량이 0이어서(2026-11-04 15시대 확인), 앱에서 직접 만든다.

## 하는 법
1. gemini.google.com에서 새 채팅을 열고, 도구에서 이미지 만들기(Nano Banana)를 고른다.
2. 아래 프롬프트를 s1부터 차례로 하나씩 붙여 넣는다. 같은 채팅에서 이어 만들면 그림체가 맞는다. 두 번째부터는 앞에 `Same style as the previous image.`를 붙여도 된다.
3. 글자·숫자·간판 글씨가 들어간 이미지는 다시 만든다(그림 안 글자는 한글이 깨지기 쉽다).
4. 내려받은 파일을 아래 이름으로 서버에 올린다(PNG가 아니어도 된다. 확장자만 맞으면 변환한다).
   - 위치: `/home/junseong/work/빅데이터_경진대회/경진대회_메인/000_평가제안서/_build/도식/삽화/`
   - 이름: `s1.png` ~ `s5.png` (jpg면 `s1.jpg` 등)
5. 올린 뒤 알려 주면 글자가 없는지 확인하고, 시나리오 그림과 제안서를 다시 만든다.

삽화 칸은 가로:세로 약 1.44:1이라 3:2 가로 그림의 양옆이 조금 잘린다. 주인공을 가운데 두는 프롬프트로 썼다.

## s1 — 1. 시범 전: 유성구 담당자가 대상 유형을 고르고 목록을 만든다

```
A Korean district office official sitting at a desk, looking at a laptop that shows simple bar charts and an abstract map of small low-rise houses, with a stack of plain building registry folders beside the laptop. Flat vector illustration in a clean, modern public-service infographic style. Soft muted palette: navy (#1F3864), sky blue (#2E75B6), warm orange accent (#D9622B), light gray. Plain white background, simple shapes, friendly but professional. Absolutely no text, no letters, no numbers, no writing on any sign, paper, screen or uniform, no logos, no watermarks. Wide 3:2 composition, subject centered with generous margin.
```

## s2 — 2. 시범 1년 안: 관할 소방서가 고위험 유형을 방문 점검한다

```
A Korean fire-safety inspector in a navy uniform visiting a small single-story brick house, standing at the open door with an elderly resident and pointing up at a white smoke alarm on the ceiling; a small red fire extinguisher stands by the door. Flat vector illustration in a clean, modern public-service infographic style. Soft muted palette: navy (#1F3864), sky blue (#2E75B6), warm orange accent (#D9622B), light gray. Plain white background, simple shapes, friendly but professional. Absolutely no text, no letters, no numbers, no writing on any sign, paper, screen or uniform, no logos, no watermarks. Wide 3:2 composition, subject centered with generous margin.
```

## s3 — 3. 겨울·봄: 다가구·아파트에 공통 안내를 보낸다

```
A four-story reinforced-concrete multi-family house next to a tall apartment block; a building manager placing plain blank safety leaflets into a row of mailboxes; small simple icons of an electric plug and a folded blanket float nearby. Flat vector illustration in a clean, modern public-service infographic style. Soft muted palette: navy (#1F3864), sky blue (#2E75B6), warm orange accent (#D9622B), light gray. Plain white background, simple shapes, friendly but professional. Absolutely no text, no letters, no numbers, no writing on any sign, paper, screen or uniform, no logos, no watermarks. Wide 3:2 composition, subject centered with generous margin.
```

## s4 — 4. 화재가 나면: 조사관이 설비와 대응을 나눠 기록한다

```
A fire investigator holding a clipboard with a checklist of empty boxes and blank lines, standing in front of a small house with light smoke stains around one window; calm and non-graphic, no flames, no injured people. Flat vector illustration in a clean, modern public-service infographic style. Soft muted palette: navy (#1F3864), sky blue (#2E75B6), warm orange accent (#D9622B), light gray. Plain white background, simple shapes, friendly but professional. Absolutely no text, no letters, no numbers, no writing on any sign, paper, screen or uniform, no logos, no watermarks. Wide 3:2 composition, subject centered with generous margin.
```

## s5 — 5. 시범 뒤·해마다: 새 자료로 갱신하고 대전으로 넓힌다

```
A small team of district officials and firefighters around a table reviewing simple line and bar charts on a large screen, with a circular arrow symbol suggesting a yearly update cycle and an abstract map shape with five softly colored regions in the background. Flat vector illustration in a clean, modern public-service infographic style. Soft muted palette: navy (#1F3864), sky blue (#2E75B6), warm orange accent (#D9622B), light gray. Plain white background, simple shapes, friendly but professional. Absolutely no text, no letters, no numbers, no writing on any sign, paper, screen or uniform, no logos, no watermarks. Wide 3:2 composition, subject centered with generous margin.
```
