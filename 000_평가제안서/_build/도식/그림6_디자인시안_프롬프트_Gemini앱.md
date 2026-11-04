# 그림 6(시제품 건물 유형 조회 화면) 디자인 시안: Gemini 앱 프롬프트

- 작성: 2026-11-04, 시각화 세션
- 그림 6은 시제품 HTML(`5_결과해석_및_정책제안/분석시스템_시제품/화재확대위험_조회_시제품.html`)을 그림 모드(`#lookup=3,0,1,2&fig`, CSS 폭 860px, 배율 2)로 캡처한 실제 화면이다. 따라서 이 프롬프트로 만든 이미지는 **디자인 참고용 시안**으로만 쓰고 제안서에 넣지 않는다.
  - 화면의 숫자는 페이지가 모형 계수로 계산한 값이다.
  - 이미지 생성 모델은 한글과 숫자를 틀리게 그리기 쉽다.
- 시안을 고르면 시제품 HTML의 CSS와 배치에 옮기고 다시 캡처한다. 그래야 그림이 실제 시스템 화면과 같게 유지된다.
- 한글이 깨져도 괜찮다. 배치, 강조 순서, 색만 본다.

## 프롬프트(그대로 복사)

```
Design a clean, modern web dashboard screen mockup for a Korean public-sector fire-risk lookup tool. It will be printed in an A4 report, so use a 6:5 aspect ratio and a white background. Palette: navy #1F3864, sky blue #2E75B6, warm orange accent #D9622B, light gray cards. Risk bands use pale blue, pale yellow, orange and red-orange. Use a card layout with generous spacing, large numbers and very little small text. Flat design, no photos, no logos, no watermark.

Layout, top to bottom:
1. Header bar: title "화재 확대 위험 조회", a small badge "시제품", and the tab name "① 건물 유형 조회".
2. One line showing the selected building type: "단독 · 1층 · 조적계 · 지하층 모름".
3. Two big-number cards side by side. Left: label "화재가 났을 때 번질 확률" with a huge "46.1%". Right: label "기준선 대비" with a huge "1.86배" and a small note "전국 평균 예측 24.8%".
4. A horizontal risk gauge with four colored bands labeled "낮음", "보통", "높음", "매우 높음" (boundaries at 10%, 25% and 50%). Add a downward marker "모형 46.1%" and an upward marker "점수표 43.6%".
5. Two cards side by side. Left: a small score table (구조 조적계 2점, 층수 1층 6점, 주거유형 단독 2점) ending with "총점 10점 → 높음". Right: an evidence table with the columns 화재, 번진 and 관측 확대율, and four rows: 학습 2021–22, 전국, 대전, 유성구.
6. A dark navy footer strip with two short caution notes.

Korean text may be imperfect. Focus on layout, visual hierarchy and color.
```

## 변형(원하면 끝에 한 줄 덧붙인다)

- 더 간결하게: `Make it more minimal: emphasize only the two big numbers and the gauge; make the tables compact.`
- 세로 배치: `Use a single-column vertical layout instead of side-by-side cards.`
- 발표용: `Use a 16:9 aspect ratio for a presentation slide.`
