# 분석 환경 기록

- 기록일: 2026-11-03
- 서버: .33 (CPU 64코어)
- 가상환경: `/home/junseong/work/빅데이터_경진대회/.venv` (약 1.9 GB), Python 3.12.3
- 설치 시각: 2026-11-03 10:40~10:42. 로그는 `install_log.txt`에 있다.
- 전체 패키지 버전: `requirements_lock.txt`

## 주요 패키지

| 용도 | 패키지 (버전) |
|---|---|
| 데이터 처리 | pandas 3.1.0, numpy 2.5.4, pyarrow 26.0.0, openpyxl 3.1.5 |
| 통계 | scipy 1.18.1, statsmodels 0.15.0 |
| 머신러닝 | scikit-learn 1.9.1, xgboost 3.4.1 (CUDA 13.3 빌드), catboost 1.2.10, lightgbm 4.7.0, interpret 0.7.8 (EBM), optuna 5.0.0, shap 0.54.1 |
| 시각화 | matplotlib 3.11.2, seaborn 0.13.2, plotly 7.1.0 |
| 노트북·문서 | ipykernel 7.4.0, nbclient 0.11.0, nbformat 5.11.1, nbconvert 7.17.2, python-docx 1.2.0 |

## 사용법

```bash
# 터미널에서
source /home/junseong/work/빅데이터_경진대회/.venv/bin/activate

# 노트북에서는 커널 "Python (fire-eda)"를 선택한다.
# 커널 위치: ~/.local/share/jupyter/kernels/fire-eda
```

## 점검 결과 (2026-11-03 10:44)

| 항목 | 결과 |
|---|---|
| 패키지 불러오기 | 위 18개 모두 성공 |
| Jupyter 커널 | fire-eda 커널이 `.venv`의 python으로 실행됨 (nbclient로 실행 확인) |
| 한글 그림 | NanumBarunGothic으로 한글이 정상 표시됨. 유니코드 빼기 기호(−, U+2212)는 이 글꼴에 없어 네모로 나온다. 그림 글자에는 '-'를 쓰고 `axes.unicode_minus=False`로 둔다 |
| GPU | xgboost는 CUDA 13.3 빌드, 드라이버 590.48.01. 확인 시점에 RTX 5090은 다른 사용자 작업이 사용 중(메모리 9,520 MiB, 사용률 98%)이라 GPU 실행 시험은 하지 않았다 |

## 아직 설치하지 않은 것

- JAX·NumPyro(위계 베이지안, GPU): 모델링 단계에서 RTX 5090을 쓸 수 있는지 확인한 뒤 설치한다.
- 젯슨 토르(aarch64) 환경: .33의 가상환경을 옮기지 않고 토르 안에서 따로 구성한다. 디스크 여유가 26 GiB라 설치 전에 용량을 확인한다.

## 원칙

- 원자료(`data/raw/`)는 읽기만 한다.
- 패키지를 추가하면 `requirements_lock.txt`를 다시 만들고 이 문서에 기록한다.
