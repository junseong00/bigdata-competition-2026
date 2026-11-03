"""4단계(머신러닝) 노트북이 함께 쓰는 함수.

- 표본·범주 정의(TYPE_MAP, ORDER, REF, load의 앞부분, D·D1·D_main)는 3단계 설정 코드
  (`.build_stage3/common3.py`의 SETUP 문자열)에서 복사했다. 다른 단계 폴더의 모듈은 import하지 않는다.
- CPU만 쓰고, 모든 라이브러리의 스레드 수는 N_THREADS(8)개 이하로 묶는다.
- 결과는 '화재가 났을 때 발화지점 밖으로 번질 확률'의 예측이며, 원인 효과가 아니다.
"""
import hashlib
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_THREADS = 8
SEED = 20261104

# ---------------------------------------------------------------------------
# 1. 범주 정의 (3단계 common3.py에서 복사 + 4단계 추가 범주)
# ---------------------------------------------------------------------------
TYPE_MAP = {
    "아파트": "아파트", "주상복합아파트": "아파트",
    "연립주택": "연립·다세대", "다세대주택": "연립·다세대", "기타 공동주택": "연립·다세대",
    "다가구주택": "다가구·다중", "다중주택": "다가구·다중",
    "단독주택": "단독", "기타 단독주택": "단독",
    "상가주택(주택부분에서 화재가 발생한 경우에만 해당)": "상가주택",
    "기타 주택": "기타", "비닐하우스": "기타", "컨테이너(주거용)": "기타", "기숙사": "기타",
}
ORDER = {
    "주거유형": ["아파트", "연립·다세대", "다가구·다중", "단독", "상가주택", "기타"],
    "층수군": ["1층", "2층", "3~5층", "6~10층", "11층 이상", "0층·미상"],
    "구조군": ["철근콘크리트계", "조적계", "철골계", "목조계", "샌드위치패널", "가설·경량", "기타·혼합"],
    "지하층": ["없음", "있음", "미상"],
    "발화요인": ["부주의", "전기적 요인", "기계적 요인", "화학적 요인", "가스누출(폭발)", "제품결함",
              "자연적인 요인", "방화", "방화의심", "기타", "미상"],
    "착화물": ["전기,전자", "식품", "종이,목재,건초등", "합성수지", "침구,직물류", "가구", "쓰레기류",
             "가연성가스", "위험물등", "기타", "미상"],
    "시간대": ["12~17시", "0~5시", "6~11시", "18~23시"],
    "계절": ["여름", "봄", "가을", "겨울"],
    "연도": ["2021", "2022", "2023", "2024", "2025"],
    "지역3": ["그 외 전국", "대전(유성구 외)", "유성구"],
    "층수세부": [f"{i}층" for i in range(1, 21)] + ["21층 이상"],
    "층수9": ["1층", "2층", "3층", "4층", "5층", "6~10층", "11~15층", "16~20층", "21층 이상"],
    "층수구간": ["1~2층", "3~5층", "6층 이상"],
    # ---- 4단계 추가 ----
    "층수3": ["1층", "2~5층", "6층 이상"],                       # 점수표용(3단계: 1층 / 2~5층 / 6층 이상의 세 계단)
    "구조4": ["철근콘크리트계", "조적계", "철골·샌드위치·가설·기타", "목조계"],   # 유성구 우선순위표용 묶음
    "자탐": ["기록없음", "거주자 대응", "소규모화재로 미작동", "거주자없음", "거주자 대응 실패", "미작동·불량(기타)", "미상"],
    "초기소화": ["기록없음", "소화기사용", "양동이, 모래사용", "옥내,옥외소화전사용", "피난방송 및 대피유도",
              "기타(초기소화활동)", "미상"],
    "자동소화": ["기록없음", "스프링클러설비", "간이스프링클러설비", "기타"],
    "건물상태3": ["사용중", "공가", "공사·철거 중"],
    "방화관리": ["N", "Y"],
    "보험의무": ["N", "Y"],
    "구조식": ["양식(옥)", "한식(옥)", "조립식", "기타"],
    "구조즙": ["슬라브가", "스레트가", "샌드위치패널", "칼라피복철판", "기와", "비닐하우스·컨테이너", "기타"],
    "연면적구간": ["60㎡ 미만", "60~100㎡", "100~200㎡", "200~500㎡", "500~1,500㎡", "1,500~10,000㎡", "10,000㎡ 이상", "미상"],
    "소방서거리구간": ["2km 이하", "2~5km", "5~10km", "10km 초과", "미상"],
    "기온구간": ["0℃ 미만", "0~10℃", "10~20℃", "20~30℃", "30℃ 초과", "미상"],
    "습도구간": ["40% 미만", "40~60%", "60~80%", "80% 초과", "미상"],
    "풍속3": ["0~4 m/s", "5~8 m/s", "9 m/s 이상", "미상"],
    "도착구간": ["5분 이하", "5~10분", "10~20분", "20분 초과", "미상"],
}
REF = {"주거유형": "아파트", "층수군": "1층", "구조군": "철근콘크리트계", "지하층": "없음", "발화요인": "부주의",
       "착화물": "전기,전자", "시간대": "12~17시", "계절": "여름", "연도": "2021", "시도": "경기도", "지역3": "그 외 전국",
       "층수세부": "1층", "층수9": "1층", "층수구간": "1~2층"}

JATAM_MAP = {"거주자 대응": "거주자 대응", "소규모화재로 미작동": "소규모화재로 미작동", "거주자없음": "거주자없음",
             "거주자 대응 실패": "거주자 대응 실패", "기타(미작동)": "미작동·불량(기타)", "전원차단": "미작동·불량(기타)",
             "수신기고장": "미작동·불량(기타)", "감지기 불량": "미작동·불량(기타)", "회로불량": "미작동·불량(기타)",
             "설비불량": "미작동·불량(기타)", "미상(작동)": "미상", "미상": "미상", "미상(미작동)": "미상"}
JABDONG_MAP = {"스프링클러설비": "스프링클러설비", "간이스프링클러설비": "간이스프링클러설비"}
STATE_MAP = {"사용중": "사용중", "공가": "공가", "신축": "공사·철거 중", "기타 공사중": "공사·철거 중", "철거중": "공사·철거 중",
             "개축": "공사·철거 중", "증축": "공사·철거 중"}
SIK_MAP = {"양식(옥)": "양식(옥)", "한식(옥)": "한식(옥)", "조립식": "조립식"}
JEUP_MAP = {"슬라브가": "슬라브가", "스레트가": "스레트가", "샌드위치패널": "샌드위치패널", "샌드위치판넬": "샌드위치패널",
            "칼라피복철판": "칼라피복철판", "와가": "기와", "시멘트기와": "기와", "한식기와": "기와",
            "비닐하우스": "비닐하우스·컨테이너", "컨테이너": "비닐하우스·컨테이너"}
STRUCT4_MAP = {"철근콘크리트계": "철근콘크리트계", "조적계": "조적계", "목조계": "목조계", "철골계": "철골·샌드위치·가설·기타",
               "샌드위치패널": "철골·샌드위치·가설·기타", "가설·경량": "철골·샌드위치·가설·기타", "기타·혼합": "철골·샌드위치·가설·기타"}


def cat(s, order):
    """3단계와 같은 범주화: 순서표에 없는 값이 있으면 멈춘다."""
    s = pd.Series(s).astype(object)
    present = set(s.dropna().astype(str))
    extra = present - set(order)
    assert not extra, f"범주 순서표에 없는 값: {extra}"
    return pd.Categorical(s, categories=[o for o in order if o in present])


def _bin(x, edges, labels, missing="미상"):
    out = pd.cut(x.astype(float), bins=edges, labels=labels[:-1] if missing else labels, right=True).astype(object)
    if missing:
        out = out.where(x.notna(), missing)
    return out


def load(data_path):
    """분석용 주거화재 자료를 읽고 3단계와 같은 분석 변수 + 4단계 추가 변수를 만든다."""
    df = pd.read_parquet(data_path)
    # ---- 3단계 load()와 같은 부분 ----
    df["주거유형"] = df["장소_소"].map(TYPE_MAP)
    assert df.loc[df["장소_소"].notna(), "주거유형"].notna().all(), "주거유형 대응표에 없는 장소_소가 있습니다"
    f = df["지상층수"].astype("float")
    df["층수군"] = pd.cut(f, bins=[0, 1, 2, 5, 10, np.inf], labels=ORDER["층수군"][:5]).cat.add_categories(["0층·미상"]).fillna("0층·미상")
    fi = f.where(f >= 1)
    df["층수세부"] = np.where(fi.isna(), None, np.where(fi >= 21, "21층 이상", fi.fillna(0).astype(int).astype(str) + "층"))
    df["층수9"] = pd.cut(fi, bins=[0, 1, 2, 3, 4, 5, 10, 15, 20, np.inf], labels=ORDER["층수9"]).astype(object)
    df["층수구간"] = pd.cut(fi, bins=[0, 2, 5, np.inf], labels=ORDER["층수구간"]).astype(object)
    df["지하층"] = np.select([df["지하층수"].isna().to_numpy(), (df["지하층수"].fillna(0) > 0).to_numpy()], ["미상", "있음"], "없음")
    df["발화요인"] = df["발화요인_대"].replace({"교통사고": "기타"})
    df["착화물"] = df["최초착화물_대"].replace({"간판,차양막등": "기타", "자동차,철도차량,선박,항공기": "기타"})
    df["시간대"] = pd.cut(df["기준시각"].astype("float"), bins=[-1, 5, 11, 17, 23], labels=["0~5시", "6~11시", "12~17시", "18~23시"])
    df["계절"] = df["계절_통합"]
    df["연도"] = df["화재연도"].astype(int).astype(str)
    df["시군구ID"] = df["시도"].astype(object) + " " + df["시군구"].astype(object)
    df["대전여부"] = df["대전여부"].fillna(False).astype(bool)
    df["유성구여부"] = df["유성구여부"].fillna(False).astype(bool)
    df["원인미상"] = (df["발화요인_대"] == "미상") | (df["최초착화물_대"] == "미상")
    df["지역3"] = np.where(df["지역정보_있음"], np.select([df["유성구여부"], df["대전여부"]], ["유성구", "대전(유성구 외)"], "그 외 전국"), None)
    df["확대"] = df["확대여부"].astype(int)                                            # Y1: 발화지점 밖으로 번짐
    t = df["장소_소"].map(TYPE_MAP)
    df["유형층수_불일치"] = ((t == "아파트") & (f < 5)) | ((t == "연립·다세대") & (f > 5)) | ((t == "다가구·다중") & (f > 4)) | ((t == "단독") & (f > 5))
    # ---- 4단계 추가 ----
    df["지상층수_수치"] = fi                                                            # 트리 모형용 수치 층수(1층 이상, 미상은 결측)
    df["층수3"] = pd.cut(fi, bins=[0, 1, 5, np.inf], labels=ORDER["층수3"]).astype(object)
    df["구조4"] = df["구조군"].map(STRUCT4_MAP)
    df["작은반복"] = (df["결합방식"] == "순서보정") | df["동일내용_다른조사서"].astype(bool)   # 3단계 '순서보정'·'동일내용' 행
    df["반기"] = df["화재연도"].astype(int) * 2 + (df["월_통합"].astype(int) > 6).astype(int)  # 시간 순서 교차검증용(연도×반기)
    # R(대응·설비 기록): 빈칸은 '기록없음'(미설치가 아님)
    df["자탐"] = df["자동화재탐지설비"].map(JATAM_MAP).where(df["자동화재탐지설비"].notna(), "기록없음")
    assert df["자탐"].notna().all(), "자탐 대응표에 없는 값"
    df["초기소화"] = df["초기소화활동"].where(df["초기소화활동"].notna(), "기록없음")
    df["자동소화"] = df["자동소화설비"].map(JABDONG_MAP).where(df["자동소화설비"].notna(), "기록없음").fillna("기타")
    # A 자료(2021–2023)에만 있는 건물·위치·기상·대응 변수
    isA = df["결합원천"].eq("A_화재현황")
    df["건물상태3"] = df["건물상태"].map(STATE_MAP).where(isA)
    df["방화관리"] = df["방화관리대상"].where(isA)
    df["보험의무"] = df["화재보험의무대상"].where(isA)
    df["구조식"] = df["구조_식"].map(SIK_MAP).fillna("기타").where(isA)              # A 행: 드문 값·빈칸은 '기타'
    df["구조즙"] = df["구조_즙"].map(JEUP_MAP).fillna("기타").where(isA)
    area = df["연면적_m2"].astype(float).where(isA)
    df["log연면적"] = np.log1p(area)
    df["연면적구간"] = _bin(area, [0, 60, 100, 200, 500, 1500, 10000, np.inf], ORDER["연면적구간"]).where(isA)
    dist = df["소방서거리_km"].astype(float).where(isA)
    dist = dist.where(dist < 99)                                                     # 99는 '미상' 자리표시값(A_확인_소방서거리99)
    df["소방서거리"] = dist
    df["소방서거리구간"] = _bin(dist, [-0.01, 2, 5, 10, np.inf], ORDER["소방서거리구간"]).where(isA)
    temp = df["기온_C"].astype(float).where(isA)
    hum = df["습도_pct"].astype(float).where(isA)
    df["기온"] = temp
    df["습도"] = hum
    df["기온구간"] = _bin(temp, [-np.inf, 0, 10, 20, 30, np.inf], ORDER["기온구간"]).where(isA)
    df["습도구간"] = _bin(hum, [-np.inf, 40, 60, 80, np.inf], ORDER["습도구간"]).where(isA)
    wind = df["풍속구간"].replace({"9~12 m/s": "9 m/s 이상", "13~17 m/s": "9 m/s 이상", "18 m/s 이상": "9 m/s 이상"})
    df["풍속3"] = wind.where(wind.notna(), "미상").where(isA)
    arr = df["도착소요_분"].astype(float).where(isA)
    arr = arr.where(arr <= 24 * 60)                                                   # 24시간 초과는 확인 표시 값이라 결측으로
    df["도착소요"] = arr
    df["도착구간"] = _bin(arr, [-0.01, 5, 10, 20, np.inf], ORDER["도착구간"]).where(isA)
    for c, o in ORDER.items():
        df[c] = cat(df[c], o)
    return df


def drop_unused(d):
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].cat.remove_unused_categories()
    return d


def make_samples(df):
    """3단계 표본(D, D1, D_main)과 4단계에서 더 쓰는 표본(C 전기간)."""
    D = df[df["지역정보_있음"]].copy()                       # 2021–2024: 지역·주거유형·접수시각이 있는 행
    D1 = drop_unused(D[D["층수군"] != "0층·미상"].copy())   # 층수를 아는 행('미상' 포함): 정책용 M1
    D_main = drop_unused(D1[~D1["원인미상"]].copy())          # 원인·착화물을 아는 행: M2·정보 사다리
    C1 = drop_unused(df[df["층수군"] != "0층·미상"].copy())  # 2021–2025, 층수를 아는 행: 분할 (c)
    C_main = drop_unused(C1[~C1["원인미상"]].copy())
    return {"D": D, "D1": D1, "D_main": D_main, "C1": C1, "C_main": C_main}


def split_a(d):
    """분할 (a) 공통 변수: 2021–22 학습 / 2023 검증 / 2024 시험. 대전은 학습·검증·전국 시험에서 빼고 따로 평가한다."""
    nd = ~d["대전여부"]
    yr = d["연도"].astype(str)
    return {"학습": d[nd & yr.isin(["2021", "2022"])], "검증": d[nd & (yr == "2023")], "시험": d[nd & (yr == "2024")],
            "대전": d[d["대전여부"]]}


def split_b(d):
    """분할 (b) 확장 변수(A 결합 2021–2023): 2021–22 학습 / 2023 시험. 대전은 (a)와 같이 학습·시험에서 뺀다."""
    nd = ~d["대전여부"]
    isA = d["결합원천"].eq("A_화재현황")
    yr = d["연도"].astype(str)
    return {"학습": d[nd & isA & yr.isin(["2021", "2022"])], "시험": d[nd & isA & (yr == "2023")], "대전": d[d["대전여부"] & isA]}


def split_c(d):
    """분할 (c) 최소 변수(C 자료 변수만, 2021–2025): 2021–24 학습 / 2025 시험. 2025년은 지역이 없어 대전을 가를 수 없으므로 전국 전체."""
    yr = d["연도"].astype(str)
    return {"학습": d[yr.isin(["2021", "2022", "2023", "2024"])], "시험": d[yr == "2025"]}


# ---------------------------------------------------------------------------
# 2. 특성 묶음 (정보 시점 사다리). logit = 모두 범주형, tree = 층수 등은 수치형
# ---------------------------------------------------------------------------
P_LOGIT = ["주거유형", "층수9", "구조군", "지하층"]
P_TREE = ["주거유형", "지상층수_수치", "구조군", "지하층"]
S_ALL = ["발화요인", "착화물", "시간대", "계절"]
R_ALL = ["자탐", "초기소화", "자동소화"]
PX_LOGIT = ["건물상태3", "방화관리", "보험의무", "구조식", "구조즙", "연면적구간", "소방서거리구간"]
PX_TREE = ["건물상태3", "방화관리", "보험의무", "구조식", "구조즙", "log연면적", "소방서거리"]
SX_LOGIT = ["기온구간", "습도구간", "풍속3"]
SX_TREE = ["기온", "습도", "풍속3"]
NUMERIC = {"지상층수_수치", "log연면적", "소방서거리", "기온", "습도", "도착소요"}

FEATS = {
    # 분할 (a) 공통 변수
    "M1": {"logit": P_LOGIT, "tree": P_TREE, "info": "P"},
    "M2": {"logit": P_LOGIT + S_ALL, "tree": P_TREE + S_ALL, "info": "P+S"},
    "M3": {"logit": P_LOGIT + S_ALL + R_ALL, "tree": P_TREE + S_ALL + R_ALL, "info": "P+S+R(참고)"},
    "M1지역": {"logit": P_LOGIT + ["시도"], "tree": P_TREE + ["시도"], "info": "P+시도(비교용)"},
    "M2지역": {"logit": P_LOGIT + S_ALL + ["시도"], "tree": P_TREE + S_ALL + ["시도"], "info": "P+S+시도(비교용)"},
    "M2미상": {"logit": P_LOGIT + S_ALL, "tree": P_TREE + S_ALL, "info": "P+S, '미상' 범주 포함(누수 민감도)"},
    # 분할 (b) 확장 변수(A 결합 2021–2023)
    "M1확장": {"logit": P_LOGIT + PX_LOGIT, "tree": P_TREE + PX_TREE, "info": "P+A 건물·위치"},
    "M2확장": {"logit": P_LOGIT + PX_LOGIT + S_ALL + SX_LOGIT, "tree": P_TREE + PX_TREE + S_ALL + SX_TREE, "info": "P+A 건물·위치+S+기상"},
    "M3확장": {"logit": P_LOGIT + PX_LOGIT + S_ALL + SX_LOGIT + R_ALL + ["도착구간"],
             "tree": P_TREE + PX_TREE + S_ALL + SX_TREE + R_ALL + ["도착소요"], "info": "M2확장+R+도착시간(참고)"},
    # 분할 (c) C 자료 변수만(2021–2025)
    "M1c": {"logit": ["층수9", "구조군", "지하층"], "tree": ["지상층수_수치", "구조군", "지하층"], "info": "P(C 변수)"},
    "M2c": {"logit": ["층수9", "구조군", "지하층", "발화요인", "착화물", "계절"],
            "tree": ["지상층수_수치", "구조군", "지하층", "발화요인", "착화물", "계절"], "info": "P+S(C 변수)"},
}
# 어떤 모형에도 넣지 않는 열(정보 시점 R·O·ID·QA 중 대표). 누수 점검에서 확인한다.
FORBIDDEN_IN_M1M2 = ["연소확대범위", "확대여부", "확대", "인명피해_계", "사망", "부상", "재산피해_천원", "그을음면적_m2",
                     "연소확대사유", "사유_개수", "연소확대물_대", "연소확대물_소", "자동화재탐지설비", "자탐_기록", "자탐",
                     "초기소화활동", "초기소화_기록", "초기소화", "자동소화설비", "자동소화설비_기록", "자동소화",
                     "출동소요_분", "도착소요_분", "도착소요", "도착구간", "초진소요_분", "완진소요_분", "귀소소요_분",
                     "결합방식", "결합원천", "동일내용_다른조사서", "중복의심", "작은반복", "조사서번호", "연도", "반기"]


def algo_kind(algo):
    return "logit" if algo in ("logit", "score") else "tree"


def feature_cols(fs, algo):
    return list(FEATS[fs][algo_kind(algo)])


# ---------------------------------------------------------------------------
# 3. 모형 래퍼: fit(d, y) / predict(d) -> 확대 확률
# ---------------------------------------------------------------------------
DEFAULTS = {
    "logit": {"C": 1.0, "l1_ratio": 0.0},
    "lgbm": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "reg_lambda": 0.001,
             "colsample_bytree": 1.0, "subsample": 1.0, "cat_smooth": 10.0, "min_data_per_group": 100},
    "xgb": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1.0, "reg_lambda": 1.0,
            "subsample": 1.0, "colsample_bytree": 1.0},
    "cat": {"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0, "random_strength": 1.0},
    "ebm": {"interactions": 10, "learning_rate": 0.015, "min_samples_leaf": 4, "max_leaves": 2},
}
ALGO_NAME = {"m0": "M0(유형 평균)", "logit": "로지스틱(탄력망)", "lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost",
             "ebm": "EBM", "score": "정수 점수표"}


class FireModel:
    """한 알고리즘 + 한 특성 묶음. 범주 수준은 학습 자료에서만 정한다(학습에 없던 수준은 결측으로 본다)."""

    def __init__(self, algo, cols, params=None, seed=SEED):
        self.algo, self.cols, self.seed = algo, list(cols), seed
        self.params = dict(DEFAULTS.get(algo, {}))
        if params:
            self.params.update(params)
        self.levels = {}

    # ---- 설계 행렬 ----
    def _cat_cols(self):
        return [c for c in self.cols if c not in NUMERIC]

    def _frame(self, d, fit=False):
        X = {}
        for c in self.cols:
            if c in NUMERIC:
                X[c] = pd.to_numeric(d[c], errors="coerce").astype(float).to_numpy()
                continue
            v = d[c].astype(object)
            if fit:
                cats = list(d[c].cat.categories) if isinstance(d[c].dtype, pd.CategoricalDtype) else sorted(v.dropna().unique())
                present = set(v.dropna())
                self.levels[c] = [x for x in cats if x in present]
            X[c] = pd.Categorical(v, categories=self.levels[c])
        X = pd.DataFrame(X, index=pd.RangeIndex(len(d)))          # 부트스트랩 표본의 중복 행 이름과 무관하게 위치로 맞춘다
        if self.algo == "logit":
            parts = [pd.get_dummies(X[c], prefix=c, prefix_sep="=", dtype=float) for c in self.cols]
            M = pd.concat(parts, axis=1)
            if fit:
                self.design_cols = list(M.columns)
            return M.reindex(columns=self.design_cols, fill_value=0.0).to_numpy(dtype=float)
        if self.algo in ("cat", "ebm"):
            for c in self._cat_cols():
                X[c] = X[c].astype(object).where(X[c].notna(), "결측").astype(str)
        return X

    def fit(self, d, y):
        y = np.asarray(y).astype(int)
        X = self._frame(d, fit=True)
        p, s = self.params, self.seed
        if self.algo == "logit":
            from sklearn.linear_model import LogisticRegression
            l1 = float(p["l1_ratio"])
            solver = "lbfgs" if l1 == 0 else "saga"
            self.m = LogisticRegression(C=float(p["C"]), l1_ratio=l1, solver=solver, max_iter=5000, tol=1e-5, random_state=s)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                self.m.fit(X, y)
        elif self.algo == "lgbm":
            import lightgbm as lgb
            self.m = lgb.LGBMClassifier(objective="binary", n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
                                        num_leaves=int(p["num_leaves"]), min_child_samples=int(p["min_child_samples"]),
                                        reg_lambda=float(p["reg_lambda"]), colsample_bytree=float(p["colsample_bytree"]),
                                        subsample=float(p["subsample"]), subsample_freq=1 if float(p["subsample"]) < 1 else 0,
                                        cat_smooth=float(p["cat_smooth"]), min_data_per_group=int(p["min_data_per_group"]),
                                        max_cat_to_onehot=4, n_jobs=N_THREADS, random_state=s, verbose=-1,
                                        deterministic=True, force_row_wise=True)
            self.m.fit(X, y)
        elif self.algo == "xgb":
            import xgboost as xgb
            self.m = xgb.XGBClassifier(n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
                                       max_depth=int(p["max_depth"]), min_child_weight=float(p["min_child_weight"]),
                                       reg_lambda=float(p["reg_lambda"]), subsample=float(p["subsample"]),
                                       colsample_bytree=float(p["colsample_bytree"]), tree_method="hist", device="cpu",
                                       enable_categorical=True, max_cat_to_onehot=4, n_jobs=N_THREADS, random_state=s,
                                       eval_metric="logloss")
            self.m.fit(X, y)
        elif self.algo == "cat":
            from catboost import CatBoostClassifier
            cat_idx = [i for i, c in enumerate(self.cols) if c not in NUMERIC]
            self.m = CatBoostClassifier(iterations=int(p["iterations"]), learning_rate=float(p["learning_rate"]), depth=int(p["depth"]),
                                        l2_leaf_reg=float(p["l2_leaf_reg"]), random_strength=float(p["random_strength"]),
                                        loss_function="Logloss", thread_count=N_THREADS, random_seed=s, verbose=0,
                                        allow_writing_files=False, cat_features=cat_idx)
            self.m.fit(X, y)
        elif self.algo == "ebm":
            from interpret.glassbox import ExplainableBoostingClassifier
            ftypes = ["continuous" if c in NUMERIC else "nominal" for c in self.cols]
            self.m = ExplainableBoostingClassifier(feature_names=self.cols, feature_types=ftypes, interactions=int(p["interactions"]),
                                                   learning_rate=float(p["learning_rate"]), min_samples_leaf=int(p["min_samples_leaf"]),
                                                   max_leaves=int(p["max_leaves"]), outer_bags=8, n_jobs=N_THREADS, random_state=s)
            self.m.fit(X, y)
        else:
            raise ValueError(self.algo)
        return self

    def predict(self, d):
        X = self._frame(d)
        return self.m.predict_proba(X)[:, 1].astype(float)

    def logit_coef(self):
        """로지스틱의 설계 열별 계수(모든 수준을 넣은 벌점 모형이라 기준 범주가 없다)."""
        assert self.algo == "logit"
        return pd.Series(self.m.coef_[0], index=self.design_cols), float(self.m.intercept_[0])


class GroupMean:
    """M0: 학습 자료의 집단별 평균 확대율(집단이 학습에 없으면 전체 평균)."""

    def __init__(self, col="주거유형"):
        self.col = col

    def fit(self, d, y):
        y = pd.Series(np.asarray(y).astype(float), index=d.index)
        self.means = y.groupby(d[self.col].astype(object)).mean().to_dict()
        self.overall = float(y.mean())
        return self

    def predict(self, d):
        return d[self.col].astype(object).map(self.means).fillna(self.overall).astype(float).to_numpy()


# ---------------------------------------------------------------------------
# 4. 지표
# ---------------------------------------------------------------------------
def roc_auc(y, p):
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, p):
    """sklearn average_precision_score와 같은 정의(같은 점수는 한 임곗값으로 묶는 계단식 PR 면적)."""
    y = np.asarray(y)
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-np.asarray(p), kind="mergesort")
    ys, ps = y[order], np.asarray(p)[order]
    idx = np.r_[np.where(np.diff(ps))[0], len(ys) - 1]
    tps = np.cumsum(ys)[idx]
    fps = (idx + 1) - tps
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p, eps=1e-12):
    p = np.clip(np.asarray(p), eps, 1 - eps)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def top_k(y, p, k):
    """위험 상위 k 비율의 화재가 번진 화재를 잡아내는 비율(재현율)과 그 안의 확대율(정밀도).
    경계에 같은 점수가 여럿이면 무작위로 고른다고 보고 기댓값을 쓴다(M0처럼 점수 종류가 적은 모형도 공정하게 비교)."""
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    K = int(round(k * n))
    if K <= 0 or y.sum() == 0:
        return np.nan, np.nan
    ps = np.sort(p)[::-1]
    t = ps[K - 1]
    above = p > t
    tie = p == t
    need = K - above.sum()
    pos = y[above].sum() + need * y[tie].sum() / tie.sum()
    return float(pos / y.sum()), float(pos / K)


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _irls(X, y, offset=None, iters=50):
    """작은 로지스틱 회귀(절편·기울기)용 뉴턴법."""
    b = np.zeros(X.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(iters):
        eta = X @ b + off
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        g = X.T @ (y - mu)
        H = (X * W[:, None]).T @ X
        step = np.linalg.solve(H + 1e-10 * np.eye(len(b)), g)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def calib_params(y, p):
    """보정 절편(calibration-in-the-large: logit(p)를 오프셋으로 둔 절편)과 보정 기울기."""
    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    a = _irls(np.ones((len(y), 1)), y, offset=lp)[0]
    b = _irls(np.c_[np.ones(len(y)), lp], y)
    return float(a), float(b[1])


def metric_set(y, p, with_calib=False):
    y = np.asarray(y)
    p = np.asarray(p)
    c10, p10 = top_k(y, p, 0.10)
    c20, p20 = top_k(y, p, 0.20)
    out = {"AP": average_precision(y, p), "ROC_AUC": roc_auc(y, p), "Brier": brier(y, p), "logloss": log_loss(y, p),
           "포착10": c10, "포착20": c20, "정밀10": p10, "정밀20": p20, "O/E": float(y.sum() / p.sum()),
           "평균예측": float(p.mean()), "관측확대율": float(y.mean())}
    if with_calib:
        out["보정절편"], out["보정기울기"] = calib_params(y, p)
    return out


BOOT_METRICS = ["AP", "ROC_AUC", "Brier", "포착10", "포착20", "정밀10", "정밀20", "O/E"]


def _fast_metrics(y, p):
    """BOOT_METRICS를 정렬 한 번으로 계산(부트스트랩용). 정의는 average_precision·roc_auc·top_k와 같다(동점 처리 포함)."""
    n = len(y)
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(ps)), n - 1]          # 같은 점수 묶음의 마지막 위치
    tps = np.cumsum(ys)[last].astype(float)
    cnt = (last + 1).astype(float)
    fps = cnt - tps
    P = tps[-1]
    N = n - P
    if P == 0 or N == 0:
        return [np.nan] * 8
    ap = float(np.sum(np.diff(np.r_[0.0, tps / P]) * (tps / cnt)))
    tp_g = np.diff(np.r_[0.0, tps])
    fp_g = np.diff(np.r_[0.0, fps])
    auc = float((np.sum(tp_g * (N - fps)) + 0.5 * np.sum(tp_g * fp_g)) / (P * N))
    out_k = []
    for k in (0.10, 0.20):
        K = int(round(k * n))
        gi = int(np.searchsorted(last, K - 1))
        prev_cnt = cnt[gi - 1] if gi > 0 else 0.0
        prev_tp = tps[gi - 1] if gi > 0 else 0.0
        pos = prev_tp + (K - prev_cnt) * tp_g[gi] / (cnt[gi] - prev_cnt)
        out_k.append((pos / P, pos / K))
    return [ap, auc, float(np.mean((p - y) ** 2)), out_k[0][0], out_k[1][0], out_k[0][1], out_k[1][1], float(y.sum() / p.sum())]


def bootstrap(y, preds, groups=None, B=2000, seed=SEED, pairs=()):
    """시군구 군집 부트스트랩(groups가 없으면 행 부트스트랩) 95% 백분위 구간.
    preds: {모형이름: 예측확률}. pairs: [(A, B)] → A−B 차이의 구간(같은 재표본으로 짝지어 계산).
    반환: (지표 표, 차이 표)."""
    y = np.asarray(y).astype(int)
    names = list(preds)
    P = {k: np.asarray(v, dtype=float) for k, v in preds.items()}
    rng = np.random.default_rng(seed)
    if groups is not None:
        codes, uniq = pd.factorize(pd.Series(groups).astype(str))
        rows = [np.where(codes == g)[0] for g in range(len(uniq))]
        G = len(uniq)
    vals = np.full((B, len(names), len(BOOT_METRICS)), np.nan)
    for b in range(B):
        if groups is not None:
            idx = np.concatenate([rows[g] for g in rng.integers(0, G, G)])
        else:
            idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        for j, k in enumerate(names):
            vals[b, j] = _fast_metrics(yb, P[k][idx])
    point = np.array([_fast_metrics(y, P[k]) for k in names])
    rows_out = []
    for j, k in enumerate(names):
        for m, met in enumerate(BOOT_METRICS):
            lo, hi = np.nanpercentile(vals[:, j, m], [2.5, 97.5])
            rows_out.append({"모형": k, "지표": met, "값": point[j, m], "하한": lo, "상한": hi})
    diffs = []
    for a, c in pairs:
        ja, jc = names.index(a), names.index(c)
        for m, met in enumerate(BOOT_METRICS):
            dv = vals[:, ja, m] - vals[:, jc, m]
            lo, hi = np.nanpercentile(dv, [2.5, 97.5])
            diffs.append({"비교": f"{a} − {c}", "A": a, "B": c, "지표": met, "차이": point[ja, m] - point[jc, m], "하한": lo, "상한": hi,
                          "A가 나음 비율": float(np.nanmean(dv < 0)) if met == "Brier" else float(np.nanmean(dv > 0))})
    return pd.DataFrame(rows_out), pd.DataFrame(diffs)


def wide_ci(tab, digits=3, metrics=None):
    """bootstrap() 지표 표를 '값 (하한~상한)' 문자열의 넓은 표로."""
    t = tab.copy()
    if metrics:
        t = t[t["지표"].isin(metrics)]
    t["표기"] = [f"{v:.{digits}f} ({lo:.{digits}f}~{hi:.{digits}f})" for v, lo, hi in zip(t["값"], t["하한"], t["상한"])]
    w = t.pivot(index="모형", columns="지표", values="표기")
    order = list(dict.fromkeys(tab["모형"]))
    cols = [m for m in (metrics or BOOT_METRICS) if m in w.columns]
    return w.loc[order, cols]


def calib_curve(y, p, bins=10):
    """예측 위험 10분위별 평균 예측 vs 관측 확대율(Wilson 95% 구간)."""
    from statsmodels.stats.proportion import proportion_confint
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    t = g.agg(n=("y", "size"), 관측=("y", "mean"), 예측=("p", "mean"), 사건=("y", "sum")).reset_index()
    lo, hi = proportion_confint(t["사건"], t["n"], method="wilson")
    t["관측_하한"], t["관측_상한"] = lo, hi
    return t


def net_benefit(y, p, thresholds):
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    out = []
    prev = y.mean()
    for t in thresholds:
        treat = p >= t
        tp = (treat & (y == 1)).sum() / n
        fp = (treat & (y == 0)).sum() / n
        out.append({"임곗값": t, "순이익": tp - fp * t / (1 - t), "모두점검": prev - (1 - prev) * t / (1 - t), "점검비율": treat.mean()})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 5. 시간 순서 교차검증과 Optuna 튜닝
# ---------------------------------------------------------------------------
def time_folds(d, n_val_halves=3):
    """학습 기간 안의 확장 창 시간 순서 교차검증: 반기 단위로 앞 기간 학습 → 바로 다음 반기 검증."""
    halves = sorted(d["반기"].unique())
    folds = []
    for v in halves[-n_val_halves:]:
        tr = np.where(d["반기"].to_numpy() < v)[0]
        va = np.where(d["반기"].to_numpy() == v)[0]
        folds.append((tr, va))
    return folds


def half_label(h):
    return f"{h // 2}{'H2' if h % 2 else 'H1'}"


def suggest(algo, trial):
    if algo == "logit":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True), "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0)}
    if algo == "lgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 800, step=25),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 400, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 100.0, log=True),
                "min_data_per_group": trial.suggest_int("min_data_per_group", 10, 200, log=True)}
    if algo == "xgb":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 800, step=25),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0)}
    if algo == "cat":
        return {"iterations": trial.suggest_int("iterations", 100, 1000, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "depth": trial.suggest_int("depth", 3, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True)}
    if algo == "ebm":
        return {"interactions": trial.suggest_categorical("interactions", [0, 5, 10, 20]),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 50, log=True),
                "max_leaves": trial.suggest_int("max_leaves", 2, 3)}
    raise ValueError(algo)


def cv_score(algo, cols, d, y, params, folds, seed=SEED):
    ll, ap, br = [], [], []
    for tr, va in folds:
        m = FireModel(algo, cols, params, seed).fit(d.iloc[tr], y[tr])
        p = m.predict(d.iloc[va])
        ll.append(log_loss(y[va], p))
        ap.append(average_precision(y[va], p))
        br.append(brier(y[va], p))
    return float(np.mean(ll)), float(np.mean(ap)), float(np.mean(br))


def tune(algo, cols, d, y, n_trials, seed=SEED, log_path=None, tag=""):
    """학습 기간 안의 시간 순서 교차검증(평균 log loss 최소화)으로 Optuna TPE 튜닝. 첫 시도는 기본값."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = np.asarray(y).astype(int)
    folds = time_folds(d)
    t0 = time.time()

    def objective(trial):
        params = suggest(algo, trial)
        ll, ap, br = cv_score(algo, cols, d, y, params, folds, seed)
        trial.set_user_attr("AP", ap)
        trial.set_user_attr("Brier", br)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {tag} {algo} trial {trial.number:3d} logloss={ll:.5f} AP={ap:.4f} "
                         f"Brier={br:.5f} ({time.time() - t0:.0f}s)\n")
        return ll

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    default = {k: v for k, v in DEFAULTS[algo].items()}
    study.enqueue_trial(default)
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    best = dict(DEFAULTS[algo])
    best.update(study.best_params)
    hist = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    return best, study.best_value, hist, time.time() - t0


# ---------------------------------------------------------------------------
# 6. 확률 보정(검증 연도로 맞춘 Platt), 파일 고정
# ---------------------------------------------------------------------------
def platt_fit(y, p):
    b = _irls(np.c_[np.ones(len(y)), _logit(p)], np.asarray(y, dtype=float))
    return float(b[0]), float(b[1])


def platt_apply(p, a, b):
    return 1 / (1 + np.exp(-(a + b * _logit(p))))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 7. 해석 도우미
# ---------------------------------------------------------------------------
def tree_shap(model, d):
    """부스팅 모형의 정확한 TreeSHAP 값(로그 오즈 척도). 각 라이브러리의 내장 계산을 쓴다
    (LightGBM pred_contrib, XGBoost pred_contribs, CatBoost ShapValues). 반환: (n×특성 DataFrame, 기준값 배열)."""
    X = model._frame(d)
    if model.algo == "lgbm":
        c = model.m.predict(X, pred_contrib=True)
    elif model.algo == "xgb":
        import xgboost as xgb
        c = model.m.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    elif model.algo == "cat":
        from catboost import Pool
        cat_idx = [i for i, col in enumerate(model.cols) if col not in NUMERIC]
        c = model.m.get_feature_importance(Pool(X, cat_features=cat_idx), type="ShapValues")
    else:
        raise ValueError(model.algo)
    c = np.asarray(c)
    return pd.DataFrame(c[:, :-1], columns=model.cols, index=d.index), c[:, -1]


def logit_refcoded(model, ref=None):
    """모든 수준을 넣은 벌점 로지스틱을 '기준 범주 + 계수' 표기로 바꾼다(예측값은 같다).
    logit = b0 + Σ_v β[v=l] = (b0 + Σ_v β[v=r_v]) + Σ_v (β[v=l] − β[v=r_v])."""
    ref = REF if ref is None else ref
    coef, b0 = model.logit_coef()
    rows, intercept = [], b0
    for c in model.cols:
        levels = model.levels[c]
        r = ref.get(c, levels[0])
        if r not in levels:
            r = levels[0]
        br = coef[f"{c}={r}"]
        intercept += br
        for lv in levels:
            rows.append({"변수": c, "범주": lv, "기준 범주": r, "계수(로그 오즈)": float(coef[f"{c}={lv}"] - br),
                         "오즈비": float(np.exp(coef[f"{c}={lv}"] - br))})
    return pd.DataFrame(rows), float(intercept)
