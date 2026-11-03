"""4단계 노트북들이 함께 쓰는 첫 셀(공통 설정). 빌드 스크립트가 각 노트북 맨 앞에 넣는다."""

SETUP = r'''
import os, sys, json, time, platform, warnings
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_v] = "8"                       # 공용 서버: 행렬 계산 스레드를 8개로 제한(각 라이브러리 n_jobs도 8)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True                 # 결과 폴더에 __pycache__를 남기지 않는다
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from IPython.display import display

ML_DIR = Path.cwd().resolve()
assert ML_DIR.name.endswith("머신러닝"), f"이 노트북은 (번호)_머신러닝 폴더에서 실행해야 합니다: {ML_DIR}"
BASE = ML_DIR.parent
_prep = sorted(BASE.glob("*데이터_전처리"))       # 폴더 이름 앞에 단계 번호가 붙어도 찾는다(예: 1_데이터_전처리)
assert len(_prep) == 1, f"전처리 폴더를 하나로 찾지 못했습니다: {_prep}"
DATA = _prep[0] / "결과_데이터" / "분석용_주거화재_2021_2025.parquet"
assert DATA.exists(), f"분석용 자료가 없습니다: {DATA}"
FIG, TAB, CFG, MOD, BUILD = [ML_DIR / x for x in ["결과_그림", "결과_표", "설정", "모형", "_build"]]
for _d in [FIG, TAB, CFG, MOD, BUILD]:
    _d.mkdir(exist_ok=True)
sys.path.insert(0, str(ML_DIR))
import ml_tools as mt
SEED = mt.SEED

import sklearn, lightgbm, xgboost, catboost, interpret, optuna, shap
RUN_AT = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print("실행 시각:", RUN_AT, "| python", platform.python_version(), "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "| lightgbm", lightgbm.__version__, "| xgboost", xgboost.__version__,
      "| catboost", catboost.__version__, "| interpret", interpret.__version__, "| optuna", optuna.__version__, "| shap", shap.__version__)
print("스레드 제한:", {k: os.environ[k] for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]}, "| 라이브러리 n_jobs =", mt.N_THREADS, "| 시드 =", SEED)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 60)
pd.set_option("display.max_rows", 150)

# ---- 그림 기본값 (2·3단계와 같은 팔레트) ----
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c3c2b7"
PURPLE, RED = "#7c5cc4", "#c8423b"
plt.rcParams.update({
    "font.family": "NanumBarunGothic", "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "font.size": 9,
})
warnings.filterwarnings("ignore", message=".*findfont.*")
warnings.filterwarnings("ignore", category=FutureWarning)

def style(ax, grid_axis="x"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)

def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.show()

def save_table(t, name, index=False):
    t.to_csv(TAB / name, encoding="utf-8-sig", index=index)

# ---- 자료와 표본 (3단계와 같은 정의) ----
df = mt.load(DATA)
S = mt.make_samples(df)
D, D1, D_main, C1, C_main = S["D"], S["D1"], S["D_main"], S["C1"], S["C_main"]
print(f"분석용 주거화재 {len(df):,}건 (2021–2025) | D(2021–2024, 지역 있음) {len(D):,} | D1(층수 앎) {len(D1):,}, 확대 {D1['확대'].mean()*100:.1f}% "
      f"| D_main(원인·착화물도 앎) {len(D_main):,}, 확대 {D_main['확대'].mean()*100:.1f}% | C1(2021–2025, 층수 앎) {len(C1):,}")
'''
