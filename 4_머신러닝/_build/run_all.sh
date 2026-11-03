#!/usr/bin/env bash
# 4단계 노트북 전체를 빌드 스크립트로 다시 만들고 01 → 02 → 03 → 04 → 05 → 07 → 08 → 06 순서로 처음부터 실행한다(커널 fire-eda, CPU, 스레드 8).
# 사용: bash run_all.sh [--retune]   (로그: _build/run_all.log 로 받으려면 bash run_all.sh > run_all.log 2>&1)
#   --retune : 분할 (b)·(c) 튜닝 캐시(설정/튜닝_분할bc.json)를 _build/로 옮긴 뒤 처음부터 다시 튜닝한다.
#              이 선택지가 없으면 노트북 06은 캐시가 있을 때 그 값을 쓰고(출력에 '기존 튜닝 결과를 씀'이라고 적음) 다시 튜닝하지 않는다.
#              분할 (a) 튜닝(노트북 02)은 캐시를 쓰지 않고 항상 다시 한다.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
RETUNE=0
for arg in "$@"; do
  case "$arg" in
    --retune) RETUNE=1 ;;
    *) echo "알 수 없는 선택지: $arg (쓸 수 있는 것: --retune)"; exit 2 ;;
  esac
done
cd "$(dirname "$0")"
CACHE=../설정/튜닝_분할bc.json
if [ -f "$CACHE" ]; then
  if [ "$RETUNE" = 1 ]; then
    BK="튜닝_분할bc_캐시_$(date +%Y%m%d_%H%M%S).json"
    mv "$CACHE" "$BK"
    echo "(b)·(c) 튜닝 캐시를 _build/$BK 로 옮겼다 → 노트북 06에서 다시 튜닝한다"
  else
    echo "(b)·(c) 튜닝 캐시가 있어 노트북 06은 그 값을 쓴다(다시 튜닝하려면 --retune)"
  fi
fi
PY=/home/junseong/work/빅데이터_경진대회/.venv/bin/python
for b in build_n01.py build_n02.py build_n03.py build_n04.py build_n05.py build_n06.py build_n07.py build_n08.py; do
  "$PY" "$b"
done
"$PY" nbhelp4.py run \
  01_자료준비_분할_누수점검.ipynb \
  02_튜닝_분할a_시간순서CV.ipynb \
  03_검증연도_모형선택_보정.ipynb \
  04_시험평가_분할a_2024.ipynb \
  05_해석_SHAP_EBM_점수표.ipynb \
  07_대전_유성구_적용.ipynb \
  08_화면용_자료.ipynb \
  06_분할bc_확장변수_최소변수.ipynb
echo "전체 실행 끝: $(date '+%F %T')"
