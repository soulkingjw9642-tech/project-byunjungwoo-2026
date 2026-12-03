# 로지스틱 회귀 최적화 비교 (Batch GD · SGD · Mini-batch GD)
# 컨테이너 안에서 저장소 루트에서 실행한다 (docker compose exec lab bash).
#
#   make test         유닛 테스트 (기울기 · B=1/B=N 동치 · 마지막 배치 · BCE)
#   make run          구현 검증 출력 + 저장된 결과 요약표 (수 초)
#   make bench-quick  축소 실험 (N=1k/5k, 2회 반복, 수 초)
#   make report       전체 실험 → 집계 → 그래프 → 보충 실험 → 캡처 (약 2분)
#   make clean        캐시 정리
#
# 결과 폴더는 OUT으로 바꿀 수 있다:  make report OUT=reproduction

PY ?= python3
OUT ?= results

# 시간 측정을 공평하게 하기 위해 BLAS 스레드를 1개로 고정한다.
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: all run test check bench bench-quick analyze figures summary extra capture report clean debug

all: test

test:
	@$(PY) -m unittest discover -s tests -v

check:
	@$(PY) src/check.py

run: check
	@echo
	@$(PY) src/summary.py results

bench:
	$(PY) src/benchmark.py --out $(OUT)

bench-quick:
	$(PY) src/benchmark.py --out quick --quick

analyze:
	$(PY) src/analyze.py $(OUT)

figures:
	$(PY) src/figures.py $(OUT)

summary:
	@$(PY) src/summary.py $(OUT)

extra:
	$(PY) src/extra_lr.py | tee $(OUT)/extra_lr.txt

capture:
	@{ echo '$$ python check.py'; $(PY) src/check.py; echo; echo '$$ python summary.py $(OUT)'; $(PY) src/summary.py $(OUT); } > $(OUT)/console.txt
	$(PY) src/capture.py $(OUT)

report: bench analyze figures extra capture summary

# C 예제를 지웠으므로 디버그 빌드 대상이 없다. VS Code에서는 F5 → "Python 디버그 (현재 파일)"을 쓴다.
debug:
	@echo "이 프로젝트는 Python만 사용합니다. F5 → Python 디버그 (현재 파일)을 쓰세요."

clean:
	rm -rf src/__pycache__ tests/__pycache__ quick
