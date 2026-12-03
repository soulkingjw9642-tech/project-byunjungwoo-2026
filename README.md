# 로지스틱 회귀에서 배치 크기는 무엇을 바꾸는가?

2026-2 고급알고리즘 개인프로젝트 · 첨단융합공학부 2026193120 변정우

같은 로지스틱 회귀 모델을 **Batch GD, SGD, Mini-batch GD(B = 8/32/128/512)** 로 학습하고
다음 네 기준으로 비교합니다.

1. 동일 epoch: 12 epoch 뒤의 학습 시간, 테스트 BCE, 정확도
2. 동일 목표: 훈련 BCE 0.50에 처음 도달한 시간
3. 동일 시간: 50 ms 안에 도달한 손실
4. 추가 메모리: 1 epoch 동안의 `tracemalloc` peak

조건은 N = 1k/5k/10k/50k, d = 20/100, η = 0.001/0.01/0.1, 방법 6종으로 총 144개이며, 각 조건을 5회 반복합니다.

## 실행 환경

이 저장소는 `algorithm-env` template에서 만들었습니다. Codespaces(**Code → Codespaces → Create codespace on main**)
또는 로컬 Docker로 엽니다.

```sh
docker compose up -d --build
docker compose exec lab bash
```

컨테이너 이미지에 NumPy, pandas, matplotlib, Pillow, 한글 글꼴을 추가했습니다(`Dockerfile`).
컨테이너 없이 돌리려면 Python 3.10 이상에서 `python3 -m pip install -r requirements.txt` 후 같은 `make` 명령을 쓰면 됩니다.

## 돌려보기

| 명령 | 하는 일 | 시간 |
| --- | --- | --- |
| `make test` | 유닛 테스트 5개 (기울기 검증, B=1·B=N 동치, 마지막 배치, BCE) | 1초 |
| `make run` | 구현 검증 출력 + `results/`에 저장된 결과 요약표 | 1초 |
| `make bench-quick` | 축소 실험 (N=1k/5k, 2회 반복) → `quick/` | 수 초 |
| `make report` | 전체 실험 → 집계 → 그래프 → 보충 실험 → 실행 캡처 → 요약 | 약 2분 |
| `make report OUT=reproduction` | 위와 같되 결과를 `reproduction/`에 저장 | 약 2분 |
| `make clean` | 캐시 정리 | |

`make report`는 BLAS 스레드를 1개로 고정하고(`Makefile`의 `export`) 다음을 차례로 실행합니다.

```sh
python3 src/benchmark.py --out results   # 실험 → runs.csv, curves.csv, budget.csv, memory.csv, env.json
python3 src/analyze.py results           # 집계 → summary.json
python3 src/figures.py results           # 그래프 → fig1 ~ fig5
python3 src/extra_lr.py                  # 보충 실험 (Batch GD, 학습률 1/L) → extra_lr.txt
python3 src/capture.py results           # 실행 캡처 → fig6_console.png
python3 src/summary.py results           # 대표 조건 요약표
```

시간 값은 장치마다 다르지만, 갱신 횟수·손실·정확도는 같은 시드에서 동일하게 재현됩니다.

## 저장소 구조

```plaintext
├── config.json          # 데이터 시드, N·d·η·B 목록, 반복 횟수, 목표 손실, 시간 예산
├── requirements.txt
├── Makefile             # test · run · bench-quick · report · clean
├── Dockerfile           # template 이미지 + NumPy · pandas · matplotlib · Pillow · 한글 글꼴
├── src/
│   ├── optim.py         # 데이터 생성기, 전처리, BCE, 세 가지 갱신 규칙 (직접 구현)
│   ├── check.py         # 구현 검증 (터미널 출력용)
│   ├── benchmark.py     # 네 기준의 측정
│   ├── analyze.py       # CSV 집계
│   ├── figures.py       # 흑백 그래프
│   ├── summary.py       # 요약표 출력
│   ├── extra_lr.py      # 보충 실험: Batch GD를 학습률 1/L로
│   └── capture.py       # 터미널 출력을 이미지로 렌더링
├── tests/
│   └── test_optim.py    # unittest
└── results/             # 보고서에 사용한 원자료 · 집계 · 그래프
```

## 입력 데이터

실험 데이터는 `src/optim.py`의 `make_data()`가 시드 20261018로 매번 같은 값을 생성하므로 별도 데이터 파일이 없습니다.
표준정규 특성 100개 중 앞 10개만 라벨에 영향을 주고(참 계수 길이 2.5, 절편 0.15), sigmoid 확률로 Bernoulli 라벨을 뽑습니다.
훈련 50,000개와 테스트 2,000개를 만들고, 조건마다 앞 N개 행과 앞 d개 특성을 잘라 씁니다.

## 코드 출처

모든 코드는 이 프로젝트에서 작성했으며 외부 코드를 복사하지 않았습니다.
라이브러리는 NumPy(행렬곱·난수·`logaddexp`·고윳값), pandas(집계), matplotlib(그래프), Pillow(캡처 렌더링),
Python 표준 `tracemalloc`·`time.perf_counter`·`unittest`를 사용했습니다.
데이터 생성기와 세 가지 갱신 규칙은 직접 구현했습니다. AI 사용 내역은 보고서 8.3절에 있습니다.

`src`의 버블 정렬 예제와 C 테스트는 template에서 온 것이라 이 프로젝트에 맞게 지웠습니다.
