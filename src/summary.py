"""results/summary.json을 터미널 표로 출력 (python summary.py results)"""
import json, sys
S = json.load(open(f"{sys.argv[1] if len(sys.argv) > 1 else 'results'}/summary.json"))
print("[대표 조건 N=5000, d=20, eta=0.01, 12 epoch, 5회 평균]")
print(f"{'method':<10}{'updates':>9}{'time_ms':>10}{'test_BCE':>10}{'acc%':>8}{'target_ms':>11}{'50ms_BCE':>10}")
for m, v in S["fixed"].items():
    t = S["target"][m]["t"]; b = S["budget"][m]["tr"]
    print(f"{m:<10}{v['updates']:>9}{v['t']:>10.2f}{v['bce']:>10.4f}{v['acc']:>8.2f}"
          f"{(f'{t:.2f}' if t else '-'):>11}{b:>10.4f}")
