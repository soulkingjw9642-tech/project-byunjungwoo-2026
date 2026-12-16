"""results/console.txt(터미널 출력)를 흑백 이미지 results/fig6_console.png로 렌더링한다.
사용: python3 src/capture.py [results]"""
import glob, os, sys
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1] if len(sys.argv) > 1 else "results"
lines = open(os.path.join(out, "console.txt"), encoding="utf-8").read().rstrip().split("\n")
font = None
for path in glob.glob("/usr/share/fonts/**/NotoSansCJK-Regular.ttc", recursive=True):
    for idx in range(10):          # .ttc 안에서 고정폭(Mono) 한국어 지원 서체를 찾는다
        f = ImageFont.truetype(path, 26, index=idx)
        if "Mono" in f.getname()[0]:
            font = f; break
    if font: break
font = font or ImageFont.load_default()
lh = 38
W = int(max(font.getlength(l) for l in lines)) + 60
im = Image.new("RGB", (W, lh * len(lines) + 50), "white")
d = ImageDraw.Draw(im)
for i, l in enumerate(lines):
    d.text((30, 25 + i * lh), l, font=font, fill="black")
im.save(os.path.join(out, "fig6_console.png"))
print("saved", os.path.join(out, "fig6_console.png"))
