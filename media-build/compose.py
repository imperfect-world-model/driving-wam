"""Compose GlimpseWAM showcase videos from the upscaled prediction / ground-truth frames.

Outputs (in ../static/video/):
  showcase.mp4   1920x1080, intro + all scenes, prediction vs ground truth with horizon timeline
  grid.mp4       1920x768 looping grid of 8 predictions, all at the same horizon
Both rows are upscaled identically (Real-ESRGAN), which the video states on screen.
"""
import os, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FPS = 30
W, H = 1920, 1080
BG = (14, 15, 17)
FG = (236, 236, 232)
MUTED = (140, 144, 150)
AMBER = (226, 184, 102)
GREEN = (127, 194, 155)
HORIZONS = ["+0.5 s", "+1.0 s", "+1.5 s", "+2.0 s", "+2.5 s", "+3.0 s"]
NOTO = "/usr/share/fonts/truetype/noto/"
def font(size, bold=False):
    return ImageFont.truetype(NOTO + ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"), size)

OUT = os.path.abspath("../static/video"); os.makedirs(OUT, exist_ok=True)
SCENES = list(range(16))

def rounded(img, r):
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, img.size[0] - 1, img.size[1] - 1), r, fill=255)
    out = Image.new("RGBA", img.size); out.paste(img, (0, 0), m); return out

def load(scene, h, kind, size):
    return rounded(Image.open(f"sr/c{scene:02d}_h{h}_{kind}.png").convert("RGB").resize(size, Image.LANCZOS), 16)

class Writer:
    def __init__(self, path, w, h):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    def put(self, im, n=1):
        b = np.asarray(im.convert("RGB")).tobytes()
        for _ in range(n): self.p.stdin.write(b)
    def close(self): self.p.stdin.close(); self.p.wait()

def blend(a, b, t): return Image.blend(a.convert("RGB"), b.convert("RGB"), t)

# ---------------------------------------------------------------- showcase layout
PW, PH = 1100, 440                     # panel size (2.5:1 like the 640x256 source)
PX = (W - PW) // 2
PY1, PY2 = 116, 116 + PH + 22

def frame(scene, h):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    # header
    d.text((PX, 46), "GlimpseWAM", font=font(30, True), fill=FG)
    d.text((PX + d.textlength("GlimpseWAM", font=font(30, True)) + 26, 52), "future frame prediction", font=font(24), fill=MUTED)
    d.text((PX + PW, 52), f"Scene {SCENES.index(scene) + 1:02d} / {len(SCENES)}", font=font(24), fill=MUTED, anchor="ra")
    # panels
    im.paste(pred := load(scene, h, "pred", (PW, PH)), (PX, PY1), pred)
    im.paste(gt := load(scene, h, "gt", (PW, PH)), (PX, PY2), gt)
    # left labels
    for y, label, col in [(PY1, "Predicted", AMBER), (PY2, "Ground truth", GREEN)]:
        cx = PX // 2; cy = y + PH // 2
        d.rounded_rectangle((cx - 120, cy - 26, cx + 120, cy + 26), 26, outline=col, width=2)
        d.text((cx, cy), label, font=font(26, True), fill=col, anchor="mm")
    # right: big horizon readout + vertical timeline
    rx = PX + PW + (W - PX - PW) // 2
    d.text((rx, PY1 + 70), "horizon", font=font(22), fill=MUTED, anchor="mm")
    d.text((rx, PY1 + 130), HORIZONS[h], font=font(64, True), fill=AMBER, anchor="mm")
    top, step = PY1 + 230, 104
    d.line((rx, top, rx, top + step * 5), fill=(60, 63, 68), width=3)
    d.line((rx, top, rx, top + step * h), fill=AMBER, width=3)
    for k in range(6):
        y = top + step * k
        on = k <= h
        r = 11 if k == h else 7
        d.ellipse((rx - r, y - r, rx + r, y + r), fill=AMBER if on else (60, 63, 68))
        d.text((rx + 26, y), HORIZONS[k], font=font(20, k == h), fill=FG if k == h else MUTED, anchor="lm")
    # footer
    d.text((W // 2, H - 30), "No future frames are given to the model. Both rows upscaled 2x with Real-ESRGAN for display.",
           font=font(19), fill=MUTED, anchor="mm")
    return im

def title_card():
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((W // 2, H // 2 - 60), "GlimpseWAM", font=font(104, True), fill=FG, anchor="mm")
    d.text((W // 2, H // 2 + 40), "Scaling up future frame prediction in self-driving pre-training",
           font=font(34), fill=MUTED, anchor="mm")
    d.line((W // 2 - 70, H // 2 + 100, W // 2 + 70, H // 2 + 100), fill=AMBER, width=4)
    d.text((W // 2, H // 2 + 150), "Predicting the front camera 0.5 to 3 seconds ahead", font=font(28), fill=FG, anchor="mm")
    return im

def showcase():
    w = Writer(f"{OUT}/showcase.mp4", W, H)
    black = Image.new("RGB", (W, H), BG)
    t = title_card()
    for i in range(15): w.put(blend(black, t, i / 14))
    w.put(t, int(2.4 * FPS))
    for i in range(12): w.put(blend(t, black, i / 11))
    HOLD, XF = int(0.75 * FPS), 6
    for s in SCENES:
        frames = [frame(s, h) for h in range(6)]
        for i in range(9): w.put(blend(black, frames[0], i / 8))
        for h in range(6):
            w.put(frames[h], HOLD)
            if h < 5:
                for i in range(1, XF + 1): w.put(blend(frames[h], frames[h + 1], i / (XF + 1)))
        w.put(frames[5], int(0.5 * FPS))
        for i in range(9): w.put(blend(frames[5], black, i / 8))
    for i in range(15): w.put(blend(black, t, i / 14))
    w.put(t, int(2 * FPS))
    w.close()

# ---------------------------------------------------------------- grid loop (for the page hero)
GRID = [0, 1, 3, 5, 7, 8, 11, 13]
GW, GH = 1920, 912
TW, TH = 460, 184

def grid_frame(h):
    im = Image.new("RGB", (GW, GH), BG); d = ImageDraw.Draw(im)
    gx, gy = (GW - (4 * TW + 3 * 16)) // 2, 70
    for n, s in enumerate(GRID):
        r, c = divmod(n, 4)
        x, y = gx + c * (TW + 16), gy + r * (2 * TH + 8 + 44)
        p = load(s, h, "pred", (TW, TH)); g = load(s, h, "gt", (TW, TH))
        im.paste(p, (x, y), p); im.paste(g, (x, y + TH + 8), g)
    d.text((gx, 24), "Predicted (top)  vs  ground truth (bottom)", font=font(24, True), fill=FG)
    d.text((gx + 4 * TW + 48, 24), f"horizon {HORIZONS[h]}", font=font(24, True), fill=AMBER, anchor="ra")
    d.text((GW // 2, GH - 24), "Both rows upscaled 2x with Real-ESRGAN for display.", font=font(17), fill=MUTED, anchor="mm")
    return im

def grid():
    w = Writer(f"{OUT}/grid.mp4", GW, GH)
    fr = [grid_frame(h) for h in range(6)]
    for h in range(6):
        w.put(fr[h], int(0.9 * FPS))
        nxt = fr[(h + 1) % 6]
        for i in range(1, 7): w.put(blend(fr[h], nxt, i / 7))
    w.close()

if __name__ == "__main__":
    frame(SCENES[0], 3).save(f"{OUT}/still_showcase.png")
    grid_frame(3).save(f"{OUT}/still_grid.png")
    import sys
    if "--stills" not in sys.argv:
        showcase(); grid()
