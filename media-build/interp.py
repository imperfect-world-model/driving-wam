"""Display-only frame interpolation between consecutive horizons (0.5 s apart).

Bidirectional DIS optical flow (OpenCV), backward-warps both endpoint frames to the
intermediate time and blends them with occlusion-aware weights. Applied identically to
prediction and ground truth. Interpolated frames are NOT model outputs.

Writes interp/c{scene}_{kind}_{idx:03d}.png with N_SUB frames per 0.5 s gap.
"""
import os, sys
import cv2, numpy as np

N_SUB = int(os.environ.get("N_SUB", 15))   # 15 -> 30 fps when each gap lasts 0.5 s
os.makedirs("interp", exist_ok=True)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

def flow(a, b):
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    return dis.calc(ga, gb, None)

def warp(img, f):
    h, w = f.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def interpolate(a, b, t):
    fab, fba = flow(a, b), flow(b, a)
    # linear-motion approximation of flows from the intermediate frame
    ft0, ft1 = t * fba, (1 - t) * fab
    wa, wb = warp(a, ft0), warp(b, ft1)
    # forward-backward consistency as a soft occlusion cue
    ca = np.exp(-np.linalg.norm(fab + warp(fba, fab), axis=2) / 4.0)
    cb = np.exp(-np.linalg.norm(fba + warp(fab, fba), axis=2) / 4.0)
    ca, cb = warp(ca, ft0), warp(cb, ft1)
    wa_w, wb_w = (1 - t) * ca + 1e-3, t * cb + 1e-3
    out = (wa * wa_w[..., None] + wb * wb_w[..., None]) / (wa_w + wb_w)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

def run(scene, kind):
    fr = [cv2.imread(f"sr/c{scene:02d}_h{h}_{kind}.png") for h in range(6)]
    idx = 0
    for h in range(5):
        for k in range(N_SUB):
            t = k / N_SUB
            im = fr[h] if k == 0 else interpolate(fr[h], fr[h + 1], t)
            cv2.imwrite(f"interp/c{scene:02d}_{kind}_{idx:03d}.png", im); idx += 1
    cv2.imwrite(f"interp/c{scene:02d}_{kind}_{idx:03d}.png", fr[5])

if __name__ == "__main__":
    scenes = [int(x) for x in sys.argv[1:]] or range(16)
    for s in scenes:
        for kind in ("pred", "gt"):
            run(s, kind)
        print("scene", s, flush=True)
