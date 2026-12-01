"""Upscale every extracted frame (prediction AND ground truth alike) 4x with Real-ESRGAN,
then downsample to 2x (1280x512) with Lanczos for a clean display resolution."""
import glob, os, numpy as np, torch
from PIL import Image
from spandrel import ModelLoader
m = ModelLoader().load_from_file("weights/RealESRGAN_x4plus.pth").cuda().eval().half()
for p in sorted(glob.glob("frames/*.png")):
    out = "sr/" + os.path.basename(p)
    if os.path.exists(out): continue
    x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))).permute(2,0,1)[None].half().cuda()/255
    with torch.no_grad(): y = m(x).clamp(0,1)
    im = Image.fromarray((y[0].permute(1,2,0).float().cpu().numpy()*255+.5).astype(np.uint8))
    im.resize((1280,512), Image.LANCZOS).save(out)
print(len(glob.glob("sr/*.png")))
