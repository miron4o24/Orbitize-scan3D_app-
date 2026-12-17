"""Проба на TripoSG (VAST, MIT) на процесора на сървъра: колко време и памет иска моделът от една снимка, преди да замени
TripoSR като безплатния модел без ограничение (scripts/triposg-test.ps1 го пуска).
python triposg_test.py <code dir> <weights dir> <photo.jpg> <out.ply> [steps] [res] [bf16|int8]
int8 transformer weights with fp32 activations (fast on AVX2/AVX-512 VNNI, ~1.5 GB), own geometry extraction (dense
coarse grid, then fine only near the surface, skimage marching cubes) instead of TripoSG's CUDA-only one (diso).
The sampled latents are saved next to the output, so a second run only decodes."""
import os
import sys
import time
import types
import warnings

import numpy as np
import torch
from PIL import Image

code, weights, sent, out = sys.argv[1:5]  # sent: the photo
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 30
res = int(sys.argv[6]) if len(sys.argv) > 6 else 256
precision = sys.argv[7] if len(sys.argv) > 7 else "bf16"  # int8: 2x faster, but the shape fell apart (17.12.2026)
sys.path.insert(0, code)
d = types.ModuleType("diso")
d.DiffDMC = object
sys.modules["diso"] = d  # CUDA-only, not used here
from triposg.pipelines.pipeline_triposg import TripoSGPipeline, retrieve_timesteps  # noqa: E402

warnings.simplefilter("ignore", DeprecationWarning)
import torch.ao.nn.quantized.dynamic as QD  # noqa: E402
from torch.ao.quantization import per_channel_dynamic_qconfig  # noqa: E402


def peak_mb() -> int:
    """Най-много заетата памет на процеса (MB), на Windows и Linux."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]  # fmt: skip

        c = Counters()
        c.cb = ctypes.sizeof(c)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize // 2**20


def to_int8(parent):
    """Each Linear in turn, so fp32 copies of all the 1.4B weights never exist at once."""
    for name, child in parent.named_children():
        if isinstance(child, torch.nn.Linear):
            child = child.float()
            child.qconfig = per_channel_dynamic_qconfig
            setattr(parent, name, QD.Linear.from_float(child))
        else:
            to_int8(child)


t0 = time.time()
pipe = TripoSGPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16)  # fp32 would be ~8 GB
pipe.vae.to(torch.float32)
pipe.image_encoder_dinov2.to(torch.float32)
if precision == "int8":
    to_int8(pipe.transformer)
    pipe.transformer.float()
work = torch.bfloat16 if precision == "bf16" else torch.float32
print("loaded", round(time.time() - t0), "s, maxrss",
      peak_mb(), "MB", flush=True)

# The cutout on white in a square with 10% padding, as TripoSG's prepare_image does.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # backend: app.photo3d
from pathlib import Path  # noqa: E402

from app import photo3d as PH  # noqa: E402

photo, mask, _ = PH.cutout(Path(sent))
if mask is None:
    sys.exit("No object found in the photo.")
im = PH.framed(photo, mask)
a = np.asarray(im)[:, :, 3]
ys, xs = np.nonzero(a > 127)
x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
side = int(max(x1 - x0, y1 - y0) / 0.8)
cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
sq = Image.new("RGBA", (side, side), (255, 255, 255, 255))
sq.alpha_composite(im, (side // 2 - cx, side // 2 - cy))
img = sq.convert("RGB")
img.save(out + ".input.png")


@torch.no_grad()
def sample() -> torch.Tensor:
    t = time.time()
    emb, neg = pipe.encode_image(img, "cpu", 1)
    cond = torch.cat([neg, emb]).to(work)
    print("encoded", round(time.time() - t), "s", flush=True)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, "cpu", None)
    g = torch.Generator().manual_seed(42)
    lat = pipe.prepare_latents(1, 2048, pipe.transformer.config.in_channels, torch.float32, "cpu", g, None)
    for i, ts in enumerate(timesteps):
        n = pipe.transformer(torch.cat([lat] * 2).to(work), ts.expand(2), encoder_hidden_states=cond, return_dict=False)[0]
        nu, ni = n.float().chunk(2)
        lat = pipe.scheduler.step(nu + 7.0 * (ni - nu), ts, lat, return_dict=False)[0]
        print("step", i, round(time.time() - t), "s", flush=True)
    print("shape", round(time.time() - t), "s", flush=True)
    return lat


@torch.no_grad()
def decode(lat: torch.Tensor):
    from scipy import ndimage
    from skimage import measure
    import trimesh

    t = time.time()

    def sdf(p):
        return torch.cat([pipe.vae.decode(lat, sampled_points=c[None]).sample[0, :, 0] for c in torch.split(p, 100_000)])

    B = 1.005
    coarse = res // 4
    g1 = torch.linspace(-B, B, coarse + 1)
    P = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
    v1 = sdf(P).reshape(coarse + 1, coarse + 1, coarse + 1).numpy()
    print("coarse", coarse, round(time.time() - t), "s, inside share", round(float((v1 > 0).mean()), 3), flush=True)
    share = float((v1 > 0).mean())
    if not 0.0005 < share < 0.9:
        sys.exit(f"BrokenShapeError: the whole space is {'inside' if share >= 0.9 else 'outside'} the object")
    # Fine grid only where the coarse sign changes nearby.
    inside = v1 > 0
    edge = inside != ndimage.binary_erosion(inside)
    edge |= ~inside & ndimage.binary_dilation(inside)
    near = ndimage.binary_dilation(edge, iterations=1)
    k = res // coarse
    up = np.repeat(np.repeat(np.repeat(near, k, 0), k, 1), k, 2)[: res + 1, : res + 1, : res + 1]
    idx = np.argwhere(up)
    g2 = np.linspace(-B, B, res + 1, dtype=np.float32)
    fine = ndimage.zoom(np.where(inside, 10.0, -10.0).astype(np.float32), (res + 1) / (coarse + 1), order=0)
    fine = fine[: res + 1, : res + 1, : res + 1]
    fine[tuple(idx.T)] = sdf(torch.from_numpy(g2[idx])).numpy()
    print("fine", len(idx), "points", round(time.time() - t), "s", flush=True)
    verts, faces, _, _ = measure.marching_cubes(fine, 0.0)
    verts = verts / res * 2 * B - B
    m = trimesh.Trimesh(verts, faces)
    trimesh.repair.fix_normals(m)
    m.export(out)
    print("mesh", len(m.faces), "faces, watertight", m.is_watertight, "total", round(time.time() - t0), "s, maxrss",
          peak_mb(), "MB", flush=True)


saved = out + ".lat.pt"
if os.path.exists(saved):
    latents = torch.load(saved)
    print("latents from", saved, flush=True)
else:
    latents = sample()
    torch.save(latents, saved)
decode(latents)
