"""AI дълбочина от много кадри наведнъж (Depth Anything 3 Base, Apache 2.0, на процесора): мрежата вижда до GROUP
кадъра заедно с известните им камери, вместо всеки кадър поотделно (Depth Anything V2, app/depth.py). Формата ѝ по
гладки едноцветни части е вярна там, където OpenMVS съвпада погрешно (шапката на фигурка: 0,4% от размера грешка
срещу 2%), затова app/fuse.py проверява измереното по нея (PRIOR_NEAR). Дребния детайл го дава OpenMVS.

Мрежата знае за камерата само посоката, мястото и ъгъла ѝ на виждане: смята, че гледа в средата на изображението.
Затова всеки кадър се преснима от въртяна камера, насочена в средата на предмета, а не се изрязва.

Кодът и теглата са в tools/da3 (scripts/models.ps1); без тях app/depth.py остава на Depth Anything V2."""

import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

DIR = Path(os.environ.get("DA3_DIR") or Path(__file__).resolve().parent.parent / "tools" / "da3")
CODE, CONFIG, WEIGHTS = DIR / "src", DIR / "model" / "config.json", DIR / "model" / "model.safetensors"
GROUP = 17  # кадъра наведнъж: 46 s и 3 GB на сървъра; времето расте с квадрата им
HEAD = 1  # толкова кадъра наведнъж минават през последната част на мрежата: резултатът е същият, а при 8 иска 4,5 GB
FEWEST = 5  # при недостиг на памет - наполовина, но поне толкова: пак по-точно от кадър по кадър
SIDE = 504  # страната на преснимания кадър (кратно на 14); на толкова е обучена
FILL = 0.88  # дял от нея, запълнен от предмета
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def ready() -> bool:
    return CONFIG.exists() and WEIGHTS.exists() and (CODE / "depth_anything_3" / "model" / "da3.py").exists()


def groups(n: int, most: int = GROUP) -> list[np.ndarray]:
    """Кадрите на групи до most, през равно: всяка група обикаля целия предмет."""
    parts = max(1, -(-n // most))
    return [np.arange(k, n, parts) for k in range(parts)]


def aimed(K: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """Камера на същото място, насочена в средата на кутията (x0, y0, x1, y1) на предмета: (T, Kv), където T върти от
    координатите на кадъра в нейните, а Kv е матрицата ѝ за SIDE x SIDE. K: 3x3 на кадъра, центърът на пиксел е на
    +0,5."""
    x0, y0, x1, y1 = box
    back = np.linalg.inv(K)
    z = back @ [(x0 + x1) / 2, (y0 + y1) / 2, 1.0]
    z /= np.linalg.norm(z)
    y = np.array([0, 1.0, 0]) - z * z[1]
    y /= np.linalg.norm(y)
    T = np.stack([np.cross(y, z), y, z])
    corners = np.array([[x, y_, 1.0] for x in (x0, x1) for y_ in (y0, y1)]) @ (T @ back).T
    half = np.abs(corners[:, :2] / corners[:, 2:]).max() / FILL
    f = SIDE / 2 / half
    return T, np.array([[f, 0, SIDE / 2], [0, f, SIDE / 2], [0, 0, 1]])


def shot(image: np.ndarray, K: np.ndarray, T: np.ndarray, Kv: np.ndarray) -> np.ndarray:
    """Кадърът (h, w, 3), 0-255, видян от насочената камера: (SIDE, SIDE, 3), 0-1. По 2x2 проби на пиксел."""
    from scipy import ndimage

    g = (np.arange(SIDE * 2) + 0.5) / 2
    u, v = np.meshgrid(g, g)
    p = np.stack([u, v, np.ones_like(u)], -1) @ (K @ T.T @ np.linalg.inv(Kv)).T
    at = [p[..., 1] / p[..., 2] - 0.5, p[..., 0] / p[..., 2] - 0.5]
    out = np.stack([ndimage.map_coordinates(image[..., c].astype(np.float32), at, order=1, mode="nearest")
                    for c in range(3)], -1)  # fmt: skip
    return out.reshape(SIDE, 2, SIDE, 2, 3).mean((1, 3)) / 255


def back_in_frame(depth: np.ndarray, K: np.ndarray, T: np.ndarray, Kv: np.ndarray, box) -> np.ndarray:
    """Дълбочината на насочената камера като обратна дълбочина на пикселите от кутията на самия кадър."""
    from scipy import ndimage

    x0, y0, x1, y1 = box
    u, v = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    ray = np.stack([u, v, np.ones_like(u)], -1) @ (T @ np.linalg.inv(K)).T
    p = ray @ Kv.T
    at = [p[..., 1] / p[..., 2] - 0.5, p[..., 0] / p[..., 2] - 0.5]
    inv = ndimage.map_coordinates(1 / np.maximum(depth, 1e-6), at, order=1, mode="nearest")
    # точката е на z по лъча на кадъра и на z * ray_z по оста на насочената камера
    return (inv * ray[..., 2]).astype(np.float32)


def relative(R: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Камерите (n, 4, 4) спрямо първата, с медианно разстояние 1 до нея, както при обучението."""
    E = np.tile(np.eye(4), (len(R), 1, 1))
    E[:, :3, :3] = R
    E[:, :3, 3] = -np.einsum("nij,nj->ni", R, C)
    E = E @ np.linalg.inv(E[0])
    far = np.linalg.norm(np.linalg.inv(E)[:, :3, 3], axis=1)
    E[:, :3, 3] /= max(float(np.median(far)), 1e-9)
    return E


def weights(path: Path):
    """Теглата от файл safetensors едно по едно: (име, масив). Без самия пакет: той отваря целия файл наведнъж, а
    Windows го брои към паметта на процеса и големият модел не се побираше."""
    kinds = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    with open(path, "rb") as f:
        start = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(start))
        for name, a in head.items():
            if name == "__metadata__":
                continue
            f.seek(8 + start + a["data_offsets"][0])
            yield name, np.fromfile(f, kinds[a["dtype"]], int(np.prod(a["shape"]))).reshape(a["shape"])


def network():
    """Мрежата направо, без api.py на Depth Anything 3 (той иска open3d, pycolmap, xformers и още 20 пакета)."""
    sys.path.insert(0, str(CODE))
    sys.path.append(str(DIR / "libs"))  # addict
    import torch
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf

    net = create_object(OmegaConf.create(json.loads(CONFIG.read_text())["config"]))
    into, read, wrong = net.state_dict(), set(), []
    for name, w in weights(WEIGHTS):
        name = name.removeprefix("model.")
        if name in into and tuple(into[name].shape) == w.shape:
            into[name].copy_(torch.from_numpy(w))
            read.add(name)
        else:
            wrong.append(name)
    # Само изходите за лъчи на междинните нива липсват в теглата; те не се ползват.
    wrong += [k for k in into if k not in read and "output_conv2_aux" not in k]
    if wrong:
        raise ValueError(f"Depth Anything 3 weights do not fit the code: {wrong[:3]}")
    net.head.forward = partial(net.head.forward, chunk_size=HEAD)
    return net.eval()


def disparities(load, boxes: list, crops: list, R, t, K, most: int = GROUP) -> list[np.ndarray]:
    """Обратната дълбочина (до мащаб) на всеки кадър върху пикселите на crops[i]. load(i): кадърът (h, w, 3).
    boxes: кутията на самия предмет в кадъра (без полето на crops). R, t: свят -> камера; K: (n, 4) fx fy cx cy.
    most: кадрите в група."""
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))  # по една на ядро
    net, out = network(), [None] * len(boxes)
    for group in groups(len(boxes), most):
        shots, Rs, Cs, Ks, cams = [], [], [], [], []
        for i in group:
            k = np.array([[K[i][0], 0, K[i][2]], [0, K[i][1], K[i][3]], [0, 0, 1.0]])
            T, Kv = aimed(k, boxes[i])
            shots.append(((shot(load(i), k, T, Kv) - MEAN) / STD).transpose(2, 0, 1))
            Rs.append(T @ R[i])
            Cs.append(-R[i].T @ t[i])
            Ks.append(Kv)
            cams.append((k, T, Kv))
        with torch.inference_mode():
            x, E, Kt = (torch.from_numpy(np.asarray(a, np.float32))[None]
                        for a in (np.array(shots), relative(np.array(Rs), np.array(Cs)), np.array(Ks)))  # fmt: skip
            depth = net(x, E, Kt, [])["depth"][0].numpy()
        for d, i, cam in zip(depth, group, cams):
            out[i] = back_in_frame(d, *cam, crops[i])
        print(f"depth of {len(group)} frames together", flush=True)
    return out
