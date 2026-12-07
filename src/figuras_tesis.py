"""Figuras de la tesis generadas con las mismas funciones del detector.

Uso: python figuras_tesis.py RAIZ_FFPP RUTA_LANDMARKER CARPETA_SALIDA
"""
from __future__ import annotations

import os
import random
import sys
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

from augment import apply_degradation, downscale_upscale, gaussian_blur, add_gaussian_noise, quantize_uint8  # noqa: E402
from data import FaceAligner, _LE_IN, _LE_OUT, _RE_IN, _RE_OUT, read_frames, sample_frame_indices  # noqa: E402

DPI = 300
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "font.family": "DejaVu Sans"})


def guardar(fig: plt.Figure, ruta: str) -> None:
    fig.savefig(ruta, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("guardado", ruta)


def leer_cuadro(path: str, k: int = 4) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    idx = sample_frame_indices(total, 16)[k]
    (_, frame), = read_frames(path, [idx])
    return frame  # BGR


def a_tensor(face_rgb: np.ndarray) -> np.ndarray:
    """(224,224,3) uint8 -> (1,3,224,224) float32 en [0,1]."""
    x = face_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    return x


def a_imagen(x: np.ndarray) -> np.ndarray:
    assert x.ndim == 4 and x.shape[1] == 3
    return np.clip(x[0].transpose(1, 2, 0), 0, 1)


def ejes_imagen(axs, imgs: List[np.ndarray], titulos: List[str]) -> None:
    for ax, im, t in zip(axs, imgs, titulos):
        ax.imshow(im)
        ax.set_title(t)
        ax.axis("off")


def fig_ffpp(raiz: str, al: FaceAligner, out: str) -> None:
    rutas = [("Original", "original_sequences/youtube/c23/videos/003.mp4"),
             ("Deepfakes", "manipulated_sequences/Deepfakes/c23/videos/003_000.mp4"),
             ("Face2Face", "manipulated_sequences/Face2Face/c23/videos/003_000.mp4"),
             ("FaceSwap", "manipulated_sequences/FaceSwap/c23/videos/003_000.mp4"),
             ("NeuralTextures", "manipulated_sequences/NeuralTextures/c23/videos/003_000.mp4")]
    caras, tit = [], []
    for t, r in rutas:
        cara, _ = al.align(leer_cuadro(os.path.join(raiz, r)))
        assert cara is not None and cara.shape == (224, 224, 3)
        caras.append(cara)
        tit.append(t)
    fig, axs = plt.subplots(1, 5, figsize=(12, 2.8))
    ejes_imagen(axs, caras, tit)
    guardar(fig, os.path.join(out, "fig_ffpp_ejemplos.png"))


def fig_compresion(raiz: str, al: FaceAligner, out: str) -> None:
    caras = []
    for q in ("c23", "c40"):
        cara, _ = al.align(leer_cuadro(os.path.join(raiz, f"original_sequences/youtube/{q}/videos/003.mp4")))
        assert cara is not None
        caras.append(cara)
    y0, y1, x0, x1 = 70, 130, 40, 120  # zona de los ojos
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.33, 1.33]})
    ejes_imagen(axs, [caras[0], caras[1], caras[0][y0:y1, x0:x1], caras[1][y0:y1, x0:x1]],
                ["c23 (compresión ligera)", "c40 (compresión fuerte)", "c23, detalle de los ojos", "c40, detalle de los ojos"])
    for ax in axs[:2]:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=1.2))
    guardar(fig, os.path.join(out, "fig_compresion_c23_c40.png"))


def fig_preparacion(raiz: str, al: FaceAligner, out: str, video: str = "020.mp4", cuadro: int = 365) -> None:
    """Puntos faciales, rotación con recorte y rostro final, en un cuadro con la cabeza inclinada."""
    (_, frame), = read_frames(os.path.join(raiz, "original_sequences/youtube/c23/videos", video), [cuadro])
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pts = al.landmarks(rgb)
    assert pts is not None and pts.shape[1] == 2
    cara, info = al.align(frame)
    assert cara is not None and cara.shape == (224, 224, 3)
    lc = (pts[_LE_IN] + pts[_LE_OUT]) / 2.0
    rc = (pts[_RE_IN] + pts[_RE_OUT]) / 2.0
    c = (lc + rc) / 2.0
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), info["angle"], 1.0)
    rot = cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    xa, ya, xb, yb = info["crop"]
    m = max(xb - xa, yb - ya) * 0.8
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    axs[0].imshow(rgb)
    axs[0].scatter(pts[:, 0], pts[:, 1], s=0.5, c="white")
    axs[0].plot([lc[0], rc[0]], [lc[1], rc[1]], c="red", lw=1.8)
    axs[0].plot([lc[0], rc[0]], [lc[1], lc[1]], c="yellow", lw=1.2, ls="--")
    axs[0].set_title(f"(a) Puntos faciales; θ = {info['angle']:.1f}°")
    axs[1].imshow(rot)
    axs[1].add_patch(plt.Rectangle((xa, ya), xb - xa, yb - ya, fill=False, ec="yellow", lw=1.5))
    axs[1].set_title("(b) Imagen rotada y recorte")
    for ax in axs[:2]:
        ax.set_xlim(c[0] - m, c[0] + m)
        ax.set_ylim(c[1] + m, c[1] - m)
    axs[2].imshow(cara)
    axs[2].axvline(112, c="red", lw=1)
    axs[2].set_title(f"(c) Rostro de 224×224; g = {info['yaw']:.2f}")
    for ax in axs:
        ax.axis("off")
    guardar(fig, os.path.join(out, "fig_preparacion_rostro.png"))


def cara_base(raiz: str, al: FaceAligner) -> np.ndarray:
    cara, _ = al.align(leer_cuadro(os.path.join(raiz, "original_sequences/youtube/c23/videos/003.mp4")))
    assert cara is not None
    return a_tensor(cara)


def fig_residuo(x: np.ndarray, out: str) -> None:
    blur = gaussian_blur(x, 1.0)
    r = x - blur
    assert blur.shape == r.shape == (1, 3, 224, 224)
    gris = np.abs(r[0]).mean(0)
    fig, axs = plt.subplots(1, 3, figsize=(8.5, 3))
    axs[0].imshow(a_imagen(x)); axs[0].set_title("(a) Rostro $I$")
    axs[1].imshow(a_imagen(blur)); axs[1].set_title(r"(b) Desenfocado $G_\sigma * I$")
    axs[2].imshow(gris, cmap="gray", vmin=0, vmax=np.percentile(gris, 99)); axs[2].set_title("(c) Residuo $|R|$")
    for ax in axs:
        ax.axis("off")
    guardar(fig, os.path.join(out, "fig_residuo_textura.png"))


def fig_aumento(x: np.ndarray, out: str) -> None:
    rng = np.random.RandomState(SEED)
    ops: List[Tuple[str, np.ndarray]] = [
        ("Original", x),
        ("Baja resolución (40 %)", quantize_uint8(downscale_upscale(x, 0.40))),
        ("Desenfoque (σ = 1.5)", quantize_uint8(gaussian_blur(x, 1.5))),
        ("Ruido (σ = 10/255)", quantize_uint8(add_gaussian_noise(x, 10 / 255, rng))),
    ]
    m = x.mean(axis=(-2, -1), keepdims=True)
    ops.append(("Brillo y contraste", quantize_uint8((x - m) * 1.15 + m + 0.08)))
    fig, axs = plt.subplots(1, 5, figsize=(12, 2.8))
    ejes_imagen(axs, [a_imagen(o) for _, o in ops], [t for t, _ in ops])
    guardar(fig, os.path.join(out, "fig_aumento_calidad.png"))


def fig_niveles(x: np.ndarray, out: str) -> None:
    from augment import QUALITY_LEVELS
    specs: List[Tuple[str, Dict[str, float]]] = [("Buena", {}), ("Regular", QUALITY_LEVELS["regular"]),
                                                 ("Mala", QUALITY_LEVELS["mala"]), ("Muy mala", QUALITY_LEVELS["muy_mala"]),
                                                 ("JPEG q30", {"jpeg": 30})]
    imgs = [a_imagen(apply_degradation(x.copy(), s, seed=SEED)) for _, s in specs]
    fig, axs = plt.subplots(1, 5, figsize=(12, 2.8))
    ejes_imagen(axs, imgs, [t for t, _ in specs])
    guardar(fig, os.path.join(out, "fig_niveles_evaluacion.png"))


def fig_activaciones(out: str) -> None:
    z = np.linspace(-4, 4, 400)
    gelu = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(z, np.maximum(0, z), label="ReLU", lw=2)
    ax.plot(z, gelu, label="GELU", lw=2, ls="--")
    ax.axhline(0, c="gray", lw=0.6); ax.axvline(0, c="gray", lw=0.6)
    ax.set_xlabel("$z$"); ax.set_ylabel("salida"); ax.legend(); ax.grid(alpha=0.3)
    guardar(fig, os.path.join(out, "fig_activaciones.png"))


def fig_focal(out: str) -> None:
    p = np.linspace(0.01, 1, 400)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for g in (0, 1, 2, 5):
        ax.plot(p, -(1 - p) ** g * np.log(p), lw=2, label=f"γ = {g}" + (" (entropía cruzada)" if g == 0 else "") + (" (esta tesis)" if g == 2 else ""))
    ax.set_xlabel("$p_t$ (probabilidad de la clase correcta)"); ax.set_ylabel("pérdida")
    ax.set_ylim(0, 4); ax.legend(); ax.grid(alpha=0.3)
    guardar(fig, os.path.join(out, "fig_focal_loss.png"))


def fig_coseno(out: str) -> None:
    E, eta0, etamin = 15, 1e-4, 1e-7
    e = np.arange(0, E + 1)
    eta = etamin + 0.5 * (eta0 - etamin) * (1 + np.cos(np.pi * e / E))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(e, eta, "o-", label="MLP, CNN y proyecciones")
    ax.plot(e, eta / 10, "s--", label="Swin-T (10 veces menor)")
    ax.set_xlabel("época $e$"); ax.set_ylabel(r"tasa de aprendizaje $\eta_e$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0)); ax.legend(); ax.grid(alpha=0.3)
    guardar(fig, os.path.join(out, "fig_tasa_coseno.png"))


def main() -> None:
    raiz, landmarker, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    al = FaceAligner(224, task_model_path=landmarker)
    fig_ffpp(raiz, al, out)
    fig_compresion(raiz, al, out)
    fig_preparacion(raiz, al, out)
    x = cara_base(raiz, al)
    fig_residuo(x, out)
    fig_aumento(x, out)
    fig_niveles(x, out)
    al.close()
    fig_activaciones(out)
    fig_focal(out)
    fig_coseno(out)


if __name__ == "__main__":
    main()
