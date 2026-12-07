"""Prepara la carpeta C40 (real/ + fake/, mismos nombres que la carpeta C23) para subirla a Kaggle.

Modo "oficial": copia los .mp4 C40 descargados con el script oficial de FF++
    (original_sequences/youtube/c40/videos/000.mp4, manipulated_sequences/<Método>/c40/videos/000_003.mp4)
    y los renombra como en la carpeta C23 (real/000.mp4, fake/Deepfakes_000_003.mp4).
Modo "simulado": recomprime cada video C23 con H.264 CRF 40 (ffmpeg). Es doble compresión:
    en la tesis debe llamarse "c40 simulado", no c40 oficial.

Uso:
    python3 preparar_c40.py --c23 code/dataset --salida dataset_c40 --modo oficial --ffpp RUTA_FFPP
    python3 preparar_c40.py --c23 code/dataset --salida dataset_c40_simulado --modo simulado
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from typing import List, Tuple


def c23_names(c23: str) -> List[Tuple[str, str]]:
    """(subcarpeta, nombre) de cada video de la carpeta C23."""
    out = []
    for sub in ("real", "fake"):
        for f in sorted(os.listdir(os.path.join(c23, sub))):
            if f.lower().endswith(".mp4"):
                out.append((sub, f))
    return out


def official_path(ffpp: str, sub: str, name: str) -> str:
    stem = os.path.splitext(name)[0]
    if sub == "real":
        return os.path.join(ffpp, "original_sequences", "youtube", "c40", "videos", f"{stem}.mp4")
    method, rest = stem.split("_", 1)  # Deepfakes_000_003 -> Deepfakes, 000_003
    return os.path.join(ffpp, "manipulated_sequences", method, "c40", "videos", f"{rest}.mp4")


def recompress(src: str, dst: str, crf: int = 40) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-an", dst]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c23", required=True, help="carpeta C23 con real/ y fake/")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--modo", choices=("oficial", "simulado"), required=True)
    ap.add_argument("--ffpp", help="raíz de la descarga oficial de FF++ (modo oficial)")
    a = ap.parse_args()
    assert a.modo == "simulado" or a.ffpp, "El modo oficial necesita --ffpp"
    names = c23_names(a.c23)
    faltan = []
    for sub, name in names:
        os.makedirs(os.path.join(a.salida, sub), exist_ok=True)
        dst = os.path.join(a.salida, sub, name)
        if a.modo == "oficial":
            src = official_path(a.ffpp, sub, name)
            if not os.path.exists(src):
                faltan.append(src)
                continue
            shutil.copy2(src, dst)
        else:
            recompress(os.path.join(a.c23, sub, name), dst)
    print(f"{len(names) - len(faltan)}/{len(names)} videos en {a.salida}")
    if faltan:
        print(f"Faltan {len(faltan)} videos C40, por ejemplo: {faltan[:5]}")


if __name__ == "__main__":
    main()
