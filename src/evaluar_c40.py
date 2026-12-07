"""Fase 2b: evalúa en C40 los modelos ya entrenados (sin reentrenar).

Entradas (en /kaggle/input o cualquier raíz):
  - salida de la fase 1 (manifest.json): lista de videos de test, grupos de identidad;
  - salidas de la fase 2 (salida/checkpoints/<experimento>_s<semilla>_best.npz + _meta.json);
  - videos C40 en estructura simple (real/ + fake/, mismos nombres que C23) u oficial de FF++.
Salida: scores_<experimento>_s<semilla>_c40.csv con las mismas columnas que la fase 2,
condición "c40", para que la fase 3 los junte con los demás.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

import backend as bk
from augment import QUALITY_LEVELS, RobustNormalizer
from data import VideoItem, build_face_cache_dir, detect_layout, list_videos, list_videos_ffpp, load_face_cache_dir
from experimento import EXPERIMENTS, make_model, set_seeds

CKPT_RE = re.compile(r"^(?P<exp>.+)_s(?P<seed>\d+)_best\.npz$")


def find_c40_root(search_roots: Sequence[str], exclude: Sequence[str] = ()) -> Optional[str]:
    """Primera carpeta con real/+fake/ o con .../c40/videos que no sea una de `exclude`."""
    for root in search_roots:
        for cur, dirs, _ in os.walk(root):
            if any(os.path.abspath(cur).startswith(os.path.abspath(e)) for e in exclude):
                dirs[:] = []
                continue
            if ("real" in dirs and "fake" in dirs) or \
                    ("original_sequences" in dirs and "manipulated_sequences" in dirs):
                return cur
    return None


def list_c40(root: str) -> List[VideoItem]:
    return list_videos_ffpp(root, "c40") if detect_layout(root) == "ffpp" else list_videos(root)


def test_videos_c40(manifest: Dict, c40_root: str) -> List[VideoItem]:
    """Videos C40 de los mismos videos de test de C23, con el mismo grupo de identidad."""
    test = {v["video_id"]: v for v in manifest["videos_c23"] if v["split"] == "test"}
    found = {v.video_id: v for v in list_c40(c40_root)}
    missing = sorted(set(test) - set(found))
    if missing:
        print(f"AVISO: faltan {len(missing)}/{len(test)} videos de test en C40: {missing[:10]}")
    out = []
    for vid in sorted(set(test) & set(found)):
        v = found[vid]
        assert v.label == test[vid]["label"], f"{vid}: etiqueta C40 distinta de C23"
        v.split, v.group = "test", int(test[vid]["group"])
        out.append(v)
    assert out, "Ningún video de test encontrado en C40"
    return out


def predict_checkpoint(ckpt: str, cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Carga un checkpoint de la fase 2 y devuelve P(fake) por video en la caché C40."""
    from trainer import Experiment, TrainConfig, set_state

    m = CKPT_RE.match(os.path.basename(ckpt))
    assert m, f"Nombre de checkpoint inesperado: {ckpt}"
    exp_name, seed = m["exp"], int(m["seed"])
    meta = json.load(open(ckpt.replace("_best.npz", "_meta.json")))
    cfg = TrainConfig(**meta["config"])
    branches = EXPERIMENTS[exp_name][0]
    set_seeds(seed)
    model = make_model(branches, pretrained=False, weights_path=None, lr_mult=1.0, seed=seed)
    z = np.load(ckpt)
    set_state(model, [z[f"arr_{i}"] for i in range(len(z.files))])
    vids = np.unique(cache["frame_video"])
    exp = Experiment(f"{exp_name}_s{seed}", model, cfg, cache, {"test": vids},
                     RobustNormalizer.from_dict(meta["face_norm"]), RobustNormalizer.from_dict(meta["diff_norm"]),
                     None, QUALITY_LEVELS, "")
    v, y, s = exp.predict_on(cache)
    assert len(v) == len(y) == len(s), "Dimensiones de la predicción inconsistentes"
    return {"experimento": exp_name, "semilla": seed, "vids": v, "y": y, "s": s}


def evaluar_c40(input_root: str, out_dir: str, n_grid: int = 16, budget: int = 16, workers: int = 4) -> List[str]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    mans = sorted(glob.glob(os.path.join(input_root, "**", "manifest.json"), recursive=True))
    assert mans, "Falta la salida de la fase 1 (manifest.json)"
    prep_dir = os.path.dirname(mans[0])
    manifest = json.load(open(prep_dir + "/manifest.json"))
    ckpts = sorted(glob.glob(os.path.join(input_root, "**", "checkpoints", "*_best.npz"), recursive=True))
    assert ckpts, "Faltan los checkpoints de la fase 2 (salida/checkpoints/*_best.npz)"
    c40_root = find_c40_root([input_root], exclude=[prep_dir])
    assert c40_root, "No se encontró la carpeta con los videos C40 (real/+fake/ o estructura oficial)"
    print(f"Fase 1: {prep_dir}\nC40: {c40_root}\nCheckpoints: {len(ckpts)}")

    videos = test_videos_c40(manifest, c40_root)
    n_r = sum(v.label == 0 for v in videos)
    print(f"Test C40: {len(videos)} videos ({n_r} reales, {len(videos) - n_r} falsos)")
    cache_dir = os.path.join(out_dir, "cache_c40_test")
    build_face_cache_dir(videos, cache_dir, n_grid, [budget] * len(videos), workers)
    cache = load_face_cache_dir(cache_dir)
    no_face = int((cache["n_detect"] == 0).sum())
    print(f"Rostros C40: {cache['faces'].shape} | videos sin rostro: {no_face}")

    import pandas as pd
    from sklearn.metrics import roc_auc_score
    paths = []
    for ck in ckpts:
        r = predict_checkpoint(ck, cache)
        rows = [{"experimento": r["experimento"], "semilla": r["semilla"], "condicion": "c40",
                 "video_id": videos[int(i)].video_id, "metodo": videos[int(i)].method,
                 "grupo": videos[int(i)].group, "etiqueta": int(videos[int(i)].label), "score": float(s)}
                for i, s in zip(r["vids"], r["s"])]
        df = pd.DataFrame(rows)
        assert (df["etiqueta"].values == r["y"]).all(), "Etiquetas de la caché y de la lista no coinciden"
        p = os.path.join(out_dir, f"scores_{r['experimento']}_s{r['semilla']}_c40.csv")
        df.to_csv(p, index=False)
        paths.append(p)
        auc = roc_auc_score(df["etiqueta"], df["score"]) if df["etiqueta"].nunique() == 2 else float("nan")
        print(f"  {r['experimento']:26s} s{r['semilla']:<4d} AUC C40 = {auc:.3f} ({len(df)} videos)")
    print(f"Fase 2b completa en {(time.time() - t0) / 60:.1f} min")
    return paths
