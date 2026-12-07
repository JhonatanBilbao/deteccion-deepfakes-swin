"""Diagnóstico de señales de asimetría con FF++ completo (sin entrenar redes nuevas).

Pregunta: ¿qué señal de asimetría lateral contiene información que el Swin todavía no tiene?
Para cada señal se entrena una regresión logística (sonda lineal) con rostros de train y se mide
el AUC por video en test c23, test c23 "mala" y test c40 oficial. Si una señal sumada a las
características del Swin (sonda "Swin + señal") supera claramente a "Swin solo", vale la pena
convertirla en una rama del detector.

Señales:
  pixel        mapa |izq. espejo − der.| de píxeles, promediado en bloques 16x16 (294 valores)
  residuo_s1   mapa de residuos con σ = 1 (el de la tesis)
  residuo_s3   mapa de residuos con σ = 3 (textura más gruesa)
  swin         vector global del Swin entrenado (768) — referencia
  swin_asim    asimetría en características: |T(x) − espejo(T(espejo(x)))| del Swin entrenado,
               en la etapa 3 (14x14x384, promediado por columna-par) y la etapa 4 (7x7x768, promedio)
Entradas: salida de la fase 1 (manifest + cachés) y la salida del notebook "solo Swin" (checkpoint).
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import backend as bk
from augment import QUALITY_LEVELS, RobustNormalizer, apply_degradation, bilateral_diff_map
from data import load_face_cache_dir
from experimento import EXPERIMENTS, make_model, set_seeds

SEED = 42
CKPT_RE = re.compile(r"^(?P<exp>.+)_s(?P<seed>\d+)_best\.npz$")


# ── Selección de cuadros ──────────────────────────────────────────────────────
def pick_frames(fvid: np.ndarray, videos: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """Hasta k cuadros por video (ordenados), para limitar el costo."""
    out = []
    for v in videos:
        f = np.flatnonzero(fvid == v)
        if len(f):
            out.append(np.sort(rng.choice(f, size=min(k, len(f)), replace=False)))
    return np.concatenate(out) if out else np.zeros(0, int)


# ── Swin entrenado ───────────────────────────────────────────────────────────
def load_trained_swin(ckpt: str):
    from trainer import set_state

    m = CKPT_RE.match(os.path.basename(ckpt))
    assert m, ckpt
    exp_name, seed = m["exp"], int(m["seed"])
    meta = json.load(open(ckpt.replace("_best.npz", "_meta.json")))
    set_seeds(seed)
    model = make_model(EXPERIMENTS[exp_name][0], pretrained=False, weights_path=None, lr_mult=1.0, seed=seed)
    z = np.load(ckpt)
    set_state(model, [z[f"arr_{i}"] for i in range(len(z.files))])
    model.eval()
    return model.swin, RobustNormalizer.from_dict(meta["face_norm"]), exp_name


def swin_tokens(swin, x) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rostro normalizado (B,3,224,224) -> (global 768, tokens etapa 3 (B,14,14,384), etapa 4 (B,7,7,768))."""
    from swin import PatchMerging

    h = swin.patch_embed(x)
    last_merge = max(i for i, l in enumerate(swin.layers) if isinstance(l, PatchMerging))
    t3 = None
    for i, lyr in enumerate(swin.layers):
        if i == last_merge:
            t3 = h
        h = lyr(h)
    h = swin.norm(h)
    B = h.shape[0]
    g = bk.to_numpy(h.mean(axis=1))
    t3 = bk.to_numpy(t3).reshape(B, 14, 14, -1)
    t4 = bk.to_numpy(h).reshape(B, 7, 7, -1)
    return g, t3, t4


def swin_features(swin, face_norm: RobustNormalizer, faces: np.ndarray, idx: np.ndarray,
                  spec: Optional[Dict], bs: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """(global 768, asimetría de características 384 + 768) por cuadro."""
    G, A = [], []
    for k, s in enumerate(range(0, len(idx), bs)):
        x = bk.asarray(np.asarray(faces[idx[s:s + bs]])).transpose(0, 3, 1, 2) / 255.0
        if spec:
            x = apply_degradation(x, spec, seed=1234 + k)
        xn = face_norm(x)
        g, t3, t4 = swin_tokens(swin, xn)
        _, f3, f4 = swin_tokens(swin, bk.xp.ascontiguousarray(xn[..., ::-1]))  # rostro en espejo
        f3, f4 = f3[:, :, ::-1], f4[:, :, ::-1]  # devolver los tokens a su lado original
        a3 = np.abs(t3 - f3)[:, :, :7].mean(axis=(1, 2))  # mitad izquierda basta (es simétrico)
        a4 = np.abs(t4 - f4)[:, :, :4].mean(axis=(1, 2))
        G.append(g)
        A.append(np.concatenate([a3, a4], axis=1))
        if hasattr(swin, "release"):
            swin.release()
    return np.concatenate(G), np.concatenate(A)


def map_features(faces: np.ndarray, idx: np.ndarray, mode: str, sigma: float, spec: Optional[Dict],
                 bs: int = 64) -> np.ndarray:
    """Mapa de asimetría promediado en bloques de 16x16 (3x14x7 = 294 valores)."""
    P = []
    for k, s in enumerate(range(0, len(idx), bs)):
        x = bk.asarray(np.asarray(faces[idx[s:s + bs]])).transpose(0, 3, 1, 2) / 255.0
        if spec:
            x = apply_degradation(x, spec, seed=1234 + k)
        d = bk.to_numpy(bilateral_diff_map(x, mode, sigma=sigma))
        P.append(d.reshape(d.shape[0], 3, 14, 16, 7, 16).mean(axis=(3, 5)).reshape(d.shape[0], -1))
    return np.concatenate(P)


# ── Sonda lineal ─────────────────────────────────────────────────────────────
def video_scores(frame_p: np.ndarray, fvid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(índices de video, puntuación por video = media de sus cuadros)."""
    vids = np.unique(fvid)
    return vids, np.array([frame_p[fvid == v].mean() for v in vids])


def probe(Xtr: np.ndarray, ytr: np.ndarray, tests: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]):
    from sklearn.linear_model import LogisticRegression

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8  # estadísticos solo de train
    clf = LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced", random_state=SEED)
    clf.fit((Xtr - mu) / sd, ytr)
    return {k: video_scores(clf.predict_proba((X - mu) / sd)[:, 1], fv) for k, (X, yv, fv) in tests.items()}


def diagnosticar(input_root: str, out_dir: str, k_train: int = 4, k_test: int = 8,
                 ckpt_exp: str = "ablacion_solo_swin") -> Dict:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(SEED)
    man_p = sorted(glob.glob(os.path.join(input_root, "**", "manifest.json"), recursive=True))
    assert man_p, "Falta la salida de la fase 1"
    prep = os.path.dirname(man_p[0])
    man = json.load(open(man_p[0]))
    ck = [p for p in sorted(glob.glob(os.path.join(input_root, "**", "checkpoints", "*_best.npz"), recursive=True))
          if os.path.basename(p).startswith(ckpt_exp)]
    assert ck, f"Falta el checkpoint de {ckpt_exp}"
    swin, face_norm, _ = load_trained_swin(ck[0])
    print("Fase 1:", prep, "| checkpoint:", ck[0])

    c23 = load_face_cache_dir(os.path.join(prep, man["caches"]["c23"]))
    vids = man["videos_c23"]
    y_v = np.array([v["label"] for v in vids])
    split = {s: np.array([i for i, v in enumerate(vids) if v["split"] == s]) for s in ("train", "test")}
    tr = pick_frames(c23["frame_video"], split["train"], k_train, rng)
    te = pick_frames(c23["frame_video"], split["test"], k_test, rng)
    ytr = y_v[c23["frame_video"][tr]]
    sets = {"c23": (c23, te, None), "c23_mala": (c23, te, QUALITY_LEVELS["mala"])}
    if "c40" in man["caches"]:
        c40 = load_face_cache_dir(os.path.join(prep, man["caches"]["c40"]))
        y40 = np.array([v["label"] for v in man["videos_c40"]])
        te40 = pick_frames(c40["frame_video"], np.unique(c40["frame_video"]), k_test, rng)
        sets["c40"] = (c40, te40, None)
    print(f"Cuadros: train {len(tr)} | test {len(te)} por condición | condiciones {list(sets)}")

    feats: Dict[str, Dict[str, np.ndarray]] = {}
    yv_of = {"c23": y_v, "c23_mala": y_v, "c40": y40 if "c40" in sets else None}
    g_v = np.array([v["group"] for v in vids])
    gv_of = {"c23": g_v, "c23_mala": g_v}
    if "c40" in sets:
        gv_of["c40"] = np.array([v["group"] for v in man["videos_c40"]])
    for name, (cache, idx, spec) in [("train", (c23, tr, None)), *sets.items()]:
        f = {}
        f["pixel"] = map_features(cache["faces"], idx, "pixel", 1.0, spec)
        f["residuo_s1"] = map_features(cache["faces"], idx, "residual", 1.0, spec)
        f["residuo_s3"] = map_features(cache["faces"], idx, "residual", 3.0, spec)
        f["swin"], f["swin_asim"] = swin_features(swin, face_norm, cache["faces"], idx, spec)
        f["_fvid"] = cache["frame_video"][idx]
        feats[name] = f
        print(f"  características de {name}: {(time.time() - t0) / 60:.1f} min")

    combos = {"pixel": ["pixel"], "residuo_s1": ["residuo_s1"], "residuo_s3": ["residuo_s3"],
              "swin_asim": ["swin_asim"], "swin": ["swin"],
              "swin + residuo_s1": ["swin", "residuo_s1"], "swin + residuo_s3": ["swin", "residuo_s3"],
              "swin + swin_asim": ["swin", "swin_asim"]}
    from sklearn.metrics import roc_auc_score
    from metrics import paired_bootstrap_auc_diff

    scores: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    res = {}
    for cname, parts in combos.items():
        Xtr = np.concatenate([feats["train"][p] for p in parts], axis=1)
        tests = {k: (np.concatenate([feats[k][p] for p in parts], axis=1), yv_of[k], feats[k]["_fvid"])
                 for k in sets}
        scores[cname] = probe(Xtr, ytr, tests)
        res[cname] = {k: float(roc_auc_score(yv_of[k][v], sc)) for k, (v, sc) in scores[cname].items()}
        print(f"  {cname:22s}", {k: round(v, 3) for k, v in res[cname].items()})

    # Comparaciones pareadas contra "swin" (mismos videos, bootstrap por persona, 2000 repeticiones)
    import pandas as pd
    comp = []
    for cname in combos:
        if cname == "swin":
            continue
        for k in sets:
            v, s_a = scores[cname][k]
            v_b, s_b = scores["swin"][k]
            assert (v == v_b).all(), "Los videos de las dos sondas no coinciden"
            d = paired_bootstrap_auc_diff(yv_of[k][v], s_a, s_b, gv_of[k][v], n_boot=2000, seed=SEED)
            comp.append({"senal": cname, "condicion": k, **d})
    comp = pd.DataFrame(comp)
    comp.round(4).to_csv(os.path.join(out_dir, "comparaciones_vs_swin.csv"), index=False)
    print(comp.round(3).to_string(index=False))
    rows = [{"senal": c, "condicion": k, "video": int(vi), "etiqueta": int(yv_of[k][vi]), "grupo": gv_of[k][vi],
             "score": float(sc)} for c in combos for k in sets for vi, sc in zip(*scores[c][k])]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "puntuaciones_por_video.csv"), index=False)
    rep = {"cuadros_train": int(len(tr)), "cuadros_test": int(len(te)), "checkpoint": os.path.basename(ck[0]),
           "auc_video": res, "minutos": round((time.time() - t0) / 60, 1)}
    json.dump(rep, open(os.path.join(out_dir, "diagnostico_senales.json"), "w"), indent=2, ensure_ascii=False)
    pd.DataFrame(res).T.round(4).to_csv(os.path.join(out_dir, "diagnostico_senales.csv"))
    print(f"Listo en {rep['minutos']} min → {out_dir}")
    return rep
