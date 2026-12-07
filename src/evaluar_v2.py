"""Propuesta v2: Swin entrenado + asimetría en sus características, con una cabeza lineal.

Detector en dos etapas, sin entrenar redes nuevas:
  1. Swin-T ya ajustado a deepfakes (checkpoint del modelo "Solo Swin" de la fase 2).
  2. Para cada rostro: vector global del Swin (768) y asimetría en características
     |T(x) − espejo(T(espejo(x)))| en las etapas 3 y 4 (384 + 768). Una regresión logística
     (cabeza lineal) se entrena con rostros de train y decide real/falso.
Se compara con la misma cabeza sobre el Swin solo, con rostros limpios o con aumento de calidad.
Salidas (carpeta out): puntuaciones por video, AUC con IC, métricas con umbral de validación,
comparaciones pareadas contra el Swin solo y AUC por técnica.
"""
from __future__ import annotations

import glob
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import backend as bk
from augment import AugConfig, QualityAugmenter, apply_degradation
from data import load_face_cache_dir
from diagnostico_senales import SEED, load_trained_swin, pick_frames, swin_tokens, video_scores
from experimento import SYNTH_TEST, set_seeds


def features(swin, face_norm, faces: np.ndarray, idx: np.ndarray, spec: Optional[Dict] = None,
             aug: Optional[QualityAugmenter] = None, bs: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """(vector global 768, asimetría en características 1152) por cuadro."""
    G, A = [], []
    for k, s in enumerate(range(0, len(idx), bs)):
        x = bk.asarray(np.asarray(faces[idx[s:s + bs]])).transpose(0, 3, 1, 2) / 255.0
        if aug is not None:
            x = aug(x)
        if spec:
            x = apply_degradation(x, spec, seed=1234 + k)
        xn = face_norm(x)
        g, t3, t4 = swin_tokens(swin, xn)
        _, f3, f4 = swin_tokens(swin, bk.xp.ascontiguousarray(xn[..., ::-1]))
        f3, f4 = f3[:, :, ::-1], f4[:, :, ::-1]
        A.append(np.concatenate([np.abs(t3 - f3)[:, :, :7].mean(axis=(1, 2)),
                                 np.abs(t4 - f4)[:, :, :4].mean(axis=(1, 2))], axis=1))
        G.append(g)
        if hasattr(swin, "release"):
            swin.release()
    return np.concatenate(G), np.concatenate(A)


def fit_head(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression

    mu, sd = X.mean(0), X.std(0) + 1e-8  # estadísticos solo de train
    clf = LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced", random_state=SEED)
    clf.fit((X - mu) / sd, y)
    return lambda Z: clf.predict_proba((Z - mu) / sd)[:, 1]


def evaluar_v2(input_root: str, out_dir: str, k_train: int = 4, k_eval: int = 8) -> Dict:
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from metrics import binary_metrics, bootstrap_auc, paired_bootstrap_auc_diff, youden_threshold

    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    set_seeds(SEED)
    rng = np.random.RandomState(SEED)
    man_p = sorted(glob.glob(os.path.join(input_root, "**", "manifest.json"), recursive=True))
    assert man_p, "Falta la salida de la fase 1"
    prep, man = os.path.dirname(man_p[0]), json.load(open(man_p[0]))
    ck = [p for p in sorted(glob.glob(os.path.join(input_root, "**", "checkpoints", "*_best.npz"), recursive=True))
          if os.path.basename(p).startswith("ablacion_solo_swin")]
    assert ck, "Falta el checkpoint del modelo Solo Swin"
    swin, face_norm, _ = load_trained_swin(ck[0])

    c23 = load_face_cache_dir(os.path.join(prep, man["caches"]["c23"]))
    vids = man["videos_c23"]
    split = {s: np.array([i for i, v in enumerate(vids) if v["split"] == s]) for s in ("train", "val", "test")}
    fr = {s: pick_frames(c23["frame_video"], split[s], k_train if s == "train" else k_eval, rng) for s in split}
    y_tr = np.array([vids[i]["label"] for i in c23["frame_video"][fr["train"]]])

    # Características: train limpio, train con aumento, validación y prueba en cada condición
    aug = QualityAugmenter(AugConfig())
    F: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]] = {}

    def add(name, cache, idx, vlist, spec=None, use_aug=False):
        g, a = features(swin, face_norm, cache["faces"], idx, spec, aug if use_aug else None)
        F[name] = (g, a, cache["frame_video"][idx], vlist)
        print(f"  {name:24s} {len(idx):6d} cuadros | {(time.time() - t0) / 60:5.1f} min")

    add("train", c23, fr["train"], vids)
    add("train_aug", c23, fr["train"], vids, use_aug=True)
    add("val_c23", c23, fr["val"], vids)
    for cond, spec in SYNTH_TEST.items():
        add("c23" if cond == "buena" else f"c23_{cond}", c23, fr["test"], vids, spec or None)
    if "c40" in man["caches"]:
        c40 = load_face_cache_dir(os.path.join(prep, man["caches"]["c40"]))
        add("c40", c40, pick_frames(c40["frame_video"], np.unique(c40["frame_video"]), k_eval, rng),
            man["videos_c40"])
    conds = [k for k in F if k not in ("train", "train_aug")]

    # Cuatro cabezas lineales
    heads = {"swin_lineal": (["g"], False), "v2_swin_asim": (["g", "a"], False),
             "swin_lineal_aug": (["g"], True), "v2_swin_asim_aug": (["g", "a"], True)}

    def X(name, parts):
        g, a, _, _ = F[name]
        return np.concatenate([{"g": g, "a": a}[p] for p in parts], axis=1)

    rows = []
    for h, (parts, use_aug) in heads.items():
        Xtr, ytr = X("train", parts), y_tr
        if use_aug:  # rostros limpios + los mismos con aumento de calidad
            Xtr, ytr = np.concatenate([Xtr, X("train_aug", parts)]), np.concatenate([y_tr, y_tr])
        f = fit_head(Xtr, ytr)
        for cn in conds:
            v_idx, sc = video_scores(f(X(cn, parts)), F[cn][2])
            for vi, s in zip(v_idx, sc):
                v = F[cn][3][int(vi)]
                rows.append({"experimento": h, "semilla": 42, "condicion": cn, "video_id": v["video_id"],
                             "metodo": v["method"], "grupo": v["group"], "etiqueta": v["label"], "score": float(s)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "scores_v2.csv"), index=False)

    # Tablas
    test_conds = [c for c in conds if c != "val_c23"]
    auc_rows, met_rows, comp_rows, met_m = [], [], [], []
    for h in heads:
        dv = df[(df.experimento == h) & (df.condicion == "val_c23")]
        thr = youden_threshold(dv.etiqueta.values, dv.score.values)
        for cn in test_conds:
            d = df[(df.experimento == h) & (df.condicion == cn)]
            b = bootstrap_auc(d.etiqueta.values, d.score.values, d.grupo.values, n_boot=2000, seed=SEED)
            auc_rows.append({"modelo": h, "condicion": cn, **b})
            if cn in ("c23", "c40"):
                met_rows.append({"modelo": h, "condicion": cn, **binary_metrics(d.etiqueta.values, d.score.values, thr)})
                r = d[d.etiqueta == 0]
                for m, fk in d[d.etiqueta == 1].groupby("metodo"):
                    z = pd.concat([r, fk])
                    met_m.append({"modelo": h, "condicion": cn, "metodo": m,
                                  "auc": float(roc_auc_score(z.etiqueta, z.score))})
    for a_, b_ in [("v2_swin_asim", "swin_lineal"), ("v2_swin_asim_aug", "swin_lineal_aug"),
                   ("swin_lineal_aug", "swin_lineal"), ("v2_swin_asim_aug", "swin_lineal")]:
        for cn in test_conds:
            da = df[(df.experimento == a_) & (df.condicion == cn)].sort_values("video_id")
            db = df[(df.experimento == b_) & (df.condicion == cn)].sort_values("video_id")
            assert (da.video_id.values == db.video_id.values).all()
            d = paired_bootstrap_auc_diff(da.etiqueta.values, da.score.values, db.score.values, da.grupo.values,
                                          n_boot=2000, seed=SEED)
            comp_rows.append({"comparacion": f"{a_} − {b_}", "condicion": cn, **d})
    for name, rows_ in [("auc_v2", auc_rows), ("metricas_umbral_v2", met_rows),
                        ("comparaciones_v2", comp_rows), ("auc_por_tecnica_v2", met_m)]:
        pd.DataFrame(rows_).round(4).to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    tab = pd.DataFrame(auc_rows).pivot(index="modelo", columns="condicion", values="auc")[test_conds]
    print(tab.round(3).to_string())
    print(pd.DataFrame(comp_rows).round(3).to_string(index=False))
    rep = {"checkpoint": os.path.basename(ck[0]), "cuadros": {k: int(len(F[k][2])) for k in F},
           "minutos": round((time.time() - t0) / 60, 1)}
    json.dump(rep, open(os.path.join(out_dir, "resumen_v2.json"), "w"), indent=2, ensure_ascii=False)
    print(f"Listo en {rep['minutos']} min → {out_dir}")
    return rep
