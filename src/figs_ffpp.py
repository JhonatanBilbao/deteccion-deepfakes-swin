"""Regenera las figuras del Cap. 5 con la condición c40 simulado."""
import os, random, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
random.seed(42); np.random.seed(42)
T = os.environ.get("TABLAS", "salida_ffpp_completo/analisis/tablas")
OUT = os.environ.get("SALIDA", "figuras_tesis"); os.makedirs(OUT, exist_ok=True)
fam = [f for f in ("Inter", "DejaVu Sans") if any(f in x.name for x in font_manager.fontManager.ttflist)][0]
plt.rcParams.update({"font.family": fam, "font.size": 11})
conds = ["c23", "c23_regular", "c23_mala", "c23_muy_mala", "c23_jpeg_q30_no_visto", "c40"]
labels = ["Buena", "Regular", "Mala", "Muy mala", "JPEG q30\n(no vista)", "C40 oficial\n(no vista)"]
exps = [("robusto_con_aumento", "Propuesto (dos ramas + aumento)", "#1f77b4", "o"),
        ("base_sin_aumento", "Dos ramas sin aumento", "#ff7f0e", "s"),
        ("ablacion_solo_swin", "Solo Swin", "#2ca02c", "^"),
        ("ablacion_solo_asimetria", "Solo asimetría", "#d62728", "D")]
s = pd.read_csv(f"{T}/auc_resumen.csv")
x = np.arange(len(conds))
fig, ax = plt.subplots(figsize=(8.4, 5.0))
for k, (e, lab, col, mk) in enumerate(exps):
    d = s[s.experimento == e].set_index("condicion").reindex(conds)
    assert d["auc_media"].notna().all(), e
    xs = x + (k - 1.5) * 0.06
    if e == "robusto_con_aumento":
        ax.errorbar(xs, d["auc_media"], yerr=d["auc_de"], color=col, marker=mk, lw=2, ms=7, capsize=3, label=lab)
    else:
        ax.plot(xs, d["auc_media"], color=col, marker=mk, lw=2, ms=7, label=lab)
ax.axhline(0.5, ls="--", c="gray", lw=1); ax.text(5.45, 0.505, "azar (AUC = 0.5)", ha="right", va="bottom", fontsize=9, color="gray")
ax.set_xticks(x, labels); ax.set_ylim(0.44, 1.0); ax.grid(axis="y", color="0.9")
ax.set_xlabel("Calidad del video de prueba"); ax.set_ylabel("AUC por video (test)")
h, l = ax.get_legend_handles_labels(); o = [l.index(e[1]) for e in exps]
ax.legend([h[i] for i in o], [l[i] for i in o], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=10, frameon=False)
fig.savefig(f"{OUT}/fig_cap5_ffpp_auc.png", dpi=300, bbox_inches="tight"); plt.close(fig)

c = pd.read_csv(f"{T}/comparaciones_pareadas.csv")
comps = [("robusto_con_aumento − base_sin_aumento", "Propuesto menos sin aumento", "#2ca02c"),
         ("robusto_con_aumento − ablacion_solo_swin", "Propuesto menos solo Swin", "#ff7f0e"),
         ("robusto_con_aumento − ablacion_solo_asimetria", "Propuesto menos solo asimetría", "#1f77b4")]
fig, ax = plt.subplots(figsize=(8.4, 5.0))
for k, (cn, lab, col) in enumerate(comps):
    d = c[(c.comparacion == cn) & (c.semilla == 42)].set_index("condicion").reindex(conds)
    assert d["diferencia"].notna().all(), cn
    xs = x + (k - 1) * 0.18
    ax.errorbar(xs, d["diferencia"], yerr=[d["diferencia"] - d["ic_inf"], d["ic_sup"] - d["diferencia"]],
                fmt="o", color=col, ms=7, capsize=3, lw=1.6, label=lab)
ax.axhline(0, c="k", lw=1); ax.grid(axis="y", color="0.9")
ax.set_xticks(x, labels); ax.set_xlabel("Calidad del video de prueba"); ax.set_ylabel("Diferencia de AUC (IC 95 %)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9.5, frameon=False)
fig.savefig(f"{OUT}/fig_cap5_ffpp_comparaciones.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("ok", fam)
