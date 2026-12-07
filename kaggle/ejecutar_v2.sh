#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ejecutar_v2.sh — Propuesta v2: Swin entrenado + asimetría en características (cabeza lineal).
# No entrena redes nuevas. GPU T4, unos 30–45 minutos. Resultados en propuesta_v2_completo/.
# Uso (desde la raíz del repositorio):
#   export KAGGLE_USERNAME=jhonatanbilbaouscca
#   bash kaggle/ejecutar_v2.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
trap 'echo -e "\033[1;31m✖ El script se detuvo en la línea $LINENO (código $?)\033[0m"' ERR
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(dirname "$HERE")"
falla() { printf "\033[1;31m✖ %s\033[0m\n" "$*"; exit 1; }
if [[ -x "$HOME/.venvs/kaggle/bin/kaggle" ]]; then export PATH="$HOME/.venvs/kaggle/bin:$PATH"; fi
command -v kaggle >/dev/null || falla "Falta la CLI de Kaggle"
[[ -n "${KAGGLE_USERNAME:-}" ]] || falla "Define tu usuario: export KAGGLE_USERNAME=tu_usuario"
U="$KAGGLE_USERNAME"
NB="$HERE/notebooks_ffpp/propuesta_v2.ipynb"; [[ -f "$NB" ]] || falla "Falta $NB"
F1="$U/fase-1-extracci-n-de-rostros-ff-c23-y-c40"
SWIN="$U/solo-swin-rama-principal-con-aumento-s42"
SLUG="propuesta-v2-swin-asimetria-caracteristicas"
TITLE="Propuesta v2 Swin asimetria caracteristicas"
d="$HERE/kernel_tmp/$SLUG"; mkdir -p "$d"; cp "$NB" "$d/notebook.ipynb"
cat > "$d/kernel-metadata.json" <<EOM
{"id": "$U/$SLUG", "title": "$TITLE", "code_file": "notebook.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_tpu": false,
 "enable_internet": true, "dataset_sources": [], "competition_sources": [], "kernel_sources": ["$F1", "$SWIN"]}
EOM
salida="$(kaggle kernels push -p "$d" --accelerator NvidiaTeslaT4 -t 14400 2>&1)"; echo "$salida"
url="$(grep -oE "https://www\.kaggle\.com/code/[^ ]+" <<<"$salida" | head -1 || true)"
if [[ -n "$url" ]]; then KID="${url#https://www.kaggle.com/code/}"; else KID="$U/$SLUG"; fi
echo "  Notebook: $KID"
while true; do
  st="$(kaggle kernels status "$KID" 2>&1 || true)"; echo "  $(date +%H:%M:%S)  $st"
  shopt -s nocasematch
  if [[ "$st" == *complete* ]]; then shopt -u nocasematch; break; fi
  if [[ "$st" == *error* || "$st" == *cancel* || "$st" == *denied* ]]; then shopt -u nocasematch
    kaggle kernels output "$KID" -p "$CODE_DIR/propuesta_v2_error" >/dev/null 2>&1 || true
    falla "Terminó con error o no se encontró el notebook ($KID). Revisa https://www.kaggle.com/work/code"; fi
  shopt -u nocasematch; sleep 60
done
OUT="$CODE_DIR/propuesta_v2_completo"; mkdir -p "$OUT"
kaggle kernels output "$KID" -p "$OUT" >/dev/null
echo; echo "AUC por condición:"; cat "$OUT/propuesta_v2/auc_v2.csv" 2>/dev/null | cut -d, -f1-3 || true
echo; echo "Comparaciones:"; cat "$OUT/propuesta_v2/comparaciones_v2.csv" 2>/dev/null || true
echo -e "\n✔ Listo. Resultados en $OUT"
