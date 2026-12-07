#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ejecutar_diagnostico.sh — Diagnóstico de señales de asimetría con FF++ completo.
# Usa la salida de la Fase 1 y el modelo "Solo Swin" ya entrenados (no entrena redes nuevas).
# GPU T4, unos 20–40 minutos. Resultados en diagnostico_senales_completo/.
#
# Uso (desde la raíz del repositorio):
#   export KAGGLE_USERNAME=jhonatanbilbaouscca
#   bash kaggle/ejecutar_diagnostico.sh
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
NB="$HERE/notebooks_ffpp/diagnostico_senales.ipynb"
[[ -f "$NB" ]] || falla "Falta $NB"

# Notebooks de entrada (nombres nuevos, ver kaggle/nombres_notebooks_completo.md)
F1="$U/fase-1-extracci-n-de-rostros-ff-c23-y-c40"
SWIN="$U/solo-swin-rama-principal-con-aumento-s42"
SLUG="diagn-stico-de-se-ales-de-asimetr-a"   # Kaggle arma la dirección desde el título (letras con tilde → "-")
TITLE="Diagnóstico de señales de asimetría"

d="$HERE/kernel_tmp/$SLUG"; mkdir -p "$d"; cp "$NB" "$d/notebook.ipynb"
cat > "$d/kernel-metadata.json" <<EOF
{"id": "$U/$SLUG", "title": "$TITLE", "code_file": "notebook.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_tpu": false,
 "enable_internet": true, "dataset_sources": [], "competition_sources": [], "kernel_sources": ["$F1", "$SWIN"]}
EOF
kaggle kernels push -p "$d" --accelerator NvidiaTeslaT4 -t 14400
echo "  https://www.kaggle.com/code/$U/$SLUG"
while true; do
  st="$(kaggle kernels status "$U/$SLUG" 2>&1 || true)"; echo "  $(date +%H:%M:%S)  $st"
  shopt -s nocasematch
  if [[ "$st" == *complete* ]]; then shopt -u nocasematch; break; fi
  if [[ "$st" == *error* || "$st" == *cancel* ]]; then shopt -u nocasematch
    kaggle kernels output "$U/$SLUG" -p "$CODE_DIR/diagnostico_senales_error" >/dev/null 2>&1 || true
    falla "Terminó con error. Log en diagnostico_senales_error/"; fi
  shopt -u nocasematch; sleep 60
done
OUT="$CODE_DIR/diagnostico_senales_completo"; mkdir -p "$OUT"
kaggle kernels output "$U/$SLUG" -p "$OUT" >/dev/null
echo; cat "$OUT/diagnostico/diagnostico_senales.csv" 2>/dev/null || true
echo; echo "Diferencias contra Swin solo (IC 95 %, p):"; cat "$OUT/diagnostico/comparaciones_vs_swin.csv" 2>/dev/null || true
echo -e "\n✔ Listo. Resultados en $OUT"
