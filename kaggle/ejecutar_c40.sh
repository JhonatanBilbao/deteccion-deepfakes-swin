#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ejecutar_c40.sh — Evalúa en C40 los 6 modelos ya entrenados (sin reentrenar).
#
#   1) Sube la carpeta C40 (real/ + fake/) como dataset PRIVADO de Kaggle.
#   2) Fase 2b (GPU T4): rostros C40 de los 34 videos de prueba + predicción de los 6 checkpoints.
#   3) Fase 3 (CPU): rehace tablas y figuras con C23 + C40 → salida_ffpp_c40/ (no toca salida_ffpp/).
#
# Uso (desde la raíz del repositorio):
#   export KAGGLE_USERNAME=jhonatanbilbaouscca
#   bash kaggle/ejecutar_c40.sh --c40 /ruta/a/dataset_c40          # sube el dataset y sigue
#   bash kaggle/ejecutar_c40.sh --c40-dataset USUARIO/SLUG          # si el dataset ya está en Kaggle
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
trap 'echo -e "\033[1;31m✖ El script se detuvo en la línea $LINENO (código $?)\033[0m"' ERR

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(dirname "$HERE")"
C40_DIR=""; C40_DS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --c40) C40_DIR="$2"; shift 2 ;;
    --c40-dataset) C40_DS="$2"; shift 2 ;;
    *) echo "Opción desconocida: $1"; exit 2 ;;
  esac
done

paso() { printf "\n\033[1;34m▶ %s\033[0m\n" "$*"; }
falla() { printf "\033[1;31m✖ %s\033[0m\n" "$*"; exit 1; }

if [[ -x "$HOME/.venvs/kaggle/bin/kaggle" ]]; then export PATH="$HOME/.venvs/kaggle/bin:$PATH"; fi
command -v kaggle >/dev/null || falla "Falta la CLI de Kaggle"
[[ -n "${KAGGLE_USERNAME:-}" ]] || falla "Define tu usuario: export KAGGLE_USERNAME=tu_usuario"
kaggle kernels list --mine --page-size 1 >/dev/null || falla "Kaggle no te reconoce: ejecuta  kaggle auth login"
U="$KAGGLE_USERNAME"
NB_DIR="$HERE/notebooks_ffpp"
[[ -f "$NB_DIR/fase2b_evaluar_c40.ipynb" ]] || falla "Falta $NB_DIR/fase2b_evaluar_c40.ipynb"

slug() { echo "$1" | tr 'A-Z' 'a-z' | tr ' ' '-'; }
esperar() {
  local st
  while true; do
    st="$(kaggle kernels status "$1" 2>&1 || true)"
    echo "  $(date +%H:%M:%S)  $st"
    shopt -s nocasematch
    if [[ "$st" == *complete* ]]; then shopt -u nocasematch; return 0; fi
    if [[ "$st" == *error* || "$st" == *cancel* ]]; then shopt -u nocasematch
      kaggle kernels output "$1" -p "$CODE_DIR/salida_c40_error/$(basename "$1")" >/dev/null 2>&1 || true
      falla "$1 terminó con error. Log en salida_c40_error/ y en https://www.kaggle.com/code/$1"; fi
    shopt -u nocasematch
    sleep 60
  done
}
push() {   # $1 notebook, $2 título, $3 gpu, $4 dataset_sources, $5 kernel_sources, $6 timeout s
  local s d; s="$(slug "$2")"; d="$HERE/kernel_tmp/$s"; rm -rf "$d"; mkdir -p "$d"
  cp "$1" "$d/notebook.ipynb"
  cat > "$d/kernel-metadata.json" <<EOF
{"id": "$U/$s", "title": "$2", "code_file": "notebook.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": $3, "enable_tpu": false,
 "enable_internet": true, "dataset_sources": $4, "competition_sources": [], "kernel_sources": $5}
EOF
  if [[ "$3" == "true" ]]; then kaggle kernels push -p "$d" --accelerator NvidiaTeslaT4 -t "$6"
  else kaggle kernels push -p "$d" -t "$6"; fi
  echo "  https://www.kaggle.com/code/$U/$s"
  esperar "$U/$s"
}

# ── 1) Dataset C40 privado ───────────────────────────────────────────────────
if [[ -n "$C40_DIR" ]]; then
  [[ -d "$C40_DIR/real" && -d "$C40_DIR/fake" ]] || falla "$C40_DIR debe tener real/ y fake/"
  C40_DS="$U/deepfake-ffpp-c40-tesis"
  paso "Subiendo $C40_DIR como dataset PRIVADO $C40_DS"
  cat > "$C40_DIR/dataset-metadata.json" <<EOF
{"title": "deepfake ffpp c40 tesis", "id": "$C40_DS", "licenses": [{"name": "other"}]}
EOF
  kaggle datasets status "$C40_DS" >/dev/null 2>&1 || kaggle datasets create -p "$C40_DIR" -r zip
  until [[ "$(kaggle datasets status "$C40_DS" 2>/dev/null || true)" == *ready* ]]; do echo "  procesando dataset…"; sleep 30; done
fi
[[ -n "$C40_DS" ]] || falla "Indica --c40 CARPETA o --c40-dataset USUARIO/SLUG"

# ── 2) Fase 2b ───────────────────────────────────────────────────────────────
F1="$U/deepfake-ffpp-fase1-preproceso"
F2=("$U/deepfake-ffpp-f2-robusto-s42" "$U/deepfake-ffpp-f2-robusto-s7" "$U/deepfake-ffpp-f2-robusto-s123"
    "$U/deepfake-ffpp-f2-base-s42" "$U/deepfake-ffpp-f2-solo-swin-s42" "$U/deepfake-ffpp-f2-solo-asimetria-s42")
F2B_TITLE="deepfake ffpp f2b evaluar c40"
KS="$(printf '"%s", ' "$F1" "${F2[@]}")"; KS="[${KS%, }]"
paso "Fase 2b · evaluación C40 (GPU T4)"
push "$NB_DIR/fase2b_evaluar_c40.ipynb" "$F2B_TITLE" true "[\"$C40_DS\"]" "$KS" 7200

# ── 3) Fase 3 con C23 + C40 ──────────────────────────────────────────────────
F3_TITLE="deepfake ffpp fase3 analisis c40"
KS3="$(printf '"%s", ' "${F2[@]}" "$U/$(slug "$F2B_TITLE")")"; KS3="[${KS3%, }]"
paso "Fase 3 · análisis con C40 (CPU)"
push "$NB_DIR/fase3_analisis.ipynb" "$F3_TITLE" false "[]" "$KS3" 7200
OUT="$CODE_DIR/salida_ffpp_c40"
rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output "$U/$(slug "$F3_TITLE")" -p "$OUT" >/dev/null
echo; echo "AUC (media entre semillas):"; cat "$OUT/analisis/tablas/auc_tabla_principal.csv" 2>/dev/null || true
echo -e "\n✔ Listo. Resultados en $OUT"
