#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ejecutar_c40_entreno.sh — Experimento adicional: entrenar con C23 + C40.
#
#   Paso 1 · Fase 1c (CPU, ~1.5–2 h): rostros C40 de los videos de entrenamiento y validación
#            (misma partición oficial que la fase 1; el test no se toca).
#   Paso 2 · Fase 2 (GPU T4, ~2.7 h por modelo): entrena mezclando C23 y C40 (mitad y mitad en promedio)
#            · Propuesto (dos ramas)  · Solo Swin
#   Paso 3 · Fase 3 (CPU): compara con los modelos ya entrenados solo con C23 (propuesto s42 y solo Swin s42)
#            y descarga las tablas y figuras en salida_c40_entreno/.
#
# Uso (desde la raíz del repositorio):
#   export KAGGLE_USERNAME=jhonatanbilbaouscca
#   bash kaggle/ejecutar_c40_entreno.sh
#
# Opciones:
#   --desde-paso N      retoma en el paso 2 o 3 (lo anterior ya está en Kaggle)
#   --desde-modelo N    en el paso 2 empieza en el modelo N (1 = propuesto, 2 = solo Swin)
#   --semilla S         semilla de los dos modelos (por defecto 42, la misma de los modelos con los que se compara)
#   --ffpp-dataset U/S  dataset privado de FF++ (por defecto USUARIO/faceforensics-pp-tesis)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
trap 'echo -e "\033[1;31m✖ El script se detuvo en la línea $LINENO (código $?)\033[0m"' ERR

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(dirname "$HERE")"
FROM=1; DESDE_MOD=1; SEED=42; FF_DS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --desde-paso) FROM="$2"; shift 2 ;;
    --desde-modelo) DESDE_MOD="$2"; shift 2 ;;
    --semilla) SEED="$2"; shift 2 ;;
    --ffpp-dataset) FF_DS="$2"; shift 2 ;;
    *) echo "Opción desconocida: $1"; exit 2 ;;
  esac
done

paso() { printf "\n\033[1;34m▶ %s\033[0m\n" "$*"; }
falla() { printf "\033[1;31m✖ %s\033[0m\n" "$*"; exit 1; }

if [[ -x "$HOME/.venvs/kaggle/bin/kaggle" ]]; then export PATH="$HOME/.venvs/kaggle/bin:$PATH"; fi
command -v kaggle >/dev/null || falla "Falta la CLI: python3 -m venv ~/.venvs/kaggle && ~/.venvs/kaggle/bin/pip install kaggle six"
[[ -n "${KAGGLE_USERNAME:-}" ]] || falla "Define tu usuario: export KAGGLE_USERNAME=tu_usuario"
kaggle kernels list --mine --page-size 1 >/dev/null || falla "Kaggle no te reconoce: ejecuta  kaggle auth login"
U="$KAGGLE_USERNAME"
FF_DS="${FF_DS:-$U/faceforensics-pp-tesis}"
NB_DIR="$HERE/notebooks_ffpp"
for f in fase1c_c40_entreno fase2_entrenar fase3_analisis; do
  [[ -f "$NB_DIR/$f.ipynb" ]] || falla "Falta $NB_DIR/$f.ipynb"
done

# Notebooks que ya existen en Kaggle (corrida con FF++ completo, nombres en español)
F1="$U/fase-1-extracci-n-de-rostros-ff-c23-y-c40"
VIEJO_PROP="$U/propuesto-swin-asimetr-a-con-aumento-s42"
VIEJO_SWIN="$U/solo-swin-rama-principal-con-aumento-s42"

# Notebooks nuevos (títulos sin tildes ni símbolos para que la dirección sea predecible)
T1C="Fase 1c rostros c40 entrenamiento y validacion"
T2=("Propuesto entrenado con c23 y c40 s$SEED" "Solo Swin entrenado con c23 y c40 s$SEED")
E2=("robusto_c23c40" "solo_swin_c23c40")
T3="Fase 3 analisis entrenamiento con c40"
slug() { echo "$1" | tr 'A-Z' 'a-z' | sed 's/[^a-z0-9]\+/-/g; s/^-//; s/-$//'; }

esperar() {   # $1 = usuario/slug
  local st
  while true; do
    st="$(kaggle kernels status "$1" 2>&1 || true)"
    echo "  $(date +%H:%M:%S)  $st"
    shopt -s nocasematch
    if [[ "$st" == *complete* ]]; then shopt -u nocasematch; return 0; fi
    if [[ "$st" == *error* || "$st" == *cancel* || "$st" == *denied* ]]; then shopt -u nocasematch
      kaggle kernels output "$1" -p "$CODE_DIR/salida_c40_entreno_error/$(basename "$1")" >/dev/null 2>&1 || true
      falla "$1 terminó con error. Log en salida_c40_entreno_error/ y en https://www.kaggle.com/code/$1"; fi
    shopt -u nocasematch
    sleep 60
  done
}
KID=""
push() {   # $1 notebook, $2 título, $3 gpu(true/false), $4 dataset_sources JSON, $5 kernel_sources JSON, $6 timeout s
  local s d salida url; s="$(slug "$2")"; d="$HERE/kernel_tmp/$s"; rm -rf "$d"; mkdir -p "$d"
  cp "$1" "$d/notebook.ipynb"
  cat > "$d/kernel-metadata.json" <<EOF
{"id": "$U/$s", "title": "$2", "code_file": "notebook.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": $3, "enable_tpu": false,
 "enable_internet": true, "dataset_sources": $4, "competition_sources": [], "kernel_sources": $5}
EOF
  if [[ "$3" == "true" ]]; then salida="$(kaggle kernels push -p "$d" --accelerator NvidiaTeslaT4 -t "$6" 2>&1)"
  else salida="$(kaggle kernels push -p "$d" -t "$6" 2>&1)"; fi
  echo "$salida"
  url="$(grep -oE "https://www\.kaggle\.com/code/[^ ]+" <<<"$salida" | head -1 || true)"
  if [[ -n "$url" ]]; then KID="${url#https://www.kaggle.com/code/}"; else KID="$U/$s"; fi
  echo "  Notebook: https://www.kaggle.com/code/$KID"
  esperar "$KID"
}

echo "Usuario: $U | dataset FF++: $FF_DS | semilla: $SEED | desde el paso $FROM"

# ── Paso 1 · Fase 1c ─────────────────────────────────────────────────────────
K1C="$U/$(slug "$T1C")"
if [[ $FROM -le 1 ]]; then
  paso "Paso 1 · rostros C40 de entrenamiento y validación (CPU)"
  push "$NB_DIR/fase1c_c40_entreno.ipynb" "$T1C" false "[\"$FF_DS\"]" "[\"$F1\"]" 43200
  K1C="$KID"
fi

# ── Paso 2 · Entrenamiento C23 + C40 ─────────────────────────────────────────
K2=()
for t in "${T2[@]}"; do K2+=("$U/$(slug "$t")"); done
if [[ $FROM -le 2 ]]; then
  mkdir -p "$HERE/kernel_tmp"
  for i in "${!E2[@]}"; do
    if (( i + 1 < DESDE_MOD )); then echo "  (salto el modelo $((i + 1)): ${E2[$i]}, ya entrenado)"; continue; fi
    paso "Paso 2 · ${T2[$i]} (GPU T4)"
    nb="$HERE/kernel_tmp/f2_${E2[$i]}_s$SEED.ipynb"
    sed "s/__EXPERIMENTO__/${E2[$i]}/g; s/__SEMILLA__/$SEED/g" "$NB_DIR/fase2_entrenar.ipynb" > "$nb"
    push "$nb" "${T2[$i]}" true "[]" "[\"$F1\", \"$K1C\"]" 43200
    K2[$i]="$KID"
  done
fi

# ── Paso 3 · Análisis ────────────────────────────────────────────────────────
paso "Paso 3 · análisis y comparación con los modelos entrenados solo con C23 (CPU)"
KS="[\"${K2[0]}\", \"${K2[1]}\", \"$VIEJO_PROP\", \"$VIEJO_SWIN\"]"
push "$NB_DIR/fase3_analisis.ipynb" "$T3" false "[]" "$KS" 7200
OUT="$CODE_DIR/salida_c40_entreno"
mkdir -p "$OUT"
kaggle kernels output "$KID" -p "$OUT" >/dev/null
if [[ -f "$OUT/analisis/tablas/auc_tabla_principal.csv" ]]; then
  echo; echo "AUC por condición:"; cat "$OUT/analisis/tablas/auc_tabla_principal.csv"
fi
if [[ -f "$OUT/analisis/tablas/comparaciones_pareadas.csv" ]]; then
  echo; echo "Comparaciones con C40 en el entrenamiento:"
  grep -E "c23c40" "$OUT/analisis/tablas/comparaciones_pareadas.csv" | cut -d, -f1,3,5-8 || true
fi
echo -e "\n✔ Listo. Resultados en $OUT"
