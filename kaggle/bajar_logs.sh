#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# bajar_logs.sh — Descarga SOLO los registros (.log) de los notebooks de Kaggle de la corrida final
# y los guarda en docs/logs_kaggle/. No descarga rostros, cachés ni modelos (usa --file-pattern).
# Uso (desde la raíz del repositorio):
#   export KAGGLE_USERNAME=jhonatanbilbaouscca
#   bash kaggle/bajar_logs.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$(dirname "$HERE")/docs/logs_kaggle"; mkdir -p "$DEST"
falla() { printf "\033[1;31m✖ %s\033[0m\n" "$*"; exit 1; }
if [[ -x "$HOME/.venvs/kaggle/bin/kaggle" ]]; then export PATH="$HOME/.venvs/kaggle/bin:$PATH"; fi
command -v kaggle >/dev/null || falla "Falta la CLI de Kaggle"
[[ -n "${KAGGLE_USERNAME:-}" ]] || falla "Define tu usuario: export KAGGLE_USERNAME=tu_usuario"
# Sin --file-pattern se descargarían varios GB de rostros: se exige la versión nueva de la CLI.
kaggle kernels output --help 2>&1 | grep -q -- "--file-pattern" || \
  falla "Tu CLI de Kaggle no tiene --file-pattern. Actualízala: ~/.venvs/kaggle/bin/pip install -U kaggle"
U="$KAGGLE_USERNAME"
# nombre del archivo en docs/logs_kaggle  ←  dirección del notebook en Kaggle
PARES=(
  "fase1_extraccion_rostros.log:fase-1-extracci-n-de-rostros-ff-c23-y-c40"
  "f2_dos_ramas_sin_aumento_s42.log:dos-ramas-sin-aumento-de-calidad-s42"
  "f2_solo_asimetria_s42.log:solo-asimetr-a-rama-lateral-con-aumento-s42"
  "fase1c_rostros_c40_entreno.log:fase-1c-rostros-c40-entrenamiento-y-validacion"
  "f2_propuesto_c23c40_s42.log:propuesto-entrenado-con-c23-y-c40-s42"
  "f2_solo_swin_c23c40_s42.log:solo-swin-entrenado-con-c23-y-c40-s42"
)
for par in "${PARES[@]}"; do
  nombre="${par%%:*}"; slug="${par##*:}"
  tmp="$(mktemp -d)"
  echo "▶ $slug"
  kaggle kernels output "$U/$slug" -p "$tmp" --file-pattern '\.log$' >/dev/null || { echo "  no se pudo descargar"; rm -rf "$tmp"; continue; }
  log="$(find "$tmp" -maxdepth 2 -name '*.log' | head -1)"
  if [[ -n "$log" ]]; then cp "$log" "$DEST/$nombre"; echo "  ✔ $nombre ($(du -h "$DEST/$nombre" | cut -f1))"
  else echo "  sin .log en la salida"; fi
  rm -rf "$tmp"
done
echo -e "\n✔ Listo. Registros en $DEST"; ls -la "$DEST"
