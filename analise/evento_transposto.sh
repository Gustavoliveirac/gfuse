#!/usr/bin/env bash
# evento_transposto.sh — refaz o evento de 03/12/2021 com as horas nas linhas e as fontes nas colunas.
# Usa os campos já guardados em resultados/analise/v8_eventos/cache (não roda o modelo de novo).
# Uso: bash analise/evento_transposto.sh   Terminou: "DEVOLVER"
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}; C=$(date +%Y%m%d_%H%M); LOG=logs/evento_transposto.log
[ -f logs/produtos_dirs.sh ] && source logs/produtos_dirs.sh
$PY -u analise/eventos_quadros.py --stem 20211203_190021 --horas 5 --transpor --saida evento_2021_12_03_transposto 2>&1 | tee "$LOG"
Z=logs/evento_transposto_$C.zip
zip -qj "$Z" resultados/analise/v7/evento_2021_12_03_transposto.* "$LOG"
echo "DEVOLVER: $Z ($(du -h "$Z" | cut -f1))"
