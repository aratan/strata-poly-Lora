#!/bin/sh
# update.sh: actualiza PolyStrata y compila el motor si hace falta.
# Hace lo mismo que ./setup.sh --update: git pull, paquetes Python, motor strata-poly
# (solo se compila si su codigo cambio) y los ajustes de cada modelo instalado.
# No inicia el modelo. Pasa opciones extra a setup.sh, por ejemplo: ./update.sh --build
cd "$(dirname "$0")" || exit 1
if [ ! -f setup.sh ]; then
  echo "update.sh: no encuentro setup.sh en $(pwd)" >&2
  exit 1
fi
exec ./setup.sh --update "$@"
