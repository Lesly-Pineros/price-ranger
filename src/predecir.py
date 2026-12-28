"""Predice priceRange para un CSV de inmuebles sin etiqueta."""

import argparse
import csv
from pathlib import Path
import pickle

import pandas as pd

from .datos import OBJETIVO, escritura_atomica, leer_csv
from .modelo import RUTA_MODELO, cargar_modelo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, required=True, help="CSV sin priceRange.")
    parser.add_argument("--salida", type=Path, required=True, help="Ruta del CSV de predicciones.")
    parser.add_argument("--modelo", type=Path, default=RUTA_MODELO, help="Ruta del artefacto entrenado.")
    args = parser.parse_args()

    if args.salida.resolve() in {args.entrada.resolve(), args.modelo.resolve()}:
        parser.error("La salida requiere una ruta distinta a la entrada y al modelo.")
    try:
        datos = leer_csv(args.entrada)
        modelo = cargar_modelo(args.modelo)
        salida = pd.DataFrame({"uid": datos["uid"], OBJETIVO: modelo.predecir(datos)})
        with escritura_atomica(args.salida) as temporal:
            salida.to_csv(temporal, index=False, lineterminator="\n")
    except (OSError, ValueError, csv.Error, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    print(f"{len(salida)} predicciones guardadas en {args.salida}.")


if __name__ == "__main__":
    main()
