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
    parser.add_argument(
        "--incluir-probabilidad", action="store_true",
        help="Agrega probabilidad_rango con la probabilidad sin calibrar de la clase predicha.",
    )
    parser.add_argument(
        "--incluir-segundo-rango", action="store_true",
        help="Agrega las probabilidades de los dos primeros rangos y el nombre del segundo.",
    )
    args = parser.parse_args()

    if args.salida.resolve() in {args.entrada.resolve(), args.modelo.resolve()}:
        parser.error("La salida requiere una ruta distinta a la entrada y al modelo.")
    try:
        datos = leer_csv(args.entrada)
        modelo = cargar_modelo(args.modelo)
        rangos, probabilidades = modelo.rangos_probables(datos)
        salida = pd.DataFrame({"uid": datos["uid"], OBJETIVO: rangos[:, 0]})
        if args.incluir_probabilidad or args.incluir_segundo_rango:
            salida["probabilidad_rango"] = probabilidades[:, 0]
        if args.incluir_segundo_rango:
            salida["segundo_rango"] = rangos[:, 1]
            salida["probabilidad_segundo_rango"] = probabilidades[:, 1]
        with escritura_atomica(args.salida) as temporal:
            salida.to_csv(temporal, index=False, lineterminator="\n")
    except (OSError, ValueError, csv.Error, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    print(f"{len(salida)} predicciones guardadas en {args.salida}.")


if __name__ == "__main__":
    main()
