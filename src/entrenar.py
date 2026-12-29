"""Entrena el modelo seleccionado a partir de un CSV etiquetado."""

import argparse
import csv
from pathlib import Path

from catboost import CatBoostError

from .datos import leer_csv
from .modelo import RUTA_CONFIG, RUTA_MODELO, ajustar_modelo, guardar_modelo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=Path("challenge_train.csv"), help="CSV etiquetado.")
    parser.add_argument("--modelo", type=Path, default=RUTA_MODELO, help="Ruta del artefacto de salida.")
    parser.add_argument("--config", type=Path, default=RUTA_CONFIG, help="Configuración TOML de entrenamiento.")
    args = parser.parse_args()

    if args.modelo.resolve() in {args.datos.resolve(), args.config.resolve()}:
        parser.error("El artefacto requiere una ruta distinta al CSV y a la configuración.")
    try:
        datos = leer_csv(args.datos, entrenamiento=True)
        modelo = ajustar_modelo(datos, args.config)
        guardar_modelo(modelo, args.modelo)
    except (OSError, ValueError, TypeError, csv.Error, CatBoostError) as error:
        parser.error(str(error))
    print(f"Modelo entrenado con {len(datos)} filas y guardado en {args.modelo}.")


if __name__ == "__main__":
    main()
