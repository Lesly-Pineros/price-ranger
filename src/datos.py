"""Contrato CSV y transformaciones compartidas por entrenamiento e inferencia."""

from collections import Counter
from contextlib import contextmanager
import csv
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


OBJETIVO = "priceRange"
RANGOS = ("0-250000", "250000-350000", "350000-450000", "450000-650000", "650000+")
CATEGORICAS = ("city", "homeType", "hasSpa")
NUMERICAS = (
    "latitude", "longitude", "garageSpaces", "yearBuilt", "numOfPatioAndPorchFeatures",
    "lotSizeSqFt", "avgSchoolRating", "MedianStudentsPerTeacher", "numOfBathrooms",
    "numOfBedrooms",
)
COLUMNAS_ENTRADA = ("uid", "description", *CATEGORICAS, *NUMERICAS)
ESCALAS_ESPACIALES = (100, 40)
CELDAS_ESPACIALES = tuple(f"celda_{escala}" for escala in ESCALAS_ESPACIALES)
AUSENCIAS_CSV = frozenset(("", "na", "n/a", "nan", "none", "null"))

MONEDA = r"(?:usd\s*|us\s*\$\s*|\$\s*)\d+(?:[,\.]\d+)*(?:\s*(?:[km]\b|thousand\b|million\b))?"
IMPORTE = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{5,9}|\d+(?:\.\d+)?\s*(?:[km]\b|thousand\b|million\b))(?!\d)"
CONTEXTO = (
    r"\b(?:list(?:ed|ing)?\s*(?:price|at|for)|pric(?:e|ed)\s*(?:at|of|from|under|below)?|"
    r"asking(?:\s+price)?|offered\s+at|starting\s+(?:at|from)|valued\s+at|sold\s+for)\s*[:=]?\s*"
)
PATRON_PRECIO = re.compile(
    rf"{MONEDA}(?:\s*(?:usd|dollars)\b)?|\b{IMPORTE}\s*(?:usd|dollars)\b|"
    rf"(?P<context>{CONTEXTO}){IMPORTE}",
    re.IGNORECASE,
)


def leer_csv(ruta: Path, *, entrenamiento: bool = False) -> pd.DataFrame:
    """Carga el CSV y conserva cada identificador como texto."""
    esperadas = (*COLUMNAS_ENTRADA, OBJETIVO) if entrenamiento else COLUMNAS_ENTRADA
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.reader(archivo, strict=True)
        encabezado = next(lector, [])
        faltantes = sorted(set(esperadas) - set(encabezado))
        adicionales = sorted(set(encabezado) - set(esperadas))
        repetidas = sorted(nombre for nombre, total in Counter(encabezado).items() if total > 1)
        if faltantes or adicionales or repetidas:
            detalle = []
            for etiqueta, columnas in (
                ("faltantes", faltantes), ("adicionales", adicionales), ("repetidas", repetidas),
            ):
                if columnas:
                    detalle.append(f"columnas {etiqueta} ({', '.join(columnas)})")
            raise ValueError(f"Esquema CSV inválido. Revisa las {', '.join(detalle)}.")

        filas = []
        for fila in lector:
            if not fila:
                continue
            if len(fila) != len(encabezado):
                raise ValueError(
                    f"La fila que termina en la línea {lector.line_num} tiene "
                    f"{len(fila)} campos. Se esperaban {len(encabezado)}."
                )
            filas.append(fila)

    datos = pd.DataFrame(filas, columns=encabezado).loc[:, list(esperadas)]
    if datos["uid"].str.strip().eq("").any():
        raise ValueError("La columna uid contiene identificadores vacíos.")
    for columna in NUMERICAS:
        valores = datos[columna].str.strip()
        ausentes = valores.str.lower().isin(AUSENCIAS_CSV)
        numeros = pd.to_numeric(valores.mask(ausentes), errors="coerce").astype(float)
        if (numeros.isna() & ~ausentes).any() or np.isinf(numeros).any():
            raise ValueError(f"La columna {columna} contiene valores no numéricos o infinitos.")
        datos[columna] = numeros
    for columna, limite in (("latitude", 90), ("longitude", 180)):
        if datos[columna].abs().gt(limite).any():
            raise ValueError(f"La columna {columna} contiene coordenadas fuera de rango.")

    if entrenamiento:
        if not datos["uid"].is_unique:
            raise ValueError("El CSV de entrenamiento contiene uid repetidos.")
        if set(datos[OBJETIVO]) != set(RANGOS):
            raise ValueError("El CSV de entrenamiento debe contener exactamente los cinco rangos de priceRange.")
    return datos


def variables_tabulares(datos: pd.DataFrame) -> pd.DataFrame:
    variables = datos[[*NUMERICAS, *CATEGORICAS]].copy()
    for nombre in CATEGORICAS:
        categoria = variables[nombre].astype("string").str.strip().str.lower()
        variables[nombre] = categoria.mask(categoria.isin(AUSENCIAS_CSV)).fillna("sin_dato")
    # Dos resoluciones geográficas para capturar patrones locales y de vecindario.
    for escala, columna in zip(ESCALAS_ESPACIALES, CELDAS_ESPACIALES, strict=True):
        norte = np.floor(variables["latitude"] * escala).astype("Int64").astype("string")
        este = np.floor(variables["longitude"] * escala).astype("Int64").astype("string")
        variables[columna] = norte.fillna("na") + "_" + este.fillna("na")
    return variables


def descripciones_enmascaradas(texto: pd.Series) -> pd.Series:
    descripciones = texto.fillna("")
    ausentes = descripciones.str.lower().isin(AUSENCIAS_CSV)
    return descripciones.mask(ausentes, "").map(
        lambda anuncio: PATRON_PRECIO.sub(
            lambda coincidencia: (coincidencia["context"] or "") + " monto_oculto ", anuncio
        )
    )


@contextmanager
def escritura_atomica(destino: Path):
    """Publica el archivo completo en el mismo volumen que el destino."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{destino.name}.", dir=destino.parent, delete=False) as archivo:
        temporal = Path(archivo.name)
    try:
        yield temporal
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)
