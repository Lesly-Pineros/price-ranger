"""Combinación de CatBoost y TF-IDF seleccionada en el notebook."""

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import tomllib

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from threadpoolctl import threadpool_limits

from .datos import (
    CATEGORICAS, CELDAS_ESPACIALES, OBJETIVO, RANGOS,
    descripciones_enmascaradas, escritura_atomica, variables_tabulares,
)


RUTA_MODELO = Path("models/modelo_price_range.joblib")
RUTA_CONFIG = Path(__file__).resolve().parents[1] / "config.toml"
HILOS = 4


@dataclass(frozen=True)
class ModeloPrecios:
    tabular: CatBoostClassifier
    texto: Pipeline
    peso_texto: float
    metadatos: dict | None = None

    def probabilidades(self, datos: pd.DataFrame) -> np.ndarray:
        if datos.empty:
            return np.empty((0, len(RANGOS)))
        tabular = self.tabular.predict_proba(variables_tabulares(datos), thread_count=HILOS)
        texto = self.texto.predict_proba(descripciones_enmascaradas(datos["description"]))
        return (1 - self.peso_texto) * tabular + self.peso_texto * texto

    def predecir(self, datos: pd.DataFrame) -> list[str]:
        rangos, _ = self.predecir_con_probabilidad(datos)
        return rangos

    def predecir_con_probabilidad(self, datos: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        """Devuelve cada rango elegido junto con su probabilidad sin calibrar."""
        rangos, probabilidades = self.rangos_probables(datos)
        return rangos[:, 0].tolist(), probabilidades[:, 0]

    def rangos_probables(self, datos: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Ordena los rangos por probabilidad sin calibrar para cada fila."""
        probabilidades = self.probabilidades(datos)
        indices = np.argsort(-probabilidades, axis=1, kind="stable")
        return np.asarray(RANGOS)[indices], np.take_along_axis(probabilidades, indices, axis=1)


def ajustar_modelo(datos: pd.DataFrame, ruta_config: Path = RUTA_CONFIG) -> ModeloPrecios:
    with ruta_config.open("rb") as archivo:
        config = tomllib.load(archivo)
    try:
        semilla = config["semilla"]
        peso_texto = config["peso_texto"]
        catboost = config["catboost"]
        logistica = config["logistica"]
    except KeyError as error:
        raise ValueError(f"Falta la clave {error} en {ruta_config}.") from error
    if type(semilla) is not int or not 0 <= semilla < 2**32:
        raise ValueError("La semilla debe ser un entero entre 0 y 4294967295.")
    if type(peso_texto) not in (int, float) or not 0 <= peso_texto <= 1:
        raise ValueError("El peso_texto debe ser un número entre 0 y 1.")
    if not isinstance(catboost, dict) or set(catboost) != {"iterations", "depth", "learning_rate", "l2_leaf_reg"}:
        raise ValueError("[catboost] requiere iterations, depth, learning_rate y l2_leaf_reg.")
    if not isinstance(logistica, dict) or set(logistica) != {"alpha", "max_iter"}:
        raise ValueError("[logistica] requiere alpha y max_iter.")

    clases = pd.Categorical(datos[OBJETIVO], categories=RANGOS, ordered=True).codes
    tabular = CatBoostClassifier(
        **catboost,
        loss_function="MultiClass",
        cat_features=[*CATEGORICAS, *CELDAS_ESPACIALES],
        random_seed=semilla,
        verbose=False,
        thread_count=HILOS,
        allow_writing_files=False,
    )
    tfidf = FeatureUnion(
        [
            ("palabras", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=25_000, sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), min_df=4,
                max_features=30_000, sublinear_tf=True,
            )),
        ],
        transformer_weights={"palabras": 1.0, "caracteres": 0.65},
    )
    texto = make_pipeline(tfidf, LogisticRegression(**logistica, random_state=semilla))

    with threadpool_limits(limits=HILOS):
        tabular.fit(variables_tabulares(datos), clases)
        texto.fit(descripciones_enmascaradas(datos["description"]), clases)

    orden = np.arange(len(RANGOS))
    if not np.array_equal(tabular.classes_, orden) or not np.array_equal(texto.classes_, orden):
        raise ValueError("Los modelos deben ajustarse con los cinco rangos de priceRange.")
    metadatos = {
        "entrenado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filas": len(datos),
        "clases": RANGOS,
        "configuracion": config,
        "versiones": {
            "python": platform.python_version(),
            **{
                nombre: version(nombre)
                for nombre in ("catboost", "joblib", "numpy", "pandas", "scikit-learn", "scipy")
            },
        },
    }
    return ModeloPrecios(tabular=tabular, texto=texto, peso_texto=peso_texto, metadatos=metadatos)


def guardar_modelo(modelo: ModeloPrecios, ruta: Path) -> None:
    with escritura_atomica(ruta) as temporal:
        joblib.dump(modelo, temporal, compress=3)


def cargar_modelo(ruta: Path) -> ModeloPrecios:
    modelo = joblib.load(ruta)
    if not isinstance(modelo, ModeloPrecios):
        raise ValueError("El archivo no contiene un modelo de precios WOMPI.")
    return modelo
