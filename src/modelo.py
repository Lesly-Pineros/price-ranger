"""Combinación de CatBoost y TF-IDF seleccionada en el notebook."""

from dataclasses import dataclass
from pathlib import Path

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
SEMILLA = 42
HILOS = 4
PESO_TEXTO = 0.15


@dataclass(frozen=True)
class ModeloPrecios:
    tabular: CatBoostClassifier
    texto: Pipeline
    peso_texto: float

    def probabilidades(self, datos: pd.DataFrame) -> np.ndarray:
        if datos.empty:
            return np.empty((0, len(RANGOS)))
        tabular = self.tabular.predict_proba(variables_tabulares(datos), thread_count=HILOS)
        texto = self.texto.predict_proba(descripciones_enmascaradas(datos["description"]))
        return (1 - self.peso_texto) * tabular + self.peso_texto * texto

    def predecir(self, datos: pd.DataFrame) -> list[str]:
        indices = self.probabilidades(datos).argmax(axis=1)
        return [RANGOS[indice] for indice in indices]


def ajustar_modelo(datos: pd.DataFrame) -> ModeloPrecios:
    clases = pd.Categorical(datos[OBJETIVO], categories=RANGOS, ordered=True).codes
    tabular = CatBoostClassifier(
        iterations=750,
        depth=7,
        learning_rate=0.07,
        l2_leaf_reg=6.0,
        loss_function="MultiClass",
        cat_features=[*CATEGORICAS, *CELDAS_ESPACIALES],
        random_seed=SEMILLA,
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
    texto = make_pipeline(tfidf, LogisticRegression(alpha=0.2, max_iter=350, random_state=SEMILLA))

    with threadpool_limits(limits=HILOS):
        tabular.fit(variables_tabulares(datos), clases)
        texto.fit(descripciones_enmascaradas(datos["description"]), clases)

    orden = np.arange(len(RANGOS))
    if not np.array_equal(tabular.classes_, orden) or not np.array_equal(texto.classes_, orden):
        raise ValueError("Los modelos deben ajustarse con los cinco rangos de priceRange.")
    return ModeloPrecios(tabular=tabular, texto=texto, peso_texto=PESO_TEXTO)


def guardar_modelo(modelo: ModeloPrecios, ruta: Path) -> None:
    with escritura_atomica(ruta) as temporal:
        joblib.dump(modelo, temporal, compress=3)


def cargar_modelo(ruta: Path) -> ModeloPrecios:
    modelo = joblib.load(ruta)
    if not isinstance(modelo, ModeloPrecios):
        raise ValueError("El archivo no contiene un modelo de precios WOMPI.")
    return modelo
