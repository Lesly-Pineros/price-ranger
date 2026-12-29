"""Regresiones del contrato CSV y de los comandos de la entrega."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest

from src.datos import (
    COLUMNAS_ENTRADA, OBJETIVO, RANGOS, descripciones_enmascaradas, escritura_atomica, leer_csv,
)
from src.modelo import RUTA_CONFIG, RUTA_MODELO, cargar_modelo


RAIZ = Path(__file__).resolve().parents[2]


class FlujoCSV(unittest.TestCase):
    def setUp(self):
        temporal = TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        directorio = Path(temporal.name)
        self.entrada = directorio / "lote válido.csv"
        self.salida = directorio / "resultado" / "predicciones.csv"

    def escribir_entrada(self, filas, columnas=COLUMNAS_ENTRADA):
        with self.entrada.open("w", encoding="utf-8-sig", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=columnas)
            escritor.writeheader()
            escritor.writerows(filas)

    def ejecutar_inferencia(self, *opciones):
        return subprocess.run(
            [sys.executable, "-B", "-m", "src.predecir", "--entrada", str(self.entrada),
             "--salida", str(self.salida), *opciones],
            cwd=RAIZ,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_predice_con_el_artefacto_y_conserva_los_uid_y_el_orden(self):
        ids = ["0007", "NA", "A,9", "0007"]
        self.escribir_entrada(
            [
                {"uid": uid, "latitude": "30.25", "longitude": "-97.75",
                 "homeType": "Tipo nuevo", "description": "Listed at $450,000\nTwo bedrooms."}
                for uid in ids
            ],
            columnas=tuple(reversed(COLUMNAS_ENTRADA)),
        )
        resultado = self.ejecutar_inferencia()
        self.assertEqual(resultado.returncode, 0, resultado.stderr)
        with self.salida.open(encoding="utf-8", newline="") as archivo:
            lector = csv.DictReader(archivo)
            self.assertEqual(lector.fieldnames, ["uid", OBJETIVO])
            filas = list(lector)
        self.assertEqual([fila["uid"] for fila in filas], ids)
        self.assertTrue(all(fila[OBJETIVO] in RANGOS for fila in filas))

    def test_lote_vacio_conserva_solo_el_encabezado(self):
        self.escribir_entrada([])
        for opciones, encabezado in (
            ((), "uid,priceRange\n"),
            (("--incluir-probabilidad",), "uid,priceRange,probabilidad_rango\n"),
            (("--incluir-segundo-rango",),
             "uid,priceRange,probabilidad_rango,segundo_rango,probabilidad_segundo_rango\n"),
        ):
            with self.subTest(opciones=opciones):
                resultado = self.ejecutar_inferencia(*opciones)
                self.assertEqual(resultado.returncode, 0, resultado.stderr)
                self.assertEqual(self.salida.read_text(encoding="utf-8"), encabezado)

    def test_exporta_las_probabilidades_de_los_rangos_solicitados(self):
        self.escribir_entrada([
            {"uid": "007", "latitude": "30.25", "longitude": "-97.75", "numOfBedrooms": "2"},
            {"uid": "NA", "latitude": "30.42", "longitude": "-97.88", "numOfBedrooms": "5"},
        ])
        datos = leer_csv(self.entrada)
        modelo = cargar_modelo(RAIZ / RUTA_MODELO)
        probabilidades = modelo.probabilidades(datos)
        for opcion, columnas_extra in (
            ("--incluir-probabilidad", []),
            ("--incluir-segundo-rango", ["segundo_rango", "probabilidad_segundo_rango"]),
        ):
            with self.subTest(opcion=opcion):
                resultado = self.ejecutar_inferencia(opcion)
                self.assertEqual(resultado.returncode, 0, resultado.stderr)
                with self.salida.open(encoding="utf-8", newline="") as archivo:
                    lector = csv.DictReader(archivo)
                    self.assertEqual(lector.fieldnames, ["uid", OBJETIVO, "probabilidad_rango", *columnas_extra])
                    filas = list(lector)
                self.assertEqual([fila["uid"] for fila in filas], ["007", "NA"])
                self.assertEqual([fila[OBJETIVO] for fila in filas], modelo.predecir(datos))
                for fila, valores in zip(filas, probabilidades, strict=True):
                    orden = sorted(range(len(valores)), key=lambda indice: -valores[indice])
                    self.assertEqual(fila[OBJETIVO], RANGOS[orden[0]])
                    self.assertAlmostEqual(float(fila["probabilidad_rango"]), valores[orden[0]])
                    if columnas_extra:
                        self.assertEqual(fila["segundo_rango"], RANGOS[orden[1]])
                        self.assertAlmostEqual(float(fila["probabilidad_segundo_rango"]), valores[orden[1]])

    def test_entrada_invalida_no_sobrescribe_una_salida_existente(self):
        self.escribir_entrada([{"uid": "x"}], columnas=("uid",))
        self.salida.parent.mkdir()
        self.salida.write_text("salida previa", encoding="utf-8")
        resultado = self.ejecutar_inferencia()
        self.assertNotEqual(resultado.returncode, 0)
        self.assertIn("faltantes", resultado.stderr)
        self.assertEqual(self.salida.read_text(encoding="utf-8"), "salida previa")

    def test_rechaza_columna_objetivo_y_valores_numericos_invalidos(self):
        self.escribir_entrada([{"uid": "x", OBJETIVO: RANGOS[0]}], (*COLUMNAS_ENTRADA, OBJETIVO))
        with self.assertRaisesRegex(ValueError, OBJETIVO):
            leer_csv(self.entrada)
        self.escribir_entrada([{"uid": "x", "numOfBathrooms": "incorrecto"}])
        with self.assertRaisesRegex(ValueError, "numOfBathrooms"):
            leer_csv(self.entrada)

    def test_enmascarado_respeta_los_marcadores_de_ausencia(self):
        self.escribir_entrada([
            {"uid": "1", "description": "None"},
            {"uid": "2", "description": "Listed at $450,000"},
        ])
        datos = leer_csv(self.entrada)
        self.assertEqual(descripciones_enmascaradas(datos["description"]).tolist(),
                         ["", "Listed at  monto_oculto "])

    def test_artefacto_incluye_clases_configuracion_y_versiones(self):
        modelo = cargar_modelo(RAIZ / RUTA_MODELO)
        self.assertEqual(modelo.metadatos["clases"], RANGOS)
        self.assertEqual(modelo.metadatos["configuracion"]["peso_texto"], modelo.peso_texto)
        self.assertGreater(modelo.metadatos["filas"], 0)
        self.assertIn("catboost", modelo.metadatos["versiones"])

    def test_artefacto_usa_tfidf_y_la_configuracion_de_entrega(self):
        modelo = cargar_modelo(RAIZ / RUTA_MODELO)
        self.assertEqual(list(modelo.texto.named_steps), ["featureunion", "logisticregression"])
        self.assertEqual(modelo.metadatos["configuracion"], tomllib.loads(RUTA_CONFIG.read_text(encoding="utf-8")))

    def test_entrenamiento_rechaza_peso_invalido_y_conserva_modelo_existente(self):
        self.escribir_entrada(
            [{"uid": str(i), OBJETIVO: rango} for i, rango in enumerate(RANGOS)],
            columnas=(*COLUMNAS_ENTRADA, OBJETIVO),
        )
        config = self.entrada.with_name("invalida.toml")
        configuracion = RUTA_CONFIG.read_text(encoding="utf-8").splitlines()
        config.write_text(
            "\n".join(
                "peso_texto = 2" if linea.startswith("peso_texto =") else linea
                for linea in configuracion
            ),
            encoding="utf-8",
        )
        modelo = self.entrada.with_name("modelo.joblib")
        modelo.write_bytes(b"artefacto previo")

        resultado = subprocess.run(
            [sys.executable, "-B", "-m", "src.entrenar", "--datos", str(self.entrada),
             "--modelo", str(modelo), "--config", str(config)],
            cwd=RAIZ,
            capture_output=True,
            text=True,
            timeout=20,
        )

        self.assertNotEqual(resultado.returncode, 0)
        self.assertIn("peso_texto", resultado.stderr)
        self.assertEqual(modelo.read_bytes(), b"artefacto previo")

    def test_falla_la_escritura_sin_publicar_un_archivo_parcial(self):
        self.salida.parent.mkdir()
        self.salida.write_text("salida previa", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "fallo durante la escritura"):
            with escritura_atomica(self.salida) as temporal:
                temporal.write_text("salida parcial", encoding="utf-8")
                raise RuntimeError("fallo durante la escritura")
        self.assertEqual(self.salida.read_text(encoding="utf-8"), "salida previa")
        self.assertEqual(list(self.salida.parent.iterdir()), [self.salida])
