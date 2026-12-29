# Prueba técnica WOMPI · Predicción de rangos de precio

## 1. Problema y solución

El sistema predice `priceRange` para cada inmueble de un lote semanal. Combina las probabilidades de CatBoost sobre variables tabulares y celdas geográficas (85 %) con las de una regresión logística sobre TF-IDF de la descripción enmascarada (15 %). La predicción es el rango con mayor probabilidad combinada. `uid` se conserva como identificador de salida.

El [notebook ejecutado](notebooks/01_experimentacion.ipynb) documenta la exploración, la validación cruzada por grupos y la selección de hiperparámetros. En la prueba reservada de 1.997 registros, el candidato seleccionado obtuvo F1 macro de **0,643** (IC 95 % por grupos de 0,623 a 0,661), exactitud de **63,7 %** y **5,5 %** de errores de dos o más rangos.

El diseño de producción cubre la ejecución semanal, la consulta de predicciones por BI y la evaluación por cohorte cuando se formalizan las ventas. [Diagrama de arquitectura](arquitectura_batch.pdf).

La [guía de sustentación](SUSTENTACION.md) resume las decisiones de modelado y los supuestos que se deben validar en producción.

## 2. Entorno de ejecución

Se verificó con Python **3.14.4** y `pip` en macOS sobre ARM64. Desde la raíz del proyecto, crea el entorno e instala las versiones fijadas en `requirements.txt`.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Para volver a ejecutar el notebook en Jupyter o en un editor compatible, selecciona el intérprete `.venv/bin/python` como kernel.

## 3. Entrenamiento

Con el entorno activo, ejecuta desde la raíz.

```bash
python -B -m src.entrenar --datos challenge_train.csv --modelo models/modelo_price_range.joblib --config config.toml
```

El comando valida el esquema y las clases, prepara las variables, entrena ambos estimadores y guarda el artefacto en `models/`. `config.toml` contiene la semilla, el peso asignado al texto y los hiperparámetros de CatBoost y de la regresión logística. El artefacto de entrega se ajustó con las 9.990 filas etiquetadas. Las métricas de la sección 1 corresponden al ensayo anterior con la partición reservada.

El artefacto guarda las clases, la configuración del ajuste, el número de filas, la fecha UTC y las versiones del entorno. Se pueden consultar así.

```bash
python -B -c 'from pprint import pprint; from src.modelo import RUTA_MODELO, cargar_modelo; pprint(cargar_modelo(RUTA_MODELO).metadatos)'
```

## 4. Inferencia

Usa un CSV UTF-8 con las mismas columnas que el archivo de entrenamiento excepto `priceRange`. Los encabezados pueden estar en otro orden. El comando recibe la ruta de entrada, la ruta de salida y, opcionalmente, la del modelo.

```bash
python -B -m src.predecir \
  --entrada inmuebles_semana.csv \
  --salida predicciones.csv \
  --modelo models/modelo_price_range.joblib
```

La inferencia usa el modelo ajustado y el peso guardado en el artefacto. La salida contiene `uid,priceRange`, una fila por registro y en el mismo orden que el CSV de entrada. `uid` se procesa como texto para conservar ceros iniciales. Si el lote trae solo encabezados, la salida contiene solo sus encabezados. Las columnas requeridas faltantes, las columnas de más y los valores numéricos mal formados generan un mensaje y un código de salida distinto de cero.

Para verificar el flujo empaquetado con entradas de prueba, ejecuta `python -B -m unittest discover -s src/tests`.

## 5. Ubicación del archivo de entrenamiento

Coloca `challenge_train.csv` en la raíz, junto a este README, o pasa su ubicación mediante `--datos`. El CSV original se excluye mediante `.gitignore`. El artefacto incluido permite generar inferencias con el CSV del lote.

## 6. Declaración de uso de IA generativa

Se utilizó **OpenAI Codex** para planear el trabajo, implementar el notebook y los comandos, revisar el código, preparar pruebas y redactar la documentación. El flujo consistió en leer el enunciado y el diccionario, proponer candidatos, fijar una partición por grupos, ejecutar la validación y la prueba reservada, y trasladar la configuración seleccionada a código modular. Las cifras provienen de ejecuciones verificadas y el flujo modular se prueba con los comandos documentados.

## 7. Limitaciones y retos

- La cobertura geográfica del conjunto es acotada y los datos carecen de fechas de anuncio o venta. La validación agrupada reduce el cruce de anuncios relacionados entre particiones. El desempeño futuro debe verificarse con cohortes semanales.
- El enmascarado elimina formatos comunes de precios explícitos. Aun así, la descripción puede contener referencias indirectas o información que aparece después de publicar el anuncio.
- El rango más bajo obtuvo un recall de 51,0 % en la prueba reservada. La probabilidad máxima del modelo es una puntuación sin calibrar para decidir una revisión manual.

## 8. Próximos pasos

- Validar con datos operativos la publicación semanal, el vínculo entre anuncios y ventas, y la ventana inicial de madurez de 10 semanas que propone el diagrama.
- Evaluar la calibración y el costo de los errores de varios rangos antes de definir un umbral de revisión manual.
- Evaluar en una cohorte independiente si extraer superficie de las descripciones mejora el modelo.
