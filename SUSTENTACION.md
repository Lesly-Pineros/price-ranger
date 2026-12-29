# Guía de sustentación de la prueba técnica

Cada semana llegan inmuebles nuevos o actualizados. El modelo estima `priceRange` para orientar la revisión manual. La etiqueta tiene cinco clases ordenadas. F1 macro mide el reconocimiento de las cinco clases y el porcentaje de errores de dos o más rangos mide la gravedad de las confusiones.

## Cómo se eligió el modelo

- Se agruparon anuncios con texto normalizado idéntico o con coordenadas, tipo de inmueble, habitaciones y baños coincidentes. En la validación cruzada y en la prueba reservada, cada grupo quedó en una sola partición. Las reglas aproximan qué anuncios están relacionados y pueden agrupar unidades distintas o pasar por alto una republicación.
- La validación agrupada obtuvo F1 macro de 0,6246 con el mejor candidato tabular y 0,6265 con la mezcla seleccionada de CatBoost y TF-IDF con importes explícitos enmascarados. La contribución del texto fue pequeña. Su disponibilidad y contenido al momento de predecir son supuestos que se deben validar.
- En las 1.997 filas de prueba, el modelo logró **0,643 de F1 macro** (IC 95 % de 0,623 a 0,661), **63,7 % de exactitud** y **5,5 % de errores de dos o más rangos**. El tramo más barato tuvo un recall de **51,0 %**. El artefacto de entrega se ajustó después con las 9.990 filas etiquetadas. [Resultados del notebook](notebooks/01_experimentacion.ipynb)

## Cómo se sabría si sigue funcionando

- Cada lote semanal fija la versión del modelo y publica las predicciones en una tabla particionada por semana. La publicación por lote permite reintentar sin duplicar predicciones y BI consulta una vista con el historial.
- Al confirmarse una venta, se usa el identificador estable del inmueble para seleccionar la última predicción disponible antes de la venta. Los reportes por cohorte incluyen cobertura de ventas confirmadas, demora de las etiquetas, F1 macro y errores de dos o más rangos.
- El diseño propone revisar las cohortes maduras a partir de la semana 10. Con cobertura baja, los resultados describen principalmente las ventas observadas. Datos y Negocio revisan esa cobertura antes de decidir si reentrenan. [Diagrama de arquitectura](arquitectura_batch.pdf)

El CSV histórico carece de fechas para simular lotes futuros. La validación temporal y la calibración de las probabilidades permitirían evaluar una regla de derivación a revisión manual con datos operativos.
