# Predicción de readmisiones hospitalarias en pacientes diabéticos

Trabajo en grupo de **Aprendizaje Automático** (CUNEF Universidad).

## Pregunta

¿Podemos identificar, en el momento del alta, qué pacientes diabéticos tienen más riesgo de ser readmitidos en los 30 días siguientes, para concentrar en ellos el seguimiento?

El hospital no puede seguir a todos los pacientes, así que el modelo ordena los ingresos por riesgo y se sigue al **20 % de mayor riesgo**.

## Datos

*Diabetes 130-US Hospitals for Years 1999-2008* (UCI Machine Learning Repository): 101 766 ingresos de 71 518 pacientes en 130 hospitales de EE. UU. Fichero `diabetic_data.csv`.

- **Etiqueta:** positivo si `readmitted == "<30"` (11 % de los ingresos); negativo si `NO` o `>30`.
- Se excluyen fallecidos y altas a hospicio, que no pueden ser readmitidos: quedan 99 340 ingresos de 69 987 pacientes.

## Enfoque

- **Partición por paciente:** el 20 % de los pacientes va al test (`GroupShuffleSplit`) y el resto se reparte en 5 bloques de validación cruzada (`GroupKFold`). Un mismo paciente nunca está a los dos lados.
- **Métricas:** PR-AUC para elegir y comparar modelos, y **captura al 20 %** (qué parte de los readmitidos cae en el 20 % seguido) como métrica de negocio. Referencias: el azar y una regla simple (ordenar por ingresos previos).
- **Umbral sin mirar el test:** el corte del 20 % es el percentil 80 de las probabilidades de validación y se aplica tal cual al test.
- **Modelos:** regresión logística, árbol de decisión, k vecinos, bosque aleatorio, XGBoost y *stacking*, con hiperparámetros elegidos por validación cruzada por pacientes.

## Resultados (test)

| Modelo | AUC | PR-AUC | Captura al 20 % |
|---|---|---|---|
| Stacking | 0,664 | 0,212 | 36,7 % |
| Bosque aleatorio | 0,660 | 0,201 | 36,5 % |
| XGBoost | 0,663 | 0,211 | 36,2 % |
| Árbol de decisión | 0,638 | 0,186 | 35,3 % |
| Regresión logística | 0,647 | 0,186 | 33,7 % |
| k vecinos | 0,624 | 0,172 | 33,7 % |
| Regla: ingresos previos | 0,587 | 0,154 | 32,2 %* |
| Azar | 0,500 | 0,111 | 20,0 % |

*Captura con el umbral fijado en validación. \*La regla se mide en el 20 % superior del test.*

## Conclusión

Sí se puede **priorizar**, aunque no predecir con precisión: siguiendo al 20 % de mayor riesgo se detecta a algo más de 1 de cada 3 readmitidos (frente al 20 % del azar), y entre los seguidos se readmite el 21 % (frente al 11 % de media). Los modelos de conjunto empatan entre sí: la señal está casi toda en los **ingresos previos** y el **motivo del alta**, y más complejidad no aporta más información.

**Limitaciones:** datos de 1999-2008; asociaciones, no causas; sin costes (decisión por capacidad); una sola partición de test.

## Cómo ejecutarlo

1. Abrir `Readmisiones_diabetes_Colab.ipynb` en Google Colab o Jupyter.
2. Colocar `diabetic_data.csv` en la misma carpeta que el cuaderno.
3. Ejecutar todas las celdas en orden (unos 20 minutos). Requiere `scikit-learn`, `xgboost`, `pandas`, `numpy` y `matplotlib`, que ya vienen instalados en Colab.

Cada decisión y cada resultado están explicados dentro del cuaderno, sección a sección.

## Autores

Carolina, Kike, Eduardo y Juan.
