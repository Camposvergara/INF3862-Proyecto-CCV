# Recetas según la actividad física · Proyecto INF3862

**Curso:** INF3862 Plataformas Big Data para Data Science · Magíster en Estadística, PUC
**Autor:** César Campos Vergara

## Caso de uso
Recomendador de recetas que toma en cuenta la actividad física del usuario. Al abrir la app,
la sección "Para hoy" muestra cinco recetas acordes a lo que hizo ese día (sesiones y gasto
calórico del reloj) y a sus gustos (reseñas y recetas que ha preparado). Combina los datos del
wearable (dispositivos, mediciones, sesiones y comidas) con recetas y reseñas de Food.com.

## Entregables
| Entrega | Contenido | Fecha |
|---|---|---|
| E1 · Diseño de datos | [`entregas/E1/informe_E1.pdf`](entregas/E1/informe_E1.pdf) | 16-11-2026 |
| E2 · Ingesta y procesamiento | [`entregas/E2/informe_E2.pdf`](entregas/E2/informe_E2.pdf) · notebook [`entregas/E2/src/pipeline_e2.ipynb`](entregas/E2/src/pipeline_e2.ipynb) · DAG [`entregas/E2/anexos/dag_orquestacion.svg`](entregas/E2/anexos/dag_orquestacion.svg) | 30-11-2026 |
| E3 · Datos para ML y arquitectura final | [`entregas/E3/informe_E3.pdf`](entregas/E3/informe_E3.pdf) · notebook [`entregas/E3/src/pipeline.ipynb`](entregas/E3/src/pipeline.ipynb) · arquitectura [`entregas/E3/anexos/arquitectura_final.svg`](entregas/E3/anexos/arquitectura_final.svg) | 14-12-2026 |

El notebook de la E3 es la evolución del de la E2: contiene todo el pipeline (raw → silver → gold, con la
regla C6 agregada tras la revisión) más la tabla de modelamiento, el modelo base y el monitoreo.

Registro de decisiones: [`decisiones.md`](decisiones.md)

## Datos
Los datasets no se suben al repositorio. Las instrucciones para obtenerlos y armar la muestra
están en [`datos/README.md`](datos/README.md).

## Cómo ejecutar el pipeline
Requisitos: [uv](https://docs.astral.sh/uv/) y Python 3.11 (uv lo instala si falta). Desde la raíz del repositorio:

```bash
uv sync                     # crea el entorno con las versiones de uv.lock
uv run jupyter lab          # abrir entregas/E3/src/pipeline.ipynb y ejecutar todo
```

O sin abrir Jupyter:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace entregas/E3/src/pipeline.ipynb
```

El notebook crea `datos/lago/` con las capas `raw/`, `silver/` y `gold/`, la tabla de modelamiento
versionada (`gold/modelamiento/version=2008-02-14/`), el modelo (`gold/modelos/alta_proteina_v1/`) y sus
predicciones. Con la muestra tarda poco más de un minuto. `pipeline.py` es la misma fuente en formato de
script (celdas `# %%`) y `build_nb.py` regenera el notebook desde ese archivo. El notebook de la E2
(`entregas/E2/src/pipeline_e2.ipynb`) se conserva tal como se entregó.
