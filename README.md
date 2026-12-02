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
| E1 · Diseño de datos | [`entregas/E1/informe.pdf`](entregas/E1/informe.pdf) | 16-11-2026 |
| E2 · Ingesta y procesamiento | [`entregas/E2/informe.pdf`](entregas/E2/informe.pdf) y notebook [`entregas/E2/src/pipeline_e2.ipynb`](entregas/E2/src/pipeline_e2.ipynb) | 30-11-2026 |
| E3 · Datos para ML y arquitectura final | `entregas/E3/` (pendiente) | 14-12-2026 |

Registro de decisiones: [`decisiones.md`](decisiones.md)

## Datos
Los datasets no se suben al repositorio. Las instrucciones para obtenerlos y armar la muestra
están en [`datos/README.md`](datos/README.md).

## Cómo ejecutar el pipeline (E2)
Requisitos: [uv](https://docs.astral.sh/uv/) y Python 3.11 (uv lo instala si falta).

```bash
uv sync                     # crea el entorno con las versiones de uv.lock
uv run jupyter lab          # abrir entregas/E2/src/pipeline_e2.ipynb y ejecutar todo
```

O sin abrir Jupyter:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace entregas/E2/src/pipeline_e2.ipynb
```

El notebook crea `datos/lago/` con las capas `raw/`, `silver/` y `gold/`. Con la muestra
(una semana de mediciones) tarda poco más de un minuto. `pipeline_e2.py` es la misma fuente en formato de script
(celdas `# %%`) y `build_nb.py` regenera el notebook desde ese archivo.
