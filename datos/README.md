# Datos

Los datos no se versionan en este repositorio. Se descargan desde Canvas (curso INF3862,
sección del proyecto) y se ubican localmente así:

```
datos/
  recipes.parquet
  reviews.parquet
  wearable/
    dispositivos.csv
    sesiones.jsonl
    comidas.csv
    mediciones/AAAA-MM-DD/HH.jsonl.gz
```

| Fuente | Filas | Tamaño entregado | Contenido |
|---|---|---|---|
| `recipes.parquet` | 522.517 | 178,7 MB | Recetas de Food.com (Kaggle, licencia CC0) |
| `reviews.parquet` | 1.401.982 | 173,8 MB | Reseñas de 271.907 usuarios |
| `dispositivos.csv` | 315 | 0,02 MB | Relojes vinculados a 300 usuarios |
| `sesiones.jsonl` | 4.840 | 0,78 MB | Sesiones de actividad (16-12-2007 a 14-02-2008) |
| `comidas.csv` | 22.106 | 1,01 MB | Comidas registradas desde la app |
| `mediciones/` (muestra: 7 días) | 1.516.088 | 11,2 MB comprimido (219 MB JSON) | Mediciones del reloj, por día y hora de recepción |

Todas las fechas del wearable están en UTC. La hora local se obtiene con `zona_horaria`
de `dispositivos.csv`.

## Muestra usada en la E2
- **Usuarios:** los 300 usuarios con reloj (todos los del wearable).
- **Recetas y reseñas:** catálogo y reseñas completos (los necesita `dim_receta`).
- **Sesiones y comidas:** archivos completos (61 días).
- **Mediciones:** una semana de recepción, las carpetas `mediciones/2007-12-16/` a
  `mediciones/2007-12-22/` con todos sus archivos horarios (163 archivos; el 16-12 parte en la hora `05`).
  Para ampliar la muestra basta copiar más carpetas de días en `datos/wearable/mediciones/`:
  el notebook procesa todos los días que encuentre.

## Carpetas que genera el pipeline (no se suben)
- `datos/lago/raw/`: copia sin cambios de los archivos, con `_manifiesto.parquet` (hash SHA-256 por archivo).
- `datos/lago/silver/`: datos limpios en Parquet particionado, `_calidad.parquet` y `_cuarentena/`.
- `datos/lago/gold/`: `fact_comida`, `fact_actividad_dia` y dimensiones; en la E3 además
  `modelamiento/version=2008-02-14/` (dataset + `version.json` con hashes), `modelos/alta_proteina_v1/`
  (modelo + `registro.json`) y `predicciones/`.
- `datos/lago/benchmark/`: copia CSV del catálogo para la medición CSV vs. Parquet.
