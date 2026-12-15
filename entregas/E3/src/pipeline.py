# %% [markdown]
# # E3 · Pipeline completo y datos para ML
# **INF3862 · Proyecto "Recetas según la actividad física"** — César Campos Vergara
#
# Este notebook es la evolución del de la E2 (secciones 1 a 6, con las correcciones de la revisión) y agrega la E3
# (secciones 7 a 9: tabla de modelamiento, modelo base y monitoreo). Pasos del pipeline:
#
# 1. **Raw (bronze):** registro los archivos tal como llegan y los copio sin cambios.
# 2. **Silver:** aplico reglas de calidad explícitas, cuento cuántos registros afecta cada una y guardo Parquet particionado.
# 3. **Gold:** construyo `fact_comida`, `fact_actividad_dia` y las dimensiones de la E1.
# 4. Ejecuto las tres consultas analíticas de la E1 (A1, A2, A3) sobre Parquet.
# 5. Mido una consulta en CSV vs. Parquet y la poda de particiones.
# 6. Mido el rendimiento para el análisis de escala.
# 7. **E3:** construyo la tabla de modelamiento versionada (una fila por comida).
# 8. **E3:** entreno un modelo base y lo comparo con referencias triviales, con separación temporal.
# 9. **E3:** dejo los indicadores de monitoreo que usaría en operación.
#
# **Cómo ejecutarlo:** desde la raíz del repositorio, `uv sync` y luego `uv run jupyter lab`, y abrir este notebook.
# Los datos se ubican en `datos/` según `datos/README.md`. El notebook procesa todos los días de mediciones que encuentre
# en `datos/wearable/mediciones/`, así que funciona con una muestra de pocas horas o con semanas completas.
#
# Herramientas: **DuckDB** para leer y transformar (SQL sobre archivos), **pandas** para pasos pequeños y **PyArrow**
# para escribir Parquet particionado.

# %%
from pathlib import Path
import hashlib, json, re, shutil, time, statistics
import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# Raíz del repositorio: la carpeta que contiene pyproject.toml
RAIZ = Path.cwd()
while not (RAIZ / "pyproject.toml").exists():
    RAIZ = RAIZ.parent
DATOS = RAIZ / "datos"
WEAR = DATOS / "wearable"
LAGO = DATOS / "lago"                      # mi "lakehouse" local
RAW, SILVER, GOLD = LAGO / "raw", LAGO / "silver", LAGO / "gold"
REINICIAR = True                           # True: parte desde cero para que la ejecución sea reproducible
if REINICIAR:
    shutil.rmtree(LAGO, ignore_errors=True)
for p in (RAW, SILVER, GOLD):
    p.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET TimeZone = 'UTC'")        # todas las fechas del wearable vienen en UTC
con.execute("SET enable_progress_bar = false")

def q(sql, **kw):
    """Ejecuta SQL en DuckDB y devuelve un DataFrame."""
    return con.execute(sql, kw or None).df()

# Registro de reglas de calidad: (fuente, regla, acción, registros afectados, total)
CALIDAD = []
def regla(fuente, codigo, descripcion, accion, afectados, total):
    CALIDAD.append(dict(fuente=fuente, regla=codigo, descripcion=descripcion, accion=accion,
                        afectados=int(afectados), total=int(total),
                        pct=round(100 * afectados / total, 2) if total else 0.0))
    print(f"[{codigo}] {descripcion}: {afectados:,} de {total:,} ({100*afectados/max(total,1):.2f} %) -> {accion}")

def escribir_particionado(df, destino, columnas):
    """Escribe Parquet particionado reemplazando SOLO las particiones presentes en df.
    Volver a escribir la misma partición la reemplaza: la carga es idempotente."""
    tabla = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(tabla, root_path=str(destino), partition_cols=columnas,
                        existing_data_behavior="delete_matching", compression="zstd")

def escribir(df, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), destino, compression="zstd")

def tamano(ruta):
    ruta = Path(ruta)
    return ruta.stat().st_size if ruta.is_file() else sum(f.stat().st_size for f in ruta.rglob("*") if f.is_file())

print("Raíz:", RAIZ)
print("DuckDB", duckdb.__version__, "| pandas", pd.__version__, "| pyarrow", pa.__version__)

# %% [markdown]
# ## 1. Capa raw (bronze): cargar los datos tal como vienen
#
# Primero hago un inventario de cada fuente: qué archivo es, cuántas filas trae y cuánto pesa
# (en la E1 me faltó informar el tamaño, así que lo dejo explícito aquí).
#
# Luego copio los archivos **sin modificarlos** a `lago/raw/`, en una carpeta por fecha de carga. Cada archivo queda
# registrado en un manifiesto con su hash SHA-256: si el mismo archivo llega otra vez (por ejemplo, un reintento de la carga),
# el hash ya existe y no se vuelve a copiar. Así la capa raw no se duplica aunque la carga se ejecute dos veces.

# %%
FUENTES = {
    "recetas":      [DATOS / "recipes.parquet"],
    "resenas":      [DATOS / "reviews.parquet"],
    "dispositivos": [WEAR / "dispositivos.csv"],
    "sesiones":     [WEAR / "sesiones.jsonl"],
    "comidas":      [WEAR / "comidas.csv"],
    "mediciones":   sorted((WEAR / "mediciones").glob("*/*.jsonl.gz")),
}

def contar_filas(fuente, archivos):
    lista = [str(a) for a in archivos]
    if fuente in ("recetas", "resenas"):
        return con.execute(f"SELECT count(*) FROM read_parquet({lista})").fetchone()[0]
    if fuente in ("dispositivos", "comidas"):
        return con.execute(f"SELECT count(*) FROM read_csv({lista}, header=true)").fetchone()[0]
    return con.execute(f"SELECT count(*) FROM read_json({lista}, format='newline_delimited', columns={{'x': 'VARCHAR'}})").fetchone()[0]

inventario = pd.DataFrame([
    dict(fuente=f, archivos=len(a), filas=contar_filas(f, a),
         mb=round(sum(x.stat().st_size for x in a) / 1e6, 2),
         formato=a[0].name.split(".", 1)[1])
    for f, a in FUENTES.items()
])
inventario["bytes_por_fila"] = (inventario.mb * 1e6 / inventario.filas).round(1)
dias_med = sorted({a.parent.name for a in FUENTES["mediciones"]})
print("Días de mediciones disponibles (por fecha de recepción):", dias_med)
inventario

# %%
FECHA_CARGA = "2026-11-30"
manifiesto_ruta = RAW / "_manifiesto.parquet"
manifiesto = pd.read_parquet(manifiesto_ruta) if manifiesto_ruta.exists() else pd.DataFrame(
    columns=["fuente", "archivo_origen", "ruta_raw", "sha256", "bytes", "fecha_carga"])

def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()

def cargar_raw(fuente, archivo):
    """Copia un archivo a raw si su contenido no se cargó antes (idempotente por hash)."""
    global manifiesto
    h = sha256(archivo)
    if h in set(manifiesto.sha256):
        return False
    if fuente == "mediciones":   # conservo la partición original: día y hora de RECEPCIÓN
        destino = RAW / fuente / f"fecha_recepcion={archivo.parent.name}" / archivo.name
    else:
        destino = RAW / fuente / f"fecha_carga={FECHA_CARGA}" / archivo.name
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archivo, destino)
    manifiesto = pd.concat([manifiesto, pd.DataFrame([dict(
        fuente=fuente, archivo_origen=str(archivo.relative_to(DATOS)), ruta_raw=str(destino.relative_to(LAGO)),
        sha256=h, bytes=archivo.stat().st_size, fecha_carga=FECHA_CARGA)])], ignore_index=True)
    return True

t0 = time.perf_counter()
nuevos = sum(cargar_raw(f, a) for f, archivos in FUENTES.items() for a in archivos)
manifiesto.to_parquet(manifiesto_ruta, index=False)
print(f"Primera carga: {nuevos} archivos nuevos en {time.perf_counter()-t0:.1f} s")

# Reintento: ejecuto la carga otra vez. Como los hashes ya están en el manifiesto, no copia nada.
nuevos_2 = sum(cargar_raw(f, a) for f, archivos in FUENTES.items() for a in archivos)
print(f"Reintento de la misma carga: {nuevos_2} archivos nuevos (debe ser 0)")
manifiesto.groupby("fuente").agg(archivos=("sha256", "count"), mb=("bytes", lambda b: round(b.sum() / 1e6, 2)))

# %% [markdown]
# ## 2. Capa silver: limpieza con reglas de calidad explícitas
#
# Cada regla dice qué revisa, qué hace con los registros afectados (corregir, descartar o enviar a cuarentena) y cuántos afecta.
# Los registros que no puedo corregir **no se borran**: quedan en `silver/_cuarentena/` para revisarlos con el dueño de los datos.
#
# ### 2.1 Dispositivos
# Un usuario puede tener más de un reloj si lo cambió. La regla de la E1 es que cada usuario tenga **un solo reloj activo a la vez**.

# %%
disp_raw = q(f"SELECT * FROM read_csv('{RAW}/dispositivos/*/*.csv', header=true)")
disp = disp_raw.copy()
disp["fecha_vinculacion"] = pd.to_datetime(disp.fecha_vinculacion, utc=True)
disp["fecha_desvinculacion"] = pd.to_datetime(disp.fecha_desvinculacion, utc=True)
n = len(disp)

dup = disp.device_id.duplicated().sum()
regla("dispositivos", "D1", "device_id repetido", "descartar repetido", dup, n)
disp = disp.drop_duplicates("device_id")

# D2: si el reloj nuevo se vinculó antes de desvincular el anterior, cierro el anterior en la fecha del nuevo
disp = disp.sort_values(["AuthorId", "fecha_vinculacion"])
siguiente = disp.groupby("AuthorId").fecha_vinculacion.shift(-1)
solapa = disp.fecha_desvinculacion.notna() & siguiente.notna() & (disp.fecha_desvinculacion > siguiente)
regla("dispositivos", "D2", "dos relojes activos a la vez para un usuario", "corregir: cerrar el anterior", solapa.sum(), n)
disp.loc[solapa, "fecha_desvinculacion"] = siguiente[solapa]

disp = disp.rename(columns={"AuthorId": "author_id"})
disp["vigente_hasta"] = disp.fecha_desvinculacion.fillna(pd.Timestamp("2100-01-01", tz="UTC"))
escribir(disp, SILVER / "dispositivos" / "dispositivos.parquet")
con.execute(f"CREATE OR REPLACE VIEW dispositivos AS SELECT * FROM '{SILVER}/dispositivos/dispositivos.parquet'")
disp.head()

# %% [markdown]
# ### 2.2 Mediciones del reloj
# Es la fuente con más problemas. Los dos modelos llaman distinto a los mismos campos, y FitBand 2 manda la fecha como epoch en milisegundos.
# Primero unifico el esquema (schema-on-read en raw, esquema fijo desde silver) y después aplico las reglas.
#
# La partición de raw es por **fecha de recepción**. En silver particiono por **fecha de medición** (decisión de la E1),
# porque las consultas preguntan por el día en que ocurrió la actividad, no por cuándo llegó.

# %%
COLUMNAS_JSON = ("{'device_id':'VARCHAR','ts_medicion':'VARCHAR','ts_recepcion':'VARCHAR','frecuencia_cardiaca':'BIGINT',"
                 "'pasos':'BIGINT','calorias':'DOUBLE','dev':'VARCHAR','timestamp':'BIGINT','received_at':'VARCHAR',"
                 "'fc':'BIGINT','steps':'BIGINT','kcal':'DOUBLE'}")

def lista_sql(archivos):
    """Un patrón (str) o una lista de rutas como literal SQL para read_json."""
    if isinstance(archivos, (str, Path)):
        return f"'{archivos}'"
    return "[" + ", ".join(f"'{a}'" for a in archivos) + "]"

def leer_mediciones_raw(patron):
    return f"""
        SELECT *, CASE WHEN dev IS NOT NULL THEN 'FitBand 2' ELSE 'Pulso S' END AS formato_origen
        FROM read_json({lista_sql(patron)}, format='newline_delimited', columns={COLUMNAS_JSON}, filename=true)"""

def normalizar_mediciones(patron):
    # M1: un solo esquema para los dos modelos
    return f"""
        SELECT coalesce(device_id, dev)                                       AS device_id,
               coalesce(try_cast(ts_medicion AS TIMESTAMPTZ),
                        make_timestamp(timestamp * 1000)::TIMESTAMPTZ)        AS ts_medicion,
               try_cast(coalesce(ts_recepcion, received_at) AS TIMESTAMPTZ)    AS ts_recepcion,
               coalesce(frecuencia_cardiaca, fc)                              AS frecuencia_cardiaca,
               coalesce(pasos, steps)                                         AS pasos,
               coalesce(calorias, kcal)                                       AS calorias,
               formato_origen, filename AS archivo_raw
        FROM ({leer_mediciones_raw(patron)})"""

def silver_mediciones(patron, registrar=True):
    """Construye la capa silver de mediciones a partir de los archivos raw indicados."""
    log = regla if registrar else (lambda *a, **k: None)
    con.execute(f"CREATE OR REPLACE TEMP TABLE med_norm AS {normalizar_mediciones(patron)}")
    n = con.execute("SELECT count(*) FROM med_norm").fetchone()[0]
    fit = con.execute("SELECT count(*) FROM med_norm WHERE formato_origen='FitBand 2'").fetchone()[0]
    log("mediciones", "M1", "formato FitBand 2 (dev, timestamp epoch ms, fc, steps, kcal)", "corregir: renombrar y convertir a UTC", fit, n)

    # M2: claves y tipos válidos
    malas = con.execute("SELECT count(*) FROM med_norm WHERE device_id IS NULL OR ts_medicion IS NULL OR ts_recepcion IS NULL").fetchone()[0]
    log("mediciones", "M2", "reloj o fechas nulas o no interpretables", "cuarentena", malas, n)

    # M3: el reloj debe existir y la medición caer dentro de su período de vinculación
    con.execute("""
        CREATE OR REPLACE TEMP TABLE med_ok AS
        SELECT m.*, d.author_id, d.modelo
        FROM med_norm m LEFT JOIN dispositivos d
          ON m.device_id = d.device_id
         AND m.ts_medicion >= d.fecha_vinculacion AND m.ts_medicion < d.vigente_hasta""")
    huerfanas = con.execute("SELECT count(*) FROM med_ok WHERE author_id IS NULL AND ts_medicion IS NOT NULL").fetchone()[0]
    log("mediciones", "M3", "reloj desconocido o medición fuera del período de vinculación", "cuarentena", huerfanas, n)
    con.execute("""CREATE OR REPLACE TEMP TABLE med_cuar AS SELECT * FROM med_ok
                   WHERE author_id IS NULL OR device_id IS NULL OR ts_medicion IS NULL OR ts_recepcion IS NULL""")

    # M4: duplicados por reintento: misma clave (reloj, momento de medición). Me quedo con la primera recepción.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE med_dedup AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (PARTITION BY device_id, ts_medicion ORDER BY ts_recepcion, archivo_raw) AS rn
            FROM med_ok WHERE author_id IS NOT NULL AND ts_recepcion IS NOT NULL) WHERE rn = 1""")
    validas = con.execute("SELECT count(*) FROM med_ok WHERE author_id IS NOT NULL AND ts_recepcion IS NOT NULL").fetchone()[0]
    quedan = con.execute("SELECT count(*) FROM med_dedup").fetchone()[0]
    exactos = con.execute("""SELECT count(*) - count(DISTINCT (device_id, ts_medicion, ts_recepcion, frecuencia_cardiaca, pasos, calorias))
                             FROM med_ok WHERE author_id IS NOT NULL""").fetchone()[0]
    log("mediciones", "M4", f"repetidas por reintento (misma clave reloj+ts_medicion; {exactos} idénticas)", "descartar repetidas", validas - quedan, n)

    # M5: rangos plausibles. FC fuera de 25-230 -> nula; pasos o calorías negativos -> nulos
    fc_rango = con.execute("SELECT count(*) FROM med_dedup WHERE frecuencia_cardiaca NOT BETWEEN 25 AND 230").fetchone()[0]
    neg = con.execute("SELECT count(*) FROM med_dedup WHERE pasos < 0 OR calorias < 0").fetchone()[0]
    log("mediciones", "M5", "FC fuera de 25-230 lpm, pasos o calorías negativos", "corregir: dejar nulo", fc_rango + neg, n)

    # M6: FC faltante. No descarto la fila: pasos y calorías siguen siendo útiles
    fc_nula = con.execute("SELECT count(*) FROM med_dedup WHERE frecuencia_cardiaca IS NULL").fetchone()[0]
    log("mediciones", "M6", "frecuencia cardíaca sin valor", "conservar con FC nula", fc_nula, n)

    # M7: registros atrasados (llegan más de 3 h después de medidos): se marcan, definen la ventana de reproceso
    atras = con.execute("SELECT count(*) FROM med_dedup WHERE ts_recepcion - ts_medicion > INTERVAL 3 HOUR").fetchone()[0]
    log("mediciones", "M7", "atrasadas: recibidas más de 3 h después de medidas", "conservar y marcar", atras, n)

    return q("""
        SELECT device_id, author_id, modelo, ts_medicion, ts_recepcion,
               CASE WHEN frecuencia_cardiaca BETWEEN 25 AND 230 THEN frecuencia_cardiaca END AS frecuencia_cardiaca,
               CASE WHEN pasos >= 0 THEN pasos END AS pasos,
               CASE WHEN calorias >= 0 THEN calorias END AS calorias,
               epoch(ts_recepcion - ts_medicion) / 3600.0 AS horas_retraso,
               (ts_recepcion - ts_medicion > INTERVAL 3 HOUR) AS atrasada,
               formato_origen,
               strftime(ts_medicion, '%Y-%m-%d') AS fecha
        FROM med_dedup ORDER BY device_id, ts_medicion""")

t0 = time.perf_counter()
med = silver_mediciones(f"{RAW}/mediciones/*/*.jsonl.gz")
t_med = time.perf_counter() - t0
escribir_particionado(med, SILVER / "mediciones", ["fecha"])
cuar = q("SELECT * FROM med_cuar")
if len(cuar):
    escribir(cuar, SILVER / "_cuarentena" / "mediciones.parquet")
print(f"\nSilver mediciones: {len(med):,} filas en {t_med:.2f} s -> particiones por fecha de medición:",
      sorted(p.name for p in (SILVER / "mediciones").iterdir()))

# %% [markdown]
# **Muestreo por modelo.** Compruebo con los datos limpios que Pulso S mide cada minuto, FitBand 2 cada cinco y que durante una
# sesión ambos miden cada 10 segundos. Esto explica por qué dos usuarios con el mismo día generan volúmenes muy distintos.

# %%
q(f"""
WITH m AS (SELECT modelo, device_id, ts_medicion,
                  epoch(ts_medicion - lag(ts_medicion) OVER (PARTITION BY device_id ORDER BY ts_medicion)) AS seg
           FROM '{SILVER}/mediciones/*/*.parquet')
SELECT modelo, seg AS segundos_entre_mediciones, count(*) AS veces
FROM m WHERE seg IS NOT NULL GROUP BY modelo, seg QUALIFY row_number() OVER (PARTITION BY modelo ORDER BY count(*) DESC) <= 3
ORDER BY modelo, veces DESC""")

# %% [markdown]
# ### 2.3 Idempotencia y registros atrasados
#
# El problema típico: una carga falla a la mitad y se vuelve a ejecutar, o llega un lote horas después con mediciones de un día que ya procesé.
# Mi estrategia tiene dos partes:
#
# 1. **Silver se escribe reemplazando particiones completas** (`existing_data_behavior="delete_matching"`): si reproceso el día 16,
#    la partición `fecha=2007-12-16` se reemplaza entera, nunca se agrega encima.
# 2. **Ventana de reproceso:** cuando llegan archivos nuevos, calculo qué fechas de medición traen y reconstruyo esas particiones leyendo
#    toda la raw que puede contenerlas. Con la semana completa medí retrasos de hasta ~70 h (FitBand 2), así que la ventana es la fecha de medición
#    y los **3 días siguientes** de recepción: cada ejecución diaria reconstruye las últimas 4 fechas de medición.
#
# Lo compruebo con los lotes reales: primero llegan los recibidos el primer día, después los del día siguiente, y luego esos últimos se cargan de nuevo.

# %%
# Para la demostración uso una carpeta aparte y los dos primeros días de recepción
DEMO = LAGO / "demo_idempotencia"
shutil.rmtree(DEMO, ignore_errors=True)

def silver_desde(archivos):
    df = silver_mediciones([str(a) for a in archivos], registrar=False)
    escribir_particionado(df, DEMO, ["fecha"])
    return q(f"SELECT fecha, count(*) AS filas FROM read_parquet('{DEMO}/*/*.parquet', hive_partitioning=true) GROUP BY 1 ORDER BY 1")

if len(dias_med) >= 2:
    d1, d2 = dias_med[0], dias_med[1]
    rec_d1 = sorted((RAW / "mediciones" / f"fecha_recepcion={d1}").glob("*.jsonl.gz"))
    rec_d2 = sorted((RAW / "mediciones" / f"fecha_recepcion={d2}").glob("*.jsonl.gz"))
    paso1 = silver_desde(rec_d1).assign(paso=f"1. llegan los lotes recibidos el {d1}")
    paso2 = silver_desde(rec_d1 + rec_d2).assign(paso=f"2. llegan los lotes recibidos el {d2} (traen atrasados del {d1})")
    paso3 = silver_desde(rec_d1 + rec_d2 + rec_d2).assign(paso=f"3. reintento: los lotes del {d2} se cargan otra vez")
    demo = pd.concat([paso1, paso2, paso3]).pivot(index="paso", columns="fecha", values="filas").fillna(0).astype(int)
    print("Filas en silver por fecha de MEDICIÓN después de cada paso:")
    display(demo)
else:
    horas = sorted((RAW / "mediciones" / f"fecha_recepcion={dias_med[0]}").glob("*.jsonl.gz"))
    mitad = len(horas) // 2
    for nombre, arch in [("tanda 1", horas[:mitad]), ("tanda 1 + 2", horas), ("reintento tanda 2", horas + horas[mitad:])]:
        print(nombre, silver_desde(arch).filas.sum())
shutil.rmtree(DEMO, ignore_errors=True)

# %% [markdown]
# En el paso 2 la partición del primer día **crece**: los lotes recibidos al día siguiente traen mediciones atrasadas de ese día, y la ventana
# de reproceso las incorpora a la partición correcta (fecha de medición, no de recepción). En el paso 3 nada cambia: la deduplicación por
# (reloj, `ts_medicion`) elimina las repetidas y la escritura reemplaza la partición en vez de agregar. Esa es la condición de idempotencia.


# %% [markdown]
# **¿Cuántos días de margen necesita la ventana?** Cuento en qué día de recepción llega cada medición, relativo a su día de medición.

# %%
q(f"""SELECT modelo,
       (ts_recepcion::DATE - ts_medicion::DATE) AS dias_despues,
       count(*) AS mediciones,
       round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY modelo), 2) AS pct_del_modelo
FROM read_parquet('{SILVER}/mediciones/*/*.parquet', hive_partitioning=true)
GROUP BY modelo, dias_despues ORDER BY modelo, dias_despues""")

# %% [markdown]
# ### 2.4 Sesiones

# %%
ses_raw = q(f"SELECT * FROM read_json('{RAW}/sesiones/*/*.jsonl', format='newline_delimited')")
n = len(ses_raw)
ses = ses_raw.copy()
ses["inicio"] = pd.to_datetime(ses.inicio, utc=True, errors="coerce")
ses["fin"] = pd.to_datetime(ses.fin, utc=True, errors="coerce")

d = ses.duplicated().sum()
regla("sesiones", "S1", "sesión repetida (mismo session_id y contenido)", "descartar repetida", d, n)
ses = ses.drop_duplicates()
d2 = ses.session_id.duplicated().sum()
regla("sesiones", "S2", "session_id repetido con contenido distinto", "cuarentena", d2, n)

malas = ses.inicio.isna() | ses.fin.isna() | (ses.fin <= ses.inicio) | ((ses.fin - ses.inicio) > pd.Timedelta(hours=12))
regla("sesiones", "S3", "fechas nulas, fin <= inicio o duración > 12 h", "cuarentena", malas.sum(), n)
ses = ses[~malas]

dist_mal = ses.distancia_km.isna() & (ses.tipo != "fuerza")
regla("sesiones", "S4", "distancia nula en una actividad que no es fuerza", "conservar con distancia nula", dist_mal.sum(), n)
print(f"      (distancia nula en sesiones de fuerza, esperado: {(ses.distancia_km.isna() & (ses.tipo=='fuerza')).sum()})")

con.register("ses_tmp", ses)
ses = q("""SELECT s.*, d.author_id FROM ses_tmp s LEFT JOIN dispositivos d
           ON s.device_id = d.device_id AND s.inicio >= d.fecha_vinculacion AND s.inicio < d.vigente_hasta""")
huerf = ses.author_id.isna()
regla("sesiones", "S5", "reloj desconocido o sesión fuera del período de vinculación", "cuarentena", huerf.sum(), n)
ses = ses[~huerf]
ses["minutos"] = (ses.fin - ses.inicio).dt.total_seconds() / 60
ses["fecha"] = ses.inicio.dt.strftime("%Y-%m-%d")
escribir_particionado(ses, SILVER / "sesiones", ["fecha"])
print(f"Silver sesiones: {len(ses):,} filas")

# %% [markdown]
# ### 2.5 Recetas y reseñas (Food.com)
# Las recetas son la dimensión más grande (522 mil filas). Corrijo tipos, convierto las duraciones ISO 8601 a minutos y marco valores nutricionales
# imposibles. La información nutricional de Food.com es **por porción**.

# %%
rec_raw = q(f"SELECT * FROM '{RAW}/recetas/*/*.parquet'")
n = len(rec_raw)
no_entero = (rec_raw.RecipeId % 1 != 0).sum()
regla("recetas", "R1", "RecipeId guardado como decimal (DOUBLE)", "corregir: convertir a entero", n if no_entero == 0 else no_entero, n)

def minutos_iso(s):
    """PT1H30M -> 90; P1DT2H -> 1560. PT0S o negativos -> None."""
    if s is None or pd.isna(s):
        return None
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s)
    if not m:
        return None
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    total = d * 1440 + h * 60 + mi + se / 60
    return total if total > 0 else None

rec = pd.DataFrame({
    "recipe_id": rec_raw.RecipeId.astype("int64"),
    "nombre": rec_raw.Name,
    "autor_id": rec_raw.AuthorId,
    "categoria": rec_raw.RecipeCategory,
    "fecha_publicacion": rec_raw.DatePublished,
    "tiempo_total_min": rec_raw.TotalTime.map(minutos_iso),
    "tiempo_prep_min": rec_raw.PrepTime.map(minutos_iso),
    "calorias_porcion": rec_raw.Calories,
    "proteina_porcion_g": rec_raw.ProteinContent,
    "grasa_porcion_g": rec_raw.FatContent,
    "carbohidratos_porcion_g": rec_raw.CarbohydrateContent,
    "porciones": rec_raw.RecipeServings,
    "keywords": rec_raw.Keywords,
})
dur_mal = rec.tiempo_total_min.isna().sum()
regla("recetas", "R2", "duración total vacía, PT0S o negativa", "corregir: dejar nula", dur_mal, n)
sin_cat = rec.categoria.isna().sum()
regla("recetas", "R3", "receta sin categoría", "corregir: 'Sin categoría'", sin_cat, n)
rec["categoria"] = rec.categoria.fillna("Sin categoría")
kcal_mal = ((rec.calorias_porcion <= 0) | (rec.calorias_porcion > 5000)).sum()
regla("recetas", "R4", "calorías por porción = 0 o > 5.000", "corregir: dejar nulas", kcal_mal, n)
rec.loc[(rec.calorias_porcion <= 0) | (rec.calorias_porcion > 5000), ["calorias_porcion"]] = None
sin_porc = rec.porciones.isna().sum()
regla("recetas", "R5", "receta sin número de porciones", "conservar nulo", sin_porc, n)
dup_rec = rec.recipe_id.duplicated().sum()
regla("recetas", "R6", "recipe_id repetido", "descartar repetido", dup_rec, n)
rec = rec.drop_duplicates("recipe_id")
escribir(rec, SILVER / "recetas" / "recetas.parquet")
con.execute(f"CREATE OR REPLACE VIEW recetas AS SELECT * FROM '{SILVER}/recetas/recetas.parquet'")
print(f"Silver recetas: {len(rec):,} filas")

# %%
n = con.execute(f"SELECT count(*) FROM '{RAW}/resenas/*/*.parquet'").fetchone()[0]
r0 = con.execute(f"SELECT count(*) FROM '{RAW}/resenas/*/*.parquet' WHERE Rating = 0").fetchone()[0]
regla("resenas", "V1", "rating 0 (en Food.com significa 'sin calificación')", "corregir: rating nulo", r0, n)
sin_rec = con.execute(f"SELECT count(*) FROM '{RAW}/resenas/*/*.parquet' WHERE RecipeId NOT IN (SELECT recipe_id FROM recetas)").fetchone()[0]
regla("resenas", "V2", "reseña de una receta que no existe en el catálogo", "cuarentena", sin_rec, n)
dup_v = con.execute(f"SELECT count(*) - count(DISTINCT (AuthorId, RecipeId)) FROM '{RAW}/resenas/*/*.parquet'").fetchone()[0]
regla("resenas", "V3", "más de una reseña del mismo usuario a la misma receta", "conservar la más reciente", dup_v, n)

res = q(f"""
SELECT ReviewId AS review_id, RecipeId AS recipe_id, AuthorId AS author_id,
       CASE WHEN Rating BETWEEN 1 AND 5 THEN Rating END AS rating,
       Review AS texto, DateSubmitted AS fecha_envio, DateModified AS fecha_modificacion,
       year(DateSubmitted)::INT AS anio
FROM '{RAW}/resenas/*/*.parquet'
WHERE RecipeId IN (SELECT recipe_id FROM recetas)
QUALIFY row_number() OVER (PARTITION BY AuthorId, RecipeId ORDER BY coalesce(DateModified, DateSubmitted) DESC) = 1""")
escribir_particionado(res, SILVER / "resenas", ["anio"])
print(f"Silver reseñas: {len(res):,} filas, particionadas por año ({res.anio.nunique()} particiones)")
del res

# %% [markdown]
# ### 2.6 Comidas
# Cada comida se cruza con el catálogo (la receta debe existir) y con la zona horaria del usuario para obtener la hora local, que es la que importa
# para saber si fue desayuno, almuerzo o cena.

# %%
com_raw = q(f"SELECT * FROM read_csv('{RAW}/comidas/*/*.csv', header=true)")
n = len(com_raw)
com = com_raw.copy()
com["fecha_hora"] = pd.to_datetime(com.fecha_hora, utc=True, errors="coerce")

d = com.comida_id.duplicated().sum()
regla("comidas", "C1", "comida_id repetido", "descartar repetido", d, n)
com = com.drop_duplicates("comida_id")

# C6 (corrección de la revisión de la E2): la misma comida registrada dos veces con distinto comida_id.
# Mismo usuario, receta y porciones con menos de 60 segundos de diferencia = doble registro en la app.
com = com.sort_values(["AuthorId", "RecipeId", "porciones", "fecha_hora"])
seg = com.groupby(["AuthorId", "RecipeId", "porciones"]).fecha_hora.diff().dt.total_seconds()
repetida = seg.notna() & (seg < 60)
regla("comidas", "C6", "misma comida registrada dos veces (usuario, receta y porciones iguales en < 60 s)",
      "descartar la segunda", repetida.sum(), n)
escribir(com[repetida], SILVER / "_cuarentena" / "comidas_repetidas_por_contenido.parquet")
com = com[~repetida].sort_values("fecha_hora")

ids_rec = set(con.execute("SELECT recipe_id FROM recetas").df().recipe_id)
sin_rec = ~com.RecipeId.isin(ids_rec)
regla("comidas", "C2", "RecipeId que no existe en el catálogo", "cuarentena", sin_rec.sum(), n)
escribir(com[sin_rec], SILVER / "_cuarentena" / "comidas_receta_inexistente.parquet")
com = com[~sin_rec]

malas = com.fecha_hora.isna() | com.porciones.isna() | (com.porciones <= 0) | (com.porciones > 20)
regla("comidas", "C3", "fecha nula o porciones fuera de 1-20", "cuarentena", malas.sum(), n)
com = com[~malas]

sin_usuario = ~com.AuthorId.isin(disp.author_id)
regla("comidas", "C4", "usuario sin reloj registrado", "cuarentena", sin_usuario.sum(), n)
com = com[~sin_usuario]

tz = disp.groupby("author_id").zona_horaria.first()
primera_vinc = disp.groupby("author_id").fecha_vinculacion.min()
com = com.rename(columns={"AuthorId": "author_id", "RecipeId": "recipe_id"})
com["zona_horaria"] = com.author_id.map(tz)
com["fecha_hora_local"] = [ts.tz_convert(z).tz_localize(None) for ts, z in zip(com.fecha_hora, com.zona_horaria)]
antes = com.fecha_hora < com.author_id.map(primera_vinc)
regla("comidas", "C5", "comida registrada antes de vincular el reloj", "conservar y marcar 'sin reloj'", antes.sum(), n)
com["con_reloj"] = ~antes
com["fecha"] = com.fecha_hora.dt.strftime("%Y-%m-%d")
escribir_particionado(com, SILVER / "comidas", ["fecha"])
print(f"Silver comidas: {len(com):,} filas")

# %% [markdown]
# ### 2.7 Resumen de las reglas de calidad

# %%
calidad = pd.DataFrame(CALIDAD)
escribir(calidad, SILVER / "_calidad.parquet")
calidad

# %%
def tam_mb(p):
    return round(tamano(p) / 1e6, 2)
capas = pd.DataFrame([
    dict(fuente=f, raw_mb=tam_mb(RAW / f), silver_mb=tam_mb(SILVER / f)) for f in
    ["recetas", "resenas", "dispositivos", "sesiones", "comidas", "mediciones"]])
capas

# %% [markdown]
# ## 3. Capa gold: modelo estrella de la E1
#
# - `fact_comida`: **una fila por receta preparada por un usuario**, con el contexto de actividad de las 3 horas previas.
# - `fact_actividad_dia`: **una fila por usuario y día local**.
# - Dimensiones: `dim_usuario`, `dim_receta`, `dim_fecha`, `dim_actividad`.
#
# Una precaución que dejo desde ya para la E3: en `fact_comida` solo uso actividad **anterior** a la comida
# (sesiones terminadas antes de `fecha_hora`), para que el contexto no incluya información que no existía al momento de comer.

# %%
con.execute(f"CREATE OR REPLACE VIEW s_med AS SELECT * FROM read_parquet('{SILVER}/mediciones/*/*.parquet', hive_partitioning=true)")
con.execute(f"CREATE OR REPLACE VIEW s_ses AS SELECT * FROM read_parquet('{SILVER}/sesiones/*/*.parquet', hive_partitioning=true)")
con.execute(f"CREATE OR REPLACE VIEW s_com AS SELECT * FROM read_parquet('{SILVER}/comidas/*/*.parquet', hive_partitioning=true)")
con.execute(f"CREATE OR REPLACE VIEW s_res AS SELECT * FROM read_parquet('{SILVER}/resenas/*/*.parquet', hive_partitioning=true)")

# dim_actividad
dim_actividad = pd.DataFrame({
    "actividad_key": [1, 2, 3, 4, 0, -1],
    "tipo": ["caminar", "correr", "bicicleta", "fuerza", "sin actividad previa", "sin reloj"],
    "intensidad": ["baja", "alta", "media", "media", "ninguna", "desconocida"],
})
escribir(dim_actividad, GOLD / "dim_actividad.parquet")
con.register("dim_actividad_df", dim_actividad)

# dim_receta: una fila por receta, con su rating promedio calculado desde las reseñas limpias
dim_receta = q("""
SELECT r.recipe_id AS recipe_key, r.nombre, r.categoria, r.tiempo_total_min, r.calorias_porcion, r.proteina_porcion_g,
       r.porciones, round(avg(v.rating), 2) AS rating_promedio, count(v.rating) AS n_resenas_con_rating
FROM recetas r LEFT JOIN s_res v USING (recipe_id)
GROUP BY ALL""")
escribir(dim_receta, GOLD / "dim_receta.parquet")

# dim_usuario: atributos estables del usuario
dim_usuario = q("""
WITH s AS (SELECT author_id, count(*) AS n_ses, (max(inicio)::DATE - min(inicio)::DATE + 1) / 7.0 AS semanas
           FROM s_ses GROUP BY 1),
     d AS (SELECT author_id, any_value(zona_horaria) AS zona_horaria, count(*) AS n_relojes,
                  min(fecha_vinculacion) AS primera_vinculacion,
                  arg_max(modelo, fecha_vinculacion) AS modelo_actual
           FROM dispositivos GROUP BY 1)
SELECT d.author_id AS author_key, d.zona_horaria, d.modelo_actual, d.n_relojes, d.primera_vinculacion,
       round(coalesce(s.n_ses / greatest(s.semanas, 1), 0), 2) AS sesiones_por_semana,
       CASE WHEN coalesce(s.n_ses / greatest(s.semanas, 1), 0) >= 3 THEN 'alto'
            WHEN coalesce(s.n_ses / greatest(s.semanas, 1), 0) >= 1 THEN 'medio' ELSE 'bajo' END AS nivel_actividad
FROM d LEFT JOIN s USING (author_id)""")
escribir(dim_usuario, GOLD / "dim_usuario.parquet")
dim_usuario.nivel_actividad.value_counts()

# %%
# fact_comida
fact_comida = q("""
WITH c AS (SELECT * FROM s_com),
ult_ses AS (   -- última sesión TERMINADA en las 3 h previas a la comida
    SELECT c.comida_id, arg_max(s.tipo, s.fin) AS tipo_ultima, sum(s.calorias) AS kcal_sesiones_3h,
           sum(s.minutos) AS minutos_sesiones_3h
    FROM c JOIN s_ses s ON s.author_id = c.author_id
     AND s.fin <= c.fecha_hora AND s.fin > c.fecha_hora - INTERVAL 3 HOUR
    GROUP BY 1),
reloj_3h AS (  -- gasto medido por el reloj en las 3 h previas (solo donde hay mediciones)
    SELECT c.comida_id, sum(m.calorias) AS kcal_reloj_3h, sum(m.pasos) AS pasos_3h, count(*) AS n_mediciones_3h
    FROM c JOIN s_med m ON m.author_id = c.author_id
     AND m.ts_medicion < c.fecha_hora AND m.ts_medicion >= c.fecha_hora - INTERVAL 3 HOUR
    GROUP BY 1),
previo_dia AS ( -- minutos de sesión del mismo día local, terminados antes de comer
    SELECT c.comida_id, sum(s.minutos) AS minutos_sesion_previos_dia
    FROM c JOIN s_ses s ON s.author_id = c.author_id
     AND s.fin <= c.fecha_hora
     AND (s.inicio AT TIME ZONE c.zona_horaria)::DATE = c.fecha_hora_local::DATE
    GROUP BY 1)
SELECT c.comida_id, c.author_id AS author_key, c.recipe_id AS recipe_key,
       CAST(strftime(c.fecha_hora_local, '%Y%m%d') AS INT) AS fecha_key,
       hour(c.fecha_hora_local) AS hora_local, c.fecha_hora AS fecha_hora_utc,
       CASE WHEN NOT c.con_reloj THEN -1
            WHEN u.tipo_ultima IS NULL THEN 0
            ELSE (SELECT actividad_key FROM dim_actividad_df a WHERE a.tipo = u.tipo_ultima) END AS actividad_key,
       c.porciones,
       c.porciones * r.calorias_porcion AS calorias_ingeridas,
       c.porciones * r.proteina_porcion_g AS proteina_ingerida_g,
       coalesce(u.kcal_sesiones_3h, 0) AS kcal_sesiones_3h,
       coalesce(u.minutos_sesiones_3h, 0) AS minutos_sesiones_3h,
       rl.kcal_reloj_3h, rl.pasos_3h, coalesce(rl.n_mediciones_3h, 0) AS n_mediciones_3h,
       coalesce(p.minutos_sesion_previos_dia, 0) AS minutos_sesion_previos_dia,
       v.rating AS rating_dado,
       strftime(c.fecha_hora_local, '%Y-%m') AS anio_mes
FROM c
JOIN recetas r ON r.recipe_id = c.recipe_id
LEFT JOIN ult_ses u USING (comida_id)
LEFT JOIN reloj_3h rl USING (comida_id)
LEFT JOIN previo_dia p USING (comida_id)
LEFT JOIN s_res v ON v.author_id = c.author_id AND v.recipe_id = c.recipe_id AND v.rating IS NOT NULL
ORDER BY fecha_hora_utc, comida_id""")
assert fact_comida.comida_id.is_unique, "la granularidad debe ser una fila por comida"
escribir_particionado(fact_comida, GOLD / "fact_comida", ["anio_mes"])

# dim_fecha: cubre todo el período de comidas y sesiones
fechas = pd.date_range(fact_comida.fecha_hora_utc.min().date() - pd.Timedelta(days=1),
                       fact_comida.fecha_hora_utc.max().date() + pd.Timedelta(days=1), freq="D")
dim_fecha = pd.DataFrame({"fecha_key": fechas.strftime("%Y%m%d").astype(int), "fecha": fechas.date,
                          "anio": fechas.year, "mes": fechas.month,
                          "anio_iso": fechas.isocalendar().year.values, "semana_iso": fechas.isocalendar().week.values,
                          "dia_semana": fechas.day_of_week + 1, "fin_de_semana": fechas.day_of_week >= 5})
escribir(dim_fecha, GOLD / "dim_fecha.parquet")

print(f"fact_comida: {len(fact_comida):,} filas | con actividad en las 3 h previas: {(fact_comida.actividad_key > 0).sum():,}"
      f" | con mediciones del reloj en la ventana: {(fact_comida.n_mediciones_3h > 0).sum():,}"
      f" | con rating dado: {fact_comida.rating_dado.notna().sum():,}")
fact_comida.head()

# %%
# fact_actividad_dia: una fila por usuario y día local
fact_actividad_dia = q("""
WITH tz AS (SELECT author_key AS author_id, zona_horaria FROM read_parquet('""" + str(GOLD / "dim_usuario.parquet") + """')),
ses AS (SELECT s.author_id, (s.inicio AT TIME ZONE tz.zona_horaria)::DATE AS fecha_local,
               count(*) AS n_sesiones, sum(s.minutos) AS minutos_sesion, sum(s.calorias) AS kcal_sesiones
        FROM s_ses s JOIN tz USING (author_id) GROUP BY ALL),
med AS (SELECT m.author_id, (m.ts_medicion AT TIME ZONE tz.zona_horaria)::DATE AS fecha_local,
               sum(m.pasos) AS pasos, sum(m.calorias) AS kcal_reloj, round(avg(m.frecuencia_cardiaca), 1) AS fc_promedio,
               count(DISTINCT date_trunc('hour', m.ts_medicion)) AS horas_con_datos
        FROM s_med m JOIN tz USING (author_id) GROUP BY ALL)
SELECT coalesce(s.author_id, m.author_id) AS author_key,
       CAST(strftime(coalesce(s.fecha_local, m.fecha_local), '%Y%m%d') AS INT) AS fecha_key,
       coalesce(s.n_sesiones, 0) AS n_sesiones, coalesce(s.minutos_sesion, 0) AS minutos_sesion,
       coalesce(s.kcal_sesiones, 0) AS kcal_sesiones, m.pasos, m.kcal_reloj, m.fc_promedio,
       coalesce(m.horas_con_datos, 0) AS horas_con_datos,
       strftime(coalesce(s.fecha_local, m.fecha_local), '%Y-%m') AS anio_mes
FROM ses s FULL OUTER JOIN med m ON s.author_id = m.author_id AND s.fecha_local = m.fecha_local""")
escribir_particionado(fact_actividad_dia, GOLD / "fact_actividad_dia", ["anio_mes"])
print(f"fact_actividad_dia: {len(fact_actividad_dia):,} filas (usuario-día)")

pd.DataFrame([dict(tabla=t, filas=len(df), mb=tam_mb(GOLD / f))
              for t, df, f in [("fact_comida", fact_comida, "fact_comida"),
                               ("fact_actividad_dia", fact_actividad_dia, "fact_actividad_dia"),
                               ("dim_receta", dim_receta, "dim_receta.parquet"),
                               ("dim_usuario", dim_usuario, "dim_usuario.parquet"),
                               ("dim_fecha", dim_fecha, "dim_fecha.parquet"),
                               ("dim_actividad", dim_actividad, "dim_actividad.parquet")]])

# %% [markdown]
# ## 4. Consultas analíticas de la E1 sobre Parquet
#
# Registro las tablas gold como vistas de DuckDB que leen directamente los archivos Parquet.

# %%
for t in ["dim_receta", "dim_usuario", "dim_fecha", "dim_actividad"]:
    con.execute(f"CREATE OR REPLACE VIEW {t} AS SELECT * FROM '{GOLD}/{t}.parquet'")
for t in ["fact_comida", "fact_actividad_dia"]:
    con.execute(f"CREATE OR REPLACE VIEW {t} AS SELECT * FROM read_parquet('{GOLD}/{t}/*/*.parquet', hive_partitioning=true)")

# %% [markdown]
# ### A1 · Qué se cocina después de cada tipo de actividad (responde el objetivo)
# **Ajuste respecto de la E1:** pedía recetas con al menos 20 preparaciones, pero en la muestra casi todas las recetas se preparan una sola vez
# (22 mil comidas sobre más de 20 mil recetas distintas). Por eso agrego a nivel de **categoría** de receta, que es la señal que sí tiene soporte
# y la que usará el recomendador para filtrar candidatas.

# %%
A1 = """
SELECT a.tipo AS actividad_previa, r.categoria,
       count(*) AS veces_preparada,
       round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY a.tipo), 1) AS pct_del_tipo,
       round(avg(f.calorias_ingeridas)) AS kcal_promedio,
       round(avg(f.proteina_ingerida_g), 1) AS proteina_promedio_g,
       round(avg(f.rating_dado), 2) AS rating_promedio, count(f.rating_dado) AS n_ratings
FROM fact_comida f
JOIN dim_actividad a USING (actividad_key)
JOIN dim_receta r USING (recipe_key)
WHERE f.actividad_key >= 0
GROUP BY a.tipo, r.categoria
QUALIFY row_number() OVER (PARTITION BY a.tipo ORDER BY count(*) DESC) <= 5
ORDER BY actividad_previa, veces_preparada DESC"""
q(A1)

# %%
q("""SELECT a.tipo AS actividad_previa, count(*) AS comidas, round(avg(calorias_ingeridas)) AS kcal_promedio,
            round(avg(proteina_ingerida_g), 1) AS proteina_promedio_g, round(avg(kcal_sesiones_3h)) AS kcal_gastadas_3h
     FROM fact_comida JOIN dim_actividad a USING (actividad_key) GROUP BY ALL ORDER BY comidas DESC""")

# %% [markdown]
# ### A2 · Calorías consumidas vs. gastadas por usuario y semana
# **Ajuste:** el gasto medido por el reloj solo existe en los días de mediciones de la muestra. Uso el gasto de las **sesiones** (disponible
# para todo el período) y muestro el del reloj donde hay datos. Con mediciones completas, `kcal_reloj` reemplaza a `kcal_sesiones`.

# %%
A2 = """
WITH consumo AS (SELECT author_key, fecha_key, sum(calorias_ingeridas) AS kcal_consumidas, count(*) AS comidas
                 FROM fact_comida GROUP BY ALL)
SELECT d.anio_iso AS anio, d.semana_iso, coalesce(a.author_key, c.author_key) AS author_key,
       round(sum(c.kcal_consumidas)) AS kcal_consumidas, sum(c.comidas) AS comidas,
       round(sum(a.kcal_sesiones)) AS kcal_gastadas_sesiones, round(sum(a.kcal_reloj)) AS kcal_gastadas_reloj
FROM fact_actividad_dia a
FULL OUTER JOIN consumo c ON a.author_key = c.author_key AND a.fecha_key = c.fecha_key
JOIN dim_fecha d ON d.fecha_key = coalesce(a.fecha_key, c.fecha_key)
GROUP BY ALL
ORDER BY 1, 2, 3"""
a2 = q(A2)
print(f"{len(a2):,} filas usuario-semana")
a2.head(10)

# %%
q(f"""SELECT anio, semana_iso, count(DISTINCT author_key) AS usuarios,
             round(median(kcal_consumidas)) AS mediana_kcal_consumidas, round(median(kcal_gastadas_sesiones)) AS mediana_kcal_sesiones
      FROM ({A2}) GROUP BY ALL ORDER BY anio, semana_iso""")

# %% [markdown]
# ### A3 · Retraso de sincronización por modelo de reloj
# Sirve para decidir cuánto esperar antes de dar un día por cerrado y cuántos días atrás reprocesar.

# %%
A3 = """
SELECT modelo, count(*) AS mediciones,
       round(quantile_cont(horas_retraso, 0.50), 2) AS retraso_p50_h,
       round(quantile_cont(horas_retraso, 0.95), 2) AS retraso_p95_h,
       round(max(horas_retraso), 2) AS retraso_max_h,
       round(100.0 * avg(atrasada::INT), 1) AS pct_atrasadas_3h
FROM {fuente}
GROUP BY modelo ORDER BY modelo"""
q(A3.format(fuente=f"read_parquet('{SILVER}/mediciones/*/*.parquet', hive_partitioning=true)"))

# %% [markdown]
# ## 5. Medir y explicar: CSV vs. Parquet
#
# Elijo la consulta **A1**, porque cruza la tabla de hechos con la dimensión más grande (`dim_receta`, 522 mil recetas).
# Comparo dos situaciones con exactamente los mismos datos:
#
# - **CSV:** el catálogo de recetas completo en CSV, como lo entrega Kaggle (todas las columnas, incluidas descripción, ingredientes e instrucciones).
# - **Parquet:** el mismo catálogo en Parquet.
#
# La consulta solo necesita 3 de las 28 columnas del catálogo (`RecipeId`, `RecipeCategory`, `ProteinContent`).

# %%
BENCH = LAGO / "benchmark"
BENCH.mkdir(exist_ok=True)
csv_rec = BENCH / "recipes.csv"
pq_rec = RAW / "recetas" / f"fecha_carga={FECHA_CARGA}" / "recipes.parquet"
if not csv_rec.exists():
    con.execute(f"COPY (SELECT * FROM '{pq_rec}') TO '{csv_rec}' (HEADER, DELIMITER ',')")

A1_MED = """
SELECT a.tipo, r.RecipeCategory AS categoria, count(*) AS veces, round(avg(f.porciones * r.ProteinContent), 1) AS proteina
FROM fact_comida f JOIN dim_actividad a USING (actividad_key)
JOIN {recetas} r ON CAST(r.RecipeId AS BIGINT) = f.recipe_key
WHERE f.actividad_key >= 0
GROUP BY ALL ORDER BY veces DESC LIMIT 20"""

def medir(sql, reps=5):
    con.execute(sql).fetchall()                 # calentamiento
    tiempos = []
    for _ in range(reps):
        t0 = time.perf_counter(); con.execute(sql).fetchall(); tiempos.append(time.perf_counter() - t0)
    return statistics.median(tiempos)

t_csv = medir(A1_MED.format(recetas=f"read_csv('{csv_rec}', header=true, sample_size=-1)"), reps=3)
t_pq = medir(A1_MED.format(recetas=f"read_parquet('{pq_rec}')"))

# Bytes que realmente necesita leer Parquet: solo los bloques comprimidos de las 3 columnas usadas
meta = q(f"SELECT path_in_schema AS columna, sum(total_compressed_size) AS bytes FROM parquet_metadata('{pq_rec}') GROUP BY 1")
cols = ["RecipeId", "RecipeCategory", "ProteinContent"]
bytes_cols = int(meta[meta.columna.isin(cols)].bytes.sum())
medicion = pd.DataFrame([
    dict(formato="CSV", tamano_archivo_mb=round(csv_rec.stat().st_size / 1e6, 1),
         mb_que_debe_leer=round(csv_rec.stat().st_size / 1e6, 1), tiempo_s=round(t_csv, 3)),
    dict(formato="Parquet", tamano_archivo_mb=round(pq_rec.stat().st_size / 1e6, 1),
         mb_que_debe_leer=round(bytes_cols / 1e6, 1), tiempo_s=round(t_pq, 3)),
])
medicion["veces_mas_rapido"] = (medicion.tiempo_s.iloc[0] / medicion.tiempo_s).round(1)
medicion

# %%
meta.assign(mb=(meta.bytes / 1e6).round(2)).sort_values("bytes", ascending=False).head(10)

# %% [markdown]
# ### 5.1 Poda de particiones
# Segunda comparación: la misma consulta sobre las reseñas limpias (particionadas por año), pidiendo solo 2007, el año del período del reloj.
# En un caso filtro por la **columna de partición** (`anio`) y en el otro por la fecha (`fecha_envio`), que no es columna de partición.

# %%
P_SQL = """SELECT count(*) AS resenas, round(avg(rating), 3) AS rating_promedio
           FROM read_parquet('{silver}/resenas/*/*.parquet', hive_partitioning=true) WHERE {filtro}"""
filtros = {"sin filtro (todas las particiones)": "true",
           "filtro por columna NO de partición (fecha_envio)": "fecha_envio >= '2007-01-01' AND fecha_envio < '2008-01-01'",
           "filtro por columna de partición (anio = 2007)": "anio = 2007"}
filas = []
for nombre, f in filtros.items():
    sql = P_SQL.format(silver=SILVER, filtro=f)
    plan = con.execute("EXPLAIN ANALYZE " + sql).fetchall()[0][1]
    m = re.search(r"Scanning Files:\s*(\d+)/(\d+)", plan)
    total = len(list((SILVER / "resenas").glob("*/*.parquet")))
    filas.append(dict(caso=nombre, resultado=tuple(con.execute(sql).fetchone()),
                      archivos_leidos=f"{m.group(1)}/{m.group(2)}" if m else f"{total}/{total}", tiempo_ms=round(1000 * medir(sql), 1)))
pd.DataFrame(filas)

# %% [markdown]
# ## 6. Datos para el análisis de escala
# Mido cuánto ocupa una medición en cada formato y a qué velocidad procesa el pipeline las mediciones en esta máquina.
# Con eso proyecto en el informe el volumen con todos los usuarios de Food.com, a 1 y 3 años y en un escenario ×100.

# %%
n_med = con.execute("SELECT count(*) FROM s_med").fetchone()[0]
raw_med_bytes = tamano(RAW / "mediciones")
json_bytes = sum(len(__import__("gzip").open(p).read()) for p in (RAW / "mediciones").rglob("*.gz"))
silver_med_bytes = tamano(SILVER / "mediciones")
n_raw = calidad.query("regla == 'M1'").total.iloc[0]
escala = pd.DataFrame([
    dict(metrica="mediciones raw (filas)", valor=n_raw),
    dict(metrica="bytes por medición: JSON sin comprimir", valor=round(json_bytes / n_raw, 1)),
    dict(metrica="bytes por medición: JSON .gz (raw)", valor=round(raw_med_bytes / n_raw, 1)),
    dict(metrica="bytes por medición: Parquet silver", valor=round(silver_med_bytes / n_med, 1)),
    dict(metrica="velocidad silver (mediciones/s, 1 proceso)", valor=round(n_raw / t_med)),
    dict(metrica="usuarios con mediciones en la muestra", valor=con.execute("SELECT count(DISTINCT author_id) FROM s_med").fetchone()[0]),
    dict(metrica="horas de recepción en la muestra", valor=len(FUENTES["mediciones"])),
])
escala

# %%
# Mediciones esperadas por usuario y día según el muestreo de cada modelo y las sesiones reales
mix = dim_usuario.modelo_actual.value_counts(normalize=True)
ses_dia = con.execute("SELECT count(*) / 300.0 / (max(inicio)::DATE - min(inicio)::DATE + 1) FROM s_ses").fetchone()[0]
min_ses = con.execute("SELECT avg(minutos) FROM s_ses").fetchone()[0]
por_dia = (mix.get("Pulso S", 0) * (1440 + ses_dia * min_ses * (6 - 1))
           + mix.get("FitBand 2", 0) * (288 + ses_dia * min_ses * (6 - 0.2)))
print(f"Mezcla de modelos: {mix.round(3).to_dict()} | sesiones por usuario-día: {ses_dia:.2f} de {min_ses:.0f} min")
print(f"Mediciones esperadas por usuario-día: {por_dia:,.0f}")

# %% [markdown]
# ### 6.1 Proyección de volumen
# Escenarios: todos los usuarios de Food.com (271.907) con reloj, acumulado a 1 y 3 años, y un escenario ×100.
# Uso los bytes por fila medidos arriba. El tiempo de proceso diario supone la velocidad medida en esta máquina (2 núcleos) y escalamiento lineal con núcleos,
# lo que es optimista. La memoria es la que necesitaría deduplicar un día completo de mediciones de una vez (~60 bytes por fila en memoria).

# %%
b_json = json_bytes / n_raw; b_gz = raw_med_bytes / n_raw; b_pq = silver_med_bytes / n_med
vel = n_raw / t_med
filas = []
for nombre, usuarios in [("Muestra (300 usuarios)", 300), ("Todos los usuarios de Food.com", 271_907), ("Escenario x100", 27_190_700)]:
    dia = usuarios * por_dia
    for anios in (1, 3):
        filas.append(dict(escenario=nombre, horizonte=f"{anios} año" + ("s" if anios > 1 else ""),
                          mediciones_por_dia=dia, json_gb_dia=dia * b_json / 1e9,
                          raw_gz_tb=dia * 365 * anios * b_gz / 1e12, silver_parquet_tb=dia * 365 * anios * b_pq / 1e12,
                          horas_proceso_dia_2_nucleos=dia / vel / 3600, horas_proceso_dia_16_nucleos=dia / (vel * 8) / 3600,
                          ram_dedup_dia_gb=dia * 60 / 1e9))
proy = pd.DataFrame(filas)
proy.style.format({"mediciones_por_dia": "{:,.0f}", "json_gb_dia": "{:,.1f}", "raw_gz_tb": "{:,.2f}", "silver_parquet_tb": "{:,.2f}",
                   "horas_proceso_dia_2_nucleos": "{:,.2f}", "horas_proceso_dia_16_nucleos": "{:,.2f}", "ram_dedup_dia_gb": "{:,.1f}"})

# %% [markdown]
# ## 7. E3 · Tabla de modelamiento
#
# **Objetivo del modelo.** El recomendador de la E1 elige cinco recetas para la sección "Para hoy". La A1 mostró que después de correr o andar en
# bicicleta las personas eligen recetas con más proteína. El modelo base responde: **¿la próxima receta que prepare este usuario, en este momento,
# será alta en proteína?** Con esa probabilidad el recomendador decide qué perfil nutricional priorizar entre las candidatas.
#
# - **Unidad de observación:** una fila por comida registrada (usuario, receta, momento).
# - **Variable objetivo:** `alta_proteina = 1` si la receta elegida tiene **20 g o más de proteína por porción** (de `dim_receta`). El umbral corresponde
#   aproximadamente al percentil 60 de las recetas preparadas.
# - **Excluyo** las comidas anteriores a la vinculación del reloj (no tienen contexto de actividad) y las recetas sin dato de proteína.
#
# **Variables** (todas calculadas con información **anterior** al momento de la comida):
#
# | Variable | Origen | Transformación |
# |---|---|---|
# | `kcal_sesiones_3h` | silver sesiones | suma de calorías de sesiones terminadas en las 3 h previas (**ventana temporal**) |
# | `tipo_actividad_3h` | silver sesiones | tipo de la última sesión terminada en las 3 h previas (o "ninguna"), en indicadores 0/1 |
# | `sesiones_7d`, `minutos_sesion_7d` | silver sesiones | conteo y minutos de sesiones terminadas en los 7 días previos (**ventana**) |
# | `hist_alta_prot_14d`, `comidas_14d` | silver comidas + recetas | proporción de las comidas del usuario de los 14 días previos que fueron altas en proteína, y cuántas hubo (**ventana**) |
# | `hist_alta_prot_total`, `comidas_previas` | silver comidas + recetas | lo mismo con todo el historial anterior del usuario (ventana acumulada) |
# | `hora_sin`, `hora_cos` | silver comidas + zona horaria | hora local de la comida en forma cíclica |
# | `fin_de_semana` | dim_fecha | 1 si es sábado o domingo |
#
# **Fuga de información: lo que dejo fuera a propósito**
# - Los atributos de la receta elegida (calorías, categoría, proteína): definen el objetivo y no se conocen antes de elegir.
# - `rating_dado`: la reseña se escribe después de cocinar.
# - `nivel_actividad` de `dim_usuario` y `fact_actividad_dia`: se calcularon con todo el período o con el día completo, que incluye actividad posterior a la comida.
#   En su lugar uso ventanas que terminan en el momento de la comida.
# - `kcal_reloj_3h`: es válida, pero solo existe para la semana de mediciones de la muestra (8,6 % de las comidas). La dejo para cuando haya mediciones de todo el período.
#
# **Separación temporal:** entreno con las comidas hasta el 31-01-2008 y evalúo con las del 01-02 al 14-02-2008. Las ventanas de las comidas de evaluación pueden
# mirar datos de enero porque es pasado real en ese momento, pero ninguna fila de entrenamiento usa información de febrero.

# %%
FECHA_CORTE = "2008-02-14"          # último día con datos: define la versión del dataset
INICIO_TEST = "2008-02-01"
UMBRAL_PROTEINA = 20.0

dataset = q(f"""
WITH base AS (
    SELECT f.comida_id, f.author_key, f.recipe_key, f.fecha_hora_utc AS t, f.hora_local, f.actividad_key,
           f.kcal_sesiones_3h, d.fin_de_semana,
           CASE WHEN r.proteina_porcion_g >= {UMBRAL_PROTEINA} THEN 1 ELSE 0 END AS alta_proteina
    FROM fact_comida f
    JOIN dim_receta r USING (recipe_key)
    JOIN dim_fecha d USING (fecha_key)
    WHERE f.actividad_key <> -1 AND r.proteina_porcion_g IS NOT NULL
      AND f.fecha_hora_utc < TIMESTAMPTZ '{FECHA_CORTE}' + INTERVAL 1 DAY),
ses7 AS (   -- ventana de 7 días de sesiones terminadas antes de comer
    SELECT b.comida_id, count(s.session_id) AS sesiones_7d, coalesce(sum(s.minutos), 0) AS minutos_sesion_7d
    FROM base b LEFT JOIN s_ses s ON s.author_id = b.author_key
     AND s.fin < b.t AND s.fin >= b.t - INTERVAL 7 DAY
    GROUP BY 1),
hist AS (   -- ventana de 14 días de comidas anteriores del mismo usuario
    SELECT b.comida_id, count(p.comida_id) AS comidas_14d, avg(p.alta_proteina) AS hist_alta_prot_14d
    FROM base b LEFT JOIN base p ON p.author_key = b.author_key
     AND p.t < b.t AND p.t >= b.t - INTERVAL 14 DAY
    GROUP BY 1),
hist_total AS (   -- todo el historial anterior del usuario (ventana acumulada, siempre hacia atrás)
    SELECT b.comida_id, count(p.comida_id) AS comidas_previas, avg(p.alta_proteina) AS hist_alta_prot_total
    FROM base b LEFT JOIN base p ON p.author_key = b.author_key AND p.t < b.t
    GROUP BY 1)
SELECT b.comida_id, b.author_key, b.t AS fecha_hora_utc, b.alta_proteina,
       b.kcal_sesiones_3h,
       (b.actividad_key = 1)::INT AS act_caminar, (b.actividad_key = 2)::INT AS act_correr,
       (b.actividad_key = 3)::INT AS act_bicicleta, (b.actividad_key = 4)::INT AS act_fuerza,
       s7.sesiones_7d, s7.minutos_sesion_7d,
       h.comidas_14d, h.hist_alta_prot_14d, ht.comidas_previas, ht.hist_alta_prot_total,
       sin(2 * pi() * b.hora_local / 24) AS hora_sin, cos(2 * pi() * b.hora_local / 24) AS hora_cos,
       b.fin_de_semana::INT AS fin_de_semana,
       CASE WHEN b.t < TIMESTAMPTZ '{INICIO_TEST}' THEN 'entrenamiento' ELSE 'evaluacion' END AS particion
FROM base b JOIN ses7 s7 USING (comida_id) JOIN hist h USING (comida_id) JOIN hist_total ht USING (comida_id)
ORDER BY b.t, b.comida_id   -- orden total: hay comidas con la misma hora exacta""")
assert dataset.comida_id.is_unique

# Sin historia en la ventana: uso la tasa global de ENTRENAMIENTO (no la de evaluación) y marco el caso
tasa_train = dataset.query("particion == 'entrenamiento'").alta_proteina.mean()
dataset["sin_historia"] = dataset.hist_alta_prot_14d.isna().astype(int)
dataset["hist_alta_prot_14d"] = dataset.hist_alta_prot_14d.fillna(tasa_train)
dataset["hist_alta_prot_total"] = dataset.hist_alta_prot_total.fillna(tasa_train)

dataset.groupby("particion").agg(filas=("comida_id", "count"), usuarios=("author_key", "nunique"),
                                 tasa_alta_proteina=("alta_proteina", "mean"),
                                 desde=("fecha_hora_utc", "min"), hasta=("fecha_hora_utc", "max"))

# %% [markdown]
# ### 7.1 Versión de los datos
# Para reproducir exactamente este dataset en seis meses guardo una **instantánea inmutable** en `gold/modelamiento/version=<fecha de corte>/`
# junto con un manifiesto: la fecha de corte, el hash SHA-256 de cada archivo raw que entró (el mismo manifiesto de la capa raw), los parámetros
# (umbral, fechas) y el hash del propio Parquet. En producción, con tablas Delta, además registraría el número de versión de la tabla gold
# (`VERSION AS OF`), pero el manifiesto basta para reconstruirla desde raw con este mismo código.

# %%
VERSION_DIR = GOLD / "modelamiento" / f"version={FECHA_CORTE}"
VERSION_DIR.mkdir(parents=True, exist_ok=True)
ruta_ds = VERSION_DIR / "dataset.parquet"
escribir(dataset, ruta_ds)
version = {
    "fecha_corte": FECHA_CORTE, "inicio_evaluacion": INICIO_TEST, "umbral_proteina_g": UMBRAL_PROTEINA,
    "filas": int(len(dataset)), "sha256_dataset": sha256(ruta_ds),
    "sha256_manifiesto_raw": hashlib.sha256(
        "".join(sorted(manifiesto.sha256)).encode()).hexdigest(),
    "archivos_raw": int(len(manifiesto)),
    "reglas_calidad": calidad[["regla", "afectados"]].to_dict("records"),
}
(VERSION_DIR / "version.json").write_text(json.dumps(version, indent=2, ensure_ascii=False))
{k: v for k, v in version.items() if k != "reglas_calidad"}

# %% [markdown]
# ## 8. E3 · Modelo base y referencias triviales
# Comparo tres alternativas sobre la partición de evaluación (febrero), sin mirarla durante el entrenamiento:
#
# 1. **Referencia global:** predecir siempre la tasa de recetas altas en proteína del entrenamiento.
# 2. **Referencia por usuario:** la tasa histórica del usuario en entrenamiento (si no tiene historia, la global).
# 3. **Modelo base:** regresión logística con las variables de la sección 7, estandarizadas.
#
# Métricas: **AUC** (¿ordena mejor las comidas altas en proteína que las que no?), **log loss** y **Brier** (¿las probabilidades son correctas?).

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

FEATURES = ["kcal_sesiones_3h", "act_caminar", "act_correr", "act_bicicleta", "act_fuerza", "sesiones_7d",
            "minutos_sesion_7d", "comidas_14d", "hist_alta_prot_14d", "comidas_previas", "hist_alta_prot_total",
            "sin_historia", "hora_sin", "hora_cos", "fin_de_semana"]
train = dataset[dataset.particion == "entrenamiento"]
test = dataset[dataset.particion == "evaluacion"]

modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modelo.fit(train[FEATURES], train.alta_proteina)

p_global = pd.Series(tasa_train, index=test.index)
tasa_usuario = train.groupby("author_key").alta_proteina.mean()
p_usuario = test.author_key.map(tasa_usuario).fillna(tasa_train)
p_modelo = pd.Series(modelo.predict_proba(test[FEATURES])[:, 1], index=test.index)

def metricas(nombre, p):
    y = test.alta_proteina
    return dict(alternativa=nombre, auc=round(roc_auc_score(y, p), 3) if p.nunique() > 1 else 0.5,
                log_loss=round(log_loss(y, p.clip(1e-6, 1 - 1e-6)), 4), brier=round(brier_score_loss(y, p), 4))

resultados = pd.DataFrame([metricas("Referencia global (tasa de entrenamiento)", p_global),
                           metricas("Referencia por usuario (tasa histórica)", p_usuario),
                           metricas("Modelo base: regresión logística", p_modelo)])
print(f"Entrenamiento: {len(train):,} comidas | Evaluación: {len(test):,} comidas | tasa en evaluación: {test.alta_proteina.mean():.3f}")
resultados

# %%
coef = pd.Series(modelo[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
coef.round(3).to_frame("coeficiente (variables estandarizadas)")

# %% [markdown]
# ### 8.1 Registro del modelo
# Guardo junto al modelo qué versión de datos lo generó, sus variables, sus métricas y la fecha de entrenamiento. En la arquitectura final este registro
# lo hace MLflow; aquí lo dejo como JSON para que cualquier predicción se pueda rastrear a su modelo y a su dataset.

# %%
import pickle, datetime
MODEL_DIR = GOLD / "modelos" / f"alta_proteina_v1"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
with open(MODEL_DIR / "modelo.pkl", "wb") as f:
    pickle.dump(modelo, f)
registro = {
    "modelo": "alta_proteina", "version_modelo": "v1", "algoritmo": "LogisticRegression + StandardScaler",
    "entrenado_en": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "dataset": str(ruta_ds.relative_to(LAGO)), "sha256_dataset": version["sha256_dataset"],
    "fecha_corte": FECHA_CORTE, "features": FEATURES,
    "metricas_evaluacion": resultados.set_index("alternativa").to_dict("index"),
}
(MODEL_DIR / "registro.json").write_text(json.dumps(registro, indent=2, ensure_ascii=False))

# Las predicciones guardan la versión del modelo y del dataset: así se responde "¿qué generó esta predicción?"
pred = test[["comida_id", "author_key", "fecha_hora_utc"]].assign(
    prob_alta_proteina=p_modelo.round(4), version_modelo="v1", sha256_dataset=version["sha256_dataset"][:12])
escribir(pred, GOLD / "predicciones" / "alta_proteina_v1.parquet")
pred.head()

# %% [markdown]
# ## 9. E3 · Monitoreo: ¿cambió la población entre entrenamiento y evaluación?
# En operación compararía cada semana la distribución de las variables con la del entrenamiento usando el **PSI** (índice de estabilidad de la población).
# Regla práctica: < 0,1 estable; 0,1-0,25 vigilar; > 0,25 revisar y probablemente reentrenar. Además vigilaría la AUC semanal cuando lleguen las etiquetas
# (la receta elegida se conoce el mismo día) y la tasa de recetas altas en proteína.

# %%
import numpy as np
def psi(esperado, actual, bins=10):
    cortes = np.unique(np.quantile(esperado, np.linspace(0, 1, bins + 1)))
    if len(cortes) < 3:
        cortes = np.unique(np.concatenate([[-np.inf], np.unique(esperado), [np.inf]]))
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.histogram(esperado, cortes)[0] / len(esperado)
    a = np.histogram(actual, cortes)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))

monitoreo = pd.DataFrame([dict(variable=v, media_entrenamiento=round(train[v].mean(), 3), media_evaluacion=round(test[v].mean(), 3),
                               psi=round(psi(train[v].values, test[v].values), 4))
                          for v in ["kcal_sesiones_3h", "sesiones_7d", "minutos_sesion_7d", "comidas_14d", "comidas_previas",
                                    "hist_alta_prot_14d", "hist_alta_prot_total", "hora_sin"]])
monitoreo["estado"] = pd.cut(monitoreo.psi, [-1, 0.1, 0.25, 99], labels=["estable", "vigilar", "revisar"])
monitoreo

# %% [markdown]
# ## 10. Cierre
# El notebook corre de principio a fin y deja en `datos/lago/` las tres capas. Las reglas de calidad quedan en `silver/_calidad.parquet`,
# los registros rechazados en `silver/_cuarentena/` y las tablas para el recomendador en `gold/`. El análisis de escala y la discusión de Spark
# están en el informe.

# %%
for capa in (RAW, SILVER, GOLD):
    print(f"{capa.name:7s} {tam_mb(capa):8.1f} MB  {sum(1 for f in capa.rglob('*.parquet')):4d} archivos Parquet")
