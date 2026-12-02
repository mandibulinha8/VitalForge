# Vital Generator

Pipeline local para convertir presets `.vital` en un dataset, generar captions
en inglés con Qwen, entrenar un CVAE condicionado por texto y crear presets
nuevos. El generador no usa RAG ni selecciona presets existentes por similitud.

> Estado: los archivos generados tienen estructura Vital, pero la compatibilidad
> y la calidad sonora deben comprobarse cargándolos en la aplicación o plugin
> real de Vital.

## Flujo rápido

```text
presets .vital
  -> scan
  -> describe con Qwen
  -> ml-embed con un encoder semántico
  -> ml-prepare
  -> ml-train
  -> generate
  -> prueba manual en Vital
```

No ejecutes `ml-prepare` hasta que `describe` haya terminado todas las captions
`sonic-v2`.

## 0. Instalación

Abre PowerShell en la carpeta del proyecto:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[ml,dev]"
```

En sesiones posteriores:

```powershell
cd vital-generator
.venv\Scripts\Activate.ps1
vital-dataset --help
```

## 1. Añadir presets y registrar su procedencia

Copia los presets dentro de `data/raw/`. Puedes usar subcarpetas para separar
packs o autores:

```text
data/raw/
  pack-a/
  pack-b/
```

Crea la configuración de procedencia la primera vez:

```powershell
Copy-Item data/sources.example.json data/sources.json
```

Edita `data/sources.json` y registra el origen, licencia y permiso de
entrenamiento de cada colección. No redistribuyas presets, samples o wavetables
si su licencia no lo permite.

## 2. Escanear los presets

```powershell
vital-dataset scan data/raw `
  --sources data/sources.json `
  --output data/processed/presets.jsonl `
  --errors data/processed/scan-errors.json
```

Se generan:

- `presets.jsonl`: controles, modulaciones, etiquetas y metadatos;
- `scan-errors.json`: archivos vacíos, corruptos o incompatibles.

Revisa los errores:

```powershell
Get-Content data/processed/scan-errors.json
```

Si añades más presets en el futuro, vuelve a ejecutar `scan` y después
`describe`. La caché identifica los presets sin cambios mediante
`content_hash`.

## 3. Generar captions humanas con Qwen

Inicia llama.cpp o LM Studio con una API compatible con OpenAI. En los ejemplos
se usa `http://127.0.0.1:8080`. Sustituye `--model` por el identificador exacto
publicado por tu servidor.

Para procesar el dataset completo:

```powershell
vital-dataset describe data/processed/presets.jsonl `
  --cache data/processed/described.jsonl `
  --base-url http://127.0.0.1:8080 `
  --model "C:\models\RVN-IQ3_M-multilingual.gguf" `
  --output data/processed/described-next.jsonl `
  --errors data/processed/description-errors-next.json `
  --timeout 120
```

Las captions `sonic-v2` usan lenguaje de músico: timbre, peso, textura,
movimiento, espacio, género y uso musical. No enumeran osciladores, rutas de
modulación ni cadenas de efectos.

El comando guarda un checkpoint después de cada preset. Si Qwen se bloquea o
detienes el proceso con `Ctrl+C`, ejecuta exactamente el mismo comando. También
se usa automáticamente el archivo existente en `--output`; las captions ya
terminadas aparecerán como `cached:`.

No cambies `--model` entre reanudaciones. El identificador del modelo y la
versión de caption forman parte de la clave de caché.

Para probar solo tres presets:

```powershell
vital-dataset describe data/processed/presets.jsonl `
  --base-url http://127.0.0.1:8080 `
  --model "C:\models\RVN-IQ3_M-multilingual.gguf" `
  --limit 3 `
  --output data/processed/described-sample.jsonl `
  --errors data/processed/description-errors-sample.json
```

Precauciones:

- no vuelvas a ejecutar `scan` mientras `describe` esté trabajando;
- no lances dos procesos `describe` sobre el mismo `--output`;
- conserva una copia del dataset terminado antes de cambiar el formato de las
  captions;
- sin audio renderizado, Qwen se basa en el nombre y las etiquetas del preset,
  no escucha realmente el sonido.

Cuando termine, revisa los fallos:

```powershell
Get-Content data/processed/description-errors-next.json
```

El resumen final debe indicar que todas las descripciones fueron generadas. Si
queda algún `fallback`, ejecuta de nuevo el mismo comando: los fallbacks no se
consideran captions completas y se intentarán otra vez.

## 4. Calcular embeddings semánticos

Usa un modelo dedicado de embeddings, separado de Qwen. Con `llama-server`,
inícialo en otro puerto (por ejemplo 8081):

```powershell
llama-server.exe `
  --model "C:\models\bge-small-en-v1.5.gguf" `
  --embedding `
  --pooling cls `
  --port 8081
```

El modelo debe ser un encoder de embeddings, no un modelo de chat. Después:

```powershell
vital-dataset ml-embed data/processed/described-next.jsonl `
  --base-url http://127.0.0.1:8081 `
  --model "C:\models\bge-small-en-v1.5.gguf" `
  --output data/processed/embedded-v3.jsonl `
  --timeout 120
```

`ml-embed` normaliza y guarda cada vector, reutiliza por `content_hash` los que
ya existan en `embedded-v3.jsonl` y puede reanudarse ejecutando el mismo comando.
Para entrenar y generar debes utilizar exactamente el mismo modelo de
embeddings. El servidor expone `/v1/embeddings`, la API compatible con OpenAI
documentada por llama.cpp.

## 5. Preparar el dataset del modelo v4

Este paso se detiene si falta alguna caption `sonic-v2`, evitando entrenar con
las descripciones técnicas iniciales:

```powershell
vital-dataset ml-prepare data/processed/embedded-v3.jsonl `
  --profile data/processed/ml-profile-bass-v5.json `
  --matrix data/processed/training-bass-v5.npz `
  --skip-incomplete-captions `
  --category bass
```

Genera:

- `ml-profile-v4.json`: tipos oficiales, rangos, clases, módulos, categorías,
  tags y plantilla estructural;
- `training-v4.npz`: matrices tipadas de presets y condiciones.

Si faltan captions, vuelve al paso 3. Si faltan embeddings o proceden de modelos
distintos, vuelve al paso 4.

Para excluir unas pocas captions que no sean `sonic-v2`, sin entrenar con ellas,
añade `--skip-incomplete-captions` a `ml-prepare`. La protección permanece activa
por defecto.

Crea el catálogo bass-only de recursos estructurales:

```powershell
vital-dataset ml-resources data/processed/embedded-v3.jsonl `
  --preset-root data/raw `
  --output data/processed/bass-resources-v2.json
```

El catálogo permite elegir wavetables y LFO por embedding sin copiar los
controles de un preset completo.

Entrena las dos proyecciones del selector (una para wavetables y otra para LFO)
con las asociaciones reales conservadas en el catálogo:

```powershell
vital-dataset ml-resource-train data/processed/bass-resources-v2.json `
  --checkpoint models/bass-resource-selector-v1.pt `
  --epochs 200 `
  --seed 42
```

## 6. Entrenar el modelo bass v8

```powershell
New-Item -ItemType Directory -Force models

vital-dataset ml-train data/processed/training-bass-v5.npz `
  --checkpoint models/vital-generator-bass-v9-guidance.pt `
  --epochs 300
```

Valores predeterminados:

- latente de 64 dimensiones;
- 15 % de los datos para validación;
- `kl-beta` de `0.01` con calentamiento gradual;
- `free-bits` de `0.05` por dimensión y margen de diversidad de `0.02`;
- peso auxiliar de etiquetas de `0.1`.
- early stopping con paciencia de 50 épocas y mejora mínima de `0.0001`.

La categoría y los tags son condiciones explícitas. El texto usa embeddings
semánticos reales. El encoder usa bloques residuales y el decoder tiene heads
separados por módulo. La loss usa BCE para estados binarios y presencia de
modulaciones, CrossEntropy para parámetros `kIndexed`, Smooth L1 para valores
continuos y una tarea auxiliar para conservar las etiquetas. Las cantidades de
modulación se predicen separadas de la existencia de cada ruta.

Al terminar se crean:

- `models/vital-generator-v4.pt`;
- `models/vital-generator-v4-loss.svg`, con entrenamiento y validación.

Configuración avanzada opcional:

```powershell
vital-dataset ml-train data/processed/training-v4.npz `
  --checkpoint models/vital-generator-v4.pt `
  --epochs 300 `
  --latent-dim 64 `
  --validation-fraction 0.15 `
  --kl-beta 0.01 `
  --label-weight 0.1 `
  --subtype-weight 0.5 `
  --contrastive-weight 0.2 `
  --semantic-temperature 0.07 `
  --guidance-weight 0.3 `
  --guidance-margin 0.2 `
  --free-bits 0.05 `
  --latent-cycle-weight 0.05 `
  --diversity-weight 0.5 `
  --diversity-target 0.02 `
  --active-unit-weight 1.0 `
  --patience 50 `
  --min-delta 0.0001 `
  --seed 42 `
  --plot models/vital-generator-v4-loss.svg
```

Los checkpoints y perfiles v1/v2/v3 no son compatibles con v4.

## 7. Generar presets desde texto

```powershell
vital-dataset generate "dark aggressive neuro bass with a metallic growl and evolving movement" `
  --checkpoint models/vital-generator-bass-v9-guidance.pt `
  --profile data/processed/ml-profile-bass-v5.json `
  --embedding-base-url http://127.0.0.1:8081 `
  --embedding-model "C:\models\embedding-model.gguf" `
  --template-root data/raw `
  --resources data/processed/bass-resources-v2.json `
  --resource-selector models/bass-resource-selector-v1.pt `
  --count 8 `
  --temperature 0.8 `
  --seed 42 `
  --guidance 1.25 `
  --output generated-v8/
```

Los archivos aparecerán como `generated-v8/generated-001.vital`, etc. El
servidor de embeddings debe estar encendido también durante la generación.

La temperatura controla la variación:

- `0.5–0.7`: resultados más conservadores y parecidos;
- `0.8–1.0`: equilibrio normal;
- más de `1.0`: mayor diversidad y más riesgo de incoherencia.

## 8. Probar y evaluar en Vital

Carga manualmente los `.vital` de `generated-v8/` en la aplicación o plugin
real de Vital. Comprueba:

- que Vital abre el archivo sin indicar corrupción;
- que la categoría solicitada se reconoce auditivamente;
- que los presets no son silenciosos;
- que los resultados son distintos pero coherentes;
- que osciladores, filtros, envolventes, efectos y modulaciones son válidos.

Una loss baja no demuestra por sí sola que el sonido sea bueno ni que el texto
controle el resultado. La validación y la escucha en Vital son necesarias.

## Renderizado y evaluación acústica

Instala las dependencias y localiza `Vital.vst3`:

```powershell
pip install -e ".[audio,audio-eval]"
```

Renderiza una carpeta de presets con MIDI y duración controlados, y genera sus
métricas acústicas:

```powershell
vital-dataset render-folder benchmark-baseline-v9 `
  --plugin "C:\Program Files\Common Files\VST3\Vital.vst3" `
  --audio-root data/audio-eval/baseline-v9 `
  --plan data/processed/baseline-v9-render-plan.jsonl `
  --report data/processed/baseline-v9-render-report.json

vital-dataset audio-report data/audio-eval/baseline-v9 `
  --output data/processed/baseline-v9-audio-report.json
```

Evalúa si CLAP reconoce el subtipo solicitado:

```powershell
vital-dataset clap-evaluate `
  --audio-root data/audio-eval/baseline-v9 `
  --benchmark benchmark-baseline-v9/benchmark.json `
  --output data/processed/baseline-v9-clap-report.json
```

Crea una hoja ciega y puntúa cada WAV del 1 al 5 sin abrir antes la clave:

```powershell
vital-dataset listening-pack `
  --audio-root data/audio-eval/baseline-v9 `
  --benchmark benchmark-baseline-v9/benchmark.json `
  --output-dir evaluation/baseline-v9-listening `
  --seed 42
```

Rellena `evaluation/baseline-v9-listening/LISTENING.md`. La correspondencia real
con prompt y subtipo está separada en `answer-key.json` para evitar sesgos.

Cuando termines de puntuar, cruza la escucha con CLAP:

```powershell
vital-dataset listening-report evaluation/baseline-v9-listening/LISTENING.md `
  --answer-key evaluation/baseline-v9-listening/answer-key.json `
  --clap-report data/processed/baseline-v9-clap-report.json `
  --output evaluation/baseline-v9-listening/report.json
```

En el baseline v9, la escucha encontró 3 audios silenciosos y una calidad media
de 1,97/5. El subtipo fue reconocido por la persona en el 93,3 % de los audios
audibles, frente al 16,7 % de CLAP. Sus márgenes tampoco correlacionaron con la
correspondencia percibida (`r = -0,17`), así que CLAP no debe usarse todavía como
selector principal de candidatos.

Ordena una tanda ya renderizada combinando filtros acústicos, una señal semántica
secundaria y diversidad entre finalistas:

```powershell
vital-dataset rank-candidates `
  --benchmark candidates-bass-v9/benchmark.json `
  --audio-report data/processed/candidates-bass-v9-audio-report.json `
  --clap-report data/processed/candidates-bass-v9-clap-report.json `
  --output data/processed/candidates-bass-v9-ranking.json `
  --top 3
```

Los candidatos silenciosos, excesivamente ruidosos o acústicamente incompatibles
con el subtipo se descartan antes del ranking. CLAP aporta solo un 10 % porque su
correlación con la evaluación humana del baseline fue insuficiente.

## Comparación de baselines

La comparación ciega entre vecino real, perturbación controlada, CVAE directo y
CVAE con ranking favoreció la perturbación: 2 resultados buenos de 3. El CVAE
directo obtuvo 3 malos de 3 y el CVAE con ranking, 2 malos y 1 flojo. Por tanto,
el límite principal es la generación del CVAE y no el orden de candidatos.

El experimento usa `vital-generator-bass-v10-train-only.pt`, entrenado únicamente
con el split `train`. Los presets y resultados están en `comparison-baselines-v1/`
y `evaluation/comparison-baselines-v1/`.

La auditoría posterior de 18 captions confirmó que las descripciones representan
el sonido percibido. Los presets originales obtuvieron una media de 7,06/10,
frente a la baja calidad de las salidas generadas. Esto descarta las captions como
causa principal y sitúa el cuello de botella en la generación del CVAE.

## Recuperar bases para perturbación

La búsqueda usa únicamente el split indicado, filtra el subtipo solicitado y
evita repetir familia, contenido o estado de parámetros. También aplica MMR para
que las cinco bases no sean variantes semánticamente idénticas:

```powershell
vital-dataset retrieve-bases "aggressive neuro bass with metallic movement" `
  --dataset data/splits/bass-v1/train.jsonl `
  --embedding-model "C:\models\embedding-model.gguf" `
  --count 5 `
  --output data/processed/retrieval-neuro-v1.json
```

El manifiesto conserva hashes, similitudes y procedencia. No copia ni redistribuye
los presets originales.

## Generar mutaciones controladas

El motor modifica únicamente módulos activos y usa los tipos y rangos guardados
en el perfil. Conserva estados `on/off`, rutas de modulación y recursos embebidos:

```powershell
vital-dataset mutate "data/raw/BASE.vital" `
  --profile data/processed/ml-profile-bass-v6-train.json `
  --intensity medium `
  --count 8 `
  --seed 42 `
  --output-dir generated-mutations
```

Intensidades disponibles:

- `soft`: dos bloques, cambios pequeños;
- `medium`: tres bloques y transformación moderada;
- `strong`: hasta cinco bloques y cambios amplios.

Cada carpeta contiene `mutations.json` con la base, semilla, bloques, valores
anteriores y nuevos, deltas normalizados y fuente de cada rango.

## Medir novedad y diversidad

Compara estados normalizados completos —controles continuos, binarios,
categorías y modulaciones— y selecciona variantes suficientemente separadas:

```powershell
vital-dataset novelty "data/raw/BASE.vital" generated-mutations `
  --profile data/processed/ml-profile-bass-v6-train.json `
  --min-source-distance 0.0005 `
  --min-pairwise-distance 0.00025 `
  --top 8 `
  --output data/processed/mutation-novelty.json
```

El informe incluye L1, RMS, fracción modificada, distancia por módulo, igualdad
estructural y motivos de rechazo. Estos umbrales excluyeron las variantes suaves
del experimento inicial y conservaron las medias y fuertes. La distancia de
parámetros no sustituye la evaluación acústica de las siguientes tareas.

## Renderizar y filtrar mutaciones

Renderiza todas las variantes con Vital, aplica la selección diversa anterior y
descarta artefactos acústicos antes de ordenar por calidad y novedad:

```powershell
vital-dataset screen-mutations generated-mutations `
  --plugin "C:\Program Files\Common Files\VST3\Vital.vst3" `
  --audio-root data/audio-eval/generated-mutations `
  --novelty-report data/processed/mutation-novelty.json `
  --top 8 `
  --output data/processed/mutation-selection.json
```

El filtro detecta silencio, nivel inútil, clipping grave, combinación de ruido
plano con exceso de agudos y tonos agudos estrechos persistentes. Esta última
métrica es una alerta acústica conservadora y debe validarse mediante escucha;
no se considera un sustituto de la evaluación humana.

## Resultado de la validación final

La prueba ciega cualitativa comparó la base recuperada, mutaciones suaves, medias
y fuertes, y el CVAE limpio. Los tres CVAE produjeron ruido explotado. Las
mutaciones suaves y medias conservaron perceptivamente el mismo wobble que la
base. Entre las tres fuertes, solo una se consideró una base de neuro aprovechable
y todavía requería edición.

La conclusión es negativa pero útil: la distancia de parámetros no garantiza
novedad perceptiva, y la recuperación de una sola base mediocre limita todas sus
variantes. El sistema actual es un baseline experimental, no un generador de
presets terminados ni suficientemente originales.

## Añadir presets nuevos y reentrenar

```text
1. Copiar nuevos .vital a data/raw/
2. Actualizar data/sources.json
3. Ejecutar scan
4. Ejecutar describe con el mismo modelo y caché
5. Esperar a que todas las captions sean sonic-v2
6. Ejecutar ml-embed
7. Ejecutar ml-prepare
8. Ejecutar ml-train
9. Generar y probar en Vital
```

Cada ejecución de `ml-prepare` reconstruye los rangos y condiciones usando el
dataset completo. `ml-train` crea actualmente un modelo desde cero; todavía no
hay un comando de fine-tuning incremental.

## Benchmark reproducible y validación

Genera seis subtipos con tres seeds fijas y guarda los informes:

```powershell
vital-dataset benchmark `
  --checkpoint models/vital-generator-bass-v9-guidance.pt `
  --profile data/processed/ml-profile-bass-v5.json `
  --resources data/processed/bass-resources-v2.json `
  --resource-selector models/bass-resource-selector-v1.pt `
  --embedding-model "C:\models\embedding-model.gguf" `
  --seeds 42 43 44 `
  --output benchmark-baseline-v9
```

Valida un preset o una carpeta:

```powershell
vital-dataset validate benchmark-baseline-v9 `
  --profile data/processed/ml-profile-bass-v5.json `
  --report benchmark-baseline-v9/validation-cli.json
```

El validador detecta JSON corrupto, NaN, valores fuera del perfil, fuentes
silenciosas, modulaciones inválidas y estados duplicados.

## Split sin leakage

```powershell
vital-dataset ml-split data/processed/embedded-v3.jsonl `
  --output-dir data/splits/bass-v1 `
  --seed 42 `
  --ratios 0.7 0.15 0.15
```

El split agrupa por familia normalizada, `content_hash` y `parameter_hash`. Usa
solo `train.jsonl` para crear el perfil, matriz y catálogo del próximo modelo:

```powershell
vital-dataset ml-prepare data/splits/bass-v1/train.jsonl `
  --profile data/processed/ml-profile-bass-v6-train.json `
  --matrix data/processed/training-bass-v6-train.npz `
  --category bass

vital-dataset ml-resources data/splits/bass-v1/train.jsonl `
  --preset-root data/raw `
  --output data/processed/bass-resources-v3-train.json
```

## Dataset jerárquico reversible

Exporta cada split en bloques de estructura global, osciladores, filtros,
movimiento, modulación, efectos y recursos:

```powershell
vital-dataset hierarchical-export `
  --split-dir data/splits/bass-v1 `
  --preset-root data/raw `
  --output-dir data/hierarchical/bass-v1
```

El comando exige una reconstrucción JSON idéntica para cada preset y vuelve a
comprobar que no exista leakage entre splits. Genera `train.jsonl`,
`validation.jsonl`, `test.jsonl`, `manifest.json` y `train-constraints.json`.
Este último contiene únicamente los rangos continuos y valores indexados
observados en `train`; validación y test nunca amplían los límites del modelo.

## Corpus de audio jerárquico

Renderiza los tres splits con el mismo MIDI y une las métricas acústicas con la
identidad, texto, etiquetas, embedding y referencia jerárquica de cada preset:

```powershell
vital-dataset audio-corpus `
  --hierarchical-dir data/hierarchical/bass-v1 `
  --preset-root data/raw `
  --plugin "C:\Program Files\Common Files\VST3\Vital.vst3" `
  --audio-root data/audio-corpus/bass-v1 `
  --output-dir data/audio-corpus/bass-v1-metadata `
  --sample-rate 48000 `
  --target-peak-dbfs -1
```

Añade `--reuse-audio` para reanudar una ejecución. Los WAV se atenúan, sin hard
clipping, hasta un máximo de −1 dBFS; el pico anterior y la ganancia aplicada se
conservan en los metadatos. Se calculan métricas de nivel, espectro, dinámica,
movimiento, estéreo, ruido tonal y silencio. Este corpus no usa CLAP.

## Experimento oracle por bloques

Entrena un tronco condicionado común con cabezas continuas separadas por bloque y
una cabeza discreta para recursos. Solo se usa `train` para ajustar los pesos:

```powershell
vital-dataset oracle-train `
  --train data/hierarchical/bass-v1/train.jsonl `
  --validation data/hierarchical/bass-v1/validation.jsonl `
  --checkpoint models/oracle-block-v1.pt `
  --epochs 200
```

Sustituye por separado cada bloque de 20 presets de validación y después acumula
las sustituciones hasta generar todos los bloques:

```powershell
vital-dataset oracle-experiment `
  --checkpoint models/oracle-block-v1.pt `
  --validation data/hierarchical/bass-v1/validation.jsonl `
  --plugin "C:\Program Files\Common Files\VST3\Vital.vst3" `
  --output-dir evaluation/oracle-progressive-v1 `
  --count 20
```

El checkpoint incluye los rangos de `train` y el catálogo de recursos aprendido;
la inferencia no abre el dataset. Este experimento tampoco usa CLAP.

### Generación asistida desde un prompt

El modo de mayor calidad conserva del preset base la estructura, osciladores,
filtros y modulación, y genera movimiento, recursos y efectos desde texto:

```powershell
vital-dataset assisted-generate "data/raw/mi-base.vital" `
  --prompt "dark aggressive neuro bass with metallic movement" `
  --checkpoint models/oracle-block-v1.pt `
  --embedding-base-url http://127.0.0.1:8081 `
  --embedding-model "C:\models\embedding-model.gguf" `
  --output generated/assisted-neuro.vital
```

El servidor de embeddings debe usar el mismo modelo de 384 dimensiones empleado
al crear el dataset. La inferencia carga únicamente el preset base, el checkpoint
y el servidor de embeddings; no consulta el dataset.

Prepara la escucha ciega, incluyendo los originales correspondientes:

```powershell
vital-dataset oracle-listening-pack `
  --results evaluation/oracle-progressive-v1/results.jsonl `
  --corpus-dir data/audio-corpus/bass-v1-metadata `
  --output-dir evaluation/oracle-progressive-v1/listening
```

Completa `LISTENING-01.md` hasta `LISTENING-12.md` sin abrir
`answer-key.json`. Después calcula la decisión absoluta:

```powershell
vital-dataset oracle-listening-report `
  evaluation/oracle-progressive-v1/listening `
  --output evaluation/oracle-progressive-v1/human-report.json
```

## Tests

```powershell
pytest
ruff check src tests
```

## Ejecutar sin activar el entorno

```powershell
.\.venv\Scripts\vital-dataset.exe --help
```

Los presets originales, audios, datasets procesados, modelos y generaciones se
mantienen fuera de Git mediante `.gitignore`.
