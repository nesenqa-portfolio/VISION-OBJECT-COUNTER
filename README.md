# Vision Object Counter

[🇬🇧 Read in English](README.en.md)

Aplicación de escritorio para construir un sistema de conteo de objetos físicos mediante visión computacional, entrenado con clases definidas por el propio usuario. Integra adquisición de imágenes, anotación, entrenamiento, seguimiento, conteo y registro histórico en un solo flujo de trabajo.

## ¿Qué problema buscaba solucionar?

La idea nace de una operación de un negocio pequeño en la que se requieren conteos recurrentes de objetos físicos, tanto al verificar existencias como durante el trabajo diario. Hacerlo manualmente no solo toma tiempo; también es fácil contar algo dos veces, confundir objetos similares o no dejar un registro que permita comparar las cantidades medidas en distintos momentos.

Mi objetivo fue diseñar una herramienta flexible, de modo que no estuviera limitada a un producto en particular. Un usuario debe poder registrar una nueva clase, generar sus propias muestras mediante una cámara, entrenar un detector y utilizarlo posteriormente para contar los objetos que reconoce. A su vez, quería facilitar el entrenamiento desde una computadora sin GPU dedicada, por lo que incorporé un flujo de exportación a la nube y posterior importación de pesos.

Esta es una versión genérica del proyecto para portafolio: no contiene información, imágenes ni datos operativos del negocio que motivó su desarrollo.

## Funcionalidades principales

| Módulo | Funcionalidad |
|---|---|
| Captura | Cámara USB, instrucciones de pose, captura manual o ráfagas asistidas con OpenCV. |
| Anotación | Etiquetas personalizadas, recuadros múltiples y galería para revisar, corregir o descartar muestras. |
| Dataset | Anotaciones en formato YOLO y separación de entrenamiento/validación por grupos de captura. |
| Entrenamiento | Ultralytics YOLO11n/YOLO11s, perfiles configurables, CPU o GPU y fine-tuning a partir del modelo activo. |
| Nube | Exportación manual del dataset y parámetros a ZIP, notebook para GPU y validación del resultado al importarlo. |
| Conteo | Medición de objetos visibles en una imagen o conteo de cruces de una línea virtual mediante IDs de seguimiento. |
| Historial | SQLite: fecha, hora, sesión, clase, cantidad, ID de seguimiento y dirección; exportación CSV. |
| Almacenamiento | Respaldos y restauración de muestras, exportación de modelos activos y gestión de espacio en disco. |

## Arquitectura

```mermaid
flowchart LR
    A["Cámara USB"] --> B["Captura + anotación"]
    B --> C["Muestras locales"]
    C --> D["Dataset YOLO<br/>train / val por grupos"]
    D --> E["Entrenamiento local"]
    D --> F["ZIP manual + GPU en nube"]
    F --> G["Importación verificada"]
    E --> H["Modelo activo"]
    G --> H
    A --> I["Inferencia asíncrona"]
    H --> I
    I --> J["Conteo muestral / por línea"]
    J --> K["SQLite + CSV"]
```

La interfaz se construye en Python y Tkinter. OpenCV se utiliza para adquisición de imágenes y seguimiento por similitud en la captura asistida; NumPy y Pillow apoyan el procesamiento y la interfaz. El entrenamiento e inferencia utilizan Ultralytics YOLO y PyTorch. ByteTrack o BoT-SORT se utilizan en modo conteo por línea.

| Archivo | Responsabilidad |
|---|---|
| `app.py` | Interfaz, interacción con cámara y coordinación de muestras, entrenamiento, conteo e historial. |
| `capture.py`, `gallery.py` | Seguimiento asistido y revisión de anotaciones. |
| `core.py` | Etiquetas, datasets, lógica de cruce de línea y persistencia. |
| `inference.py` | Inferencia asíncrona con cola de fotogramas recientes. |
| `train.py`, `training_engine.py` | Configuración y entrenamiento transferido/fine-tuning. |
| `cloud_jobs.py`, `cloud_format.py`, `cloud_runner.py` | Intercambio portable de trabajos y resultados, verificación de integridad y ejecución de entrenamiento remoto. |
| `Vision_Training_Colab.ipynb` | Cuaderno para ejecutar trabajos en una GPU en la nube. |
| `storage.py` | Respaldo, exportación y recuperación. |
| `demo.py`, `tests/` | Ejemplo sintético sin cámara ni IA y pruebas automatizadas. |

### Decisiones de ingeniería

- Separar las ráfagas completas entre conjuntos de entrenamiento y validación reduce el riesgo de una evaluación artificialmente optimista por imágenes casi idénticas.
- Mediante una cola que conserva el fotograma más reciente, la inferencia evita que se acumulen retrasos en la interfaz. Esto puede implicar omitir fotogramas si el hardware es lento.
- En el conteo por línea, una zona muerta, confirmación de observaciones y comprobación de intersección con un segmento finito reducen cruces espurios. Cada ID se cuenta como máximo una vez en una sesión; un ID de tracking no equivale a una identidad física permanente.
- La continuación del entrenamiento conserva la arquitectura compatible y el orden de clases, y parte de los pesos activos. Es un nuevo ajuste de parámetros, no una reanudación exacta del optimizador de una sesión interrumpida.
- La aplicación mantiene el modelo activo anterior hasta que el nuevo peso sea verificado. El resultado en nube se vincula al trabajo exportado mediante ID de trabajo, hashes SHA-256, opciones, etiquetas y nombres reales del modelo.

## Ejecutar

### Demostración sin dependencias

Con Python 3.12, desde la raíz del repositorio:

```bash
python app.py --demo
```

Con trayectorias sintéticas de dos tipos de piezas y un tercer objeto que pasa fuera de la línea, el demo utiliza el contador y el registro SQLite reales. La salida esperada es una unidad de **Pieza A**, una de **Pieza B** y dos eventos con fecha, ID y dirección; los datos temporales se eliminan al salir. No es una prueba del detector YOLO.

### Aplicación completa

Requisitos: Python 3.12, Tkinter, cámara compatible con OpenCV, espacio para datasets/pesos y dependencias en `requirements.txt`. En Linux, puede ser necesario instalar Tkinter del sistema. El entrenamiento GPU requiere PyTorch con CUDA compatible.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Linux/macOS, donde estén disponibles Tkinter y las dependencias para el equipo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Este proyecto se planteó originalmente para Windows. No se ha validado en todos los sistemas operativos.

### Flujo de uso

1. Conectar una cámara e ingresar una etiqueta de objeto; por ejemplo, "Pieza A".
2. Capturar y revisar las muestras. Se pueden dibujar cajas múltiples si hay distintas clases en el mismo encuadre. El mínimo técnico por clase es de diez imágenes útiles distribuidas en dos grupos independientes, pero la cantidad y diversidad necesarias para un modelo útil deben determinarse mediante pruebas.
3. Elegir el perfil de entrenamiento (rápido, equilibrado o detalle), el dispositivo y la resolución. La primera sesión puede descargar pesos genéricos YOLO. Al añadir clases, mantener muestras antiguas y nuevas para el fine-tuning.
4. Entrenar localmente o exportar un trabajo para entrenar en la nube. Cuando exista un modelo activo, seleccionar las clases que se desean contar.
5. En modo muestral, guardar una medición de objetos visibles; en modo línea, dibujar el segmento, configurar sentido y umbrales, e iniciar la detección.
6. Exportar un CSV de las mediciones y evaluar casos reales fuera del conjunto de entrenamiento.

### Entrenamiento remoto opcional

1. En la pestaña **Entrenamiento**, configura los parámetros y pulsa **Exportar trabajo**. El ZIP puede contener imágenes, etiquetas y pesos previos si se seleccionó continuación.
2. Abre `Vision_Training_Colab.ipynb` en Google Colab y selecciona GPU.
3. Ejecuta el cuaderno, carga manualmente el ZIP exportado y descarga `vision_training_result_<id>.zip`.
4. En la misma instalación que exportó, pulsa **Importar resultado**, verifica el trabajo y confirma la activación. Guarda los manifiestos locales en `data/cloud_jobs`.
5. Si modificas los módulos locales que usa el cuaderno, regenera su copia auto-contenida con `python tools/sync_colab.py`.

No se suben imágenes automáticamente. Usa solo imágenes y pesos propios o autorizados; comprueba el destino de privacidad antes de cargar un ZIP. El tiempo, GPU y cuotas disponibles dependen del proveedor. Los checkpoints de fuentes no confiables pueden contener objetos serializados ejecutables; nunca los importes.

## Validación y límites

```bash
python -m unittest discover -s tests -v
```

Las pruebas verifican conversiones de anotaciones, particiones agrupadas, cruces únicos, pérdida de seguimiento, historial, archivo/restauración, intercambio ZIP, rechazo de hashes o clases incorrectas y consistencia del cuaderno con los módulos locales. Con OpenCV instalado se prueba además el seguimiento asistido sobre píxeles sintéticos. Parte de las pruebas de entrenamiento utiliza pesos simulados.

La edición genérica supera las 25 pruebas automatizadas en el entorno de preparación con OpenCV disponible y se comprobó el demo sin dependencias. La interfaz gráfica completa, una cámara física, el entrenamiento real, la precisión de inferencia y la sesión GPU en Colab no se han validado en ese entorno.

El sistema es un prototipo, no garantiza una precisión determinada. La calidad depende de las muestras, iluminación, oclusiones, perspectiva, velocidad de los objetos y hardware disponible. No se presentan métricas de un negocio real ni datos que permitan identificarlo. El procesamiento de inferencia, métricas y registros debe verificarse con datos independientes y autorizados antes de cualquier uso operativo.

## Privacidad y mantenimiento

No se incluye ningún dataset, peso entrenado, historial, base de datos, logotipo, cuenta ni credencial real. La carpeta `data/` se crea localmente y debe permanecer fuera del repositorio. El archivo `.gitignore` excluye datos, imágenes, checkpoints, copias de seguridad y archivos de entorno comunes. No migres datos de una instalación de negocio a una copia destinada al portafolio.

El proyecto se desarrolló iterativamente con asistencia de IA para concretar el diseño y las funcionalidades. Antes de redistribuir dependencias o realizar una implantación comercial, revisa sus licencias, especialmente la [licencia de Ultralytics](https://www.ultralytics.com/license).
