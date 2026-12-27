# Vision Object Counter

[🇪🇸 Leer en español](README.md)

A desktop application for building a computer vision-based physical object counting system using classes defined by the user. It brings image acquisition, annotation, training, tracking, counting and historical records together in a single workflow.

## What problem was I trying to solve?

The idea grew out of a small business operation that required recurring physical object counts, both for inventory checks and throughout the working day. Manual counting not only takes time; it is easy to count something twice, confuse similar objects, or lose the record needed to compare quantities measured at different times.

My objective was to design a flexible tool that would not be limited to a particular product. A user should be able to register a class, collect their own samples with a camera, train a detector and then use it to count the objects it recognizes. I also wanted to make training accessible from computers without a dedicated GPU, which is why the workflow includes cloud export and trained-weight import.

This is a generalized portfolio edition of the project. It contains no operational data, images or internal information from the business that inspired it.

## Main features

| Module | Functionality |
|---|---|
| Capture | USB camera, pose guidance, manual or OpenCV-assisted burst capture. |
| Annotation | Custom classes, multiple bounding boxes, and a gallery for review, correction or rejection. |
| Dataset | YOLO-format annotations and group-based train/validation splitting. |
| Training | Ultralytics YOLO11n/YOLO11s, configurable profiles, CPU/GPU and fine-tuning from the active model. |
| Cloud workflow | Manual ZIP export of the dataset and parameters, GPU training notebook and checked result import. |
| Counting | Snapshot measurement of visible objects, or virtual line crossing using tracking IDs. |
| History | SQLite: date, time, session, class, quantity, tracking ID and direction; CSV export. |
| Storage | Sample backup and restoration, active model export and disk space management. |

## Architecture

```mermaid
flowchart LR
    A["USB camera"] --> B["Capture + annotation"]
    B --> C["Local samples"]
    C --> D["YOLO dataset<br/>grouped train / val"]
    D --> E["Local training"]
    D --> F["Manual ZIP + cloud GPU"]
    F --> G["Verified import"]
    E --> H["Active model"]
    G --> H
    A --> I["Asynchronous inference"]
    H --> I
    I --> J["Snapshot / line counting"]
    J --> K["SQLite + CSV"]
```

The interface is built with Python and Tkinter. OpenCV is used for image acquisition and template-based tracking during assisted capture, while NumPy and Pillow support image processing and the interface. Training and inference use Ultralytics YOLO and PyTorch. ByteTrack or BoT-SORT is used in line-counting mode.

| File | Responsibility |
|---|---|
| `app.py` | Interface, camera interaction and coordination of sampling, training, counting and history. |
| `capture.py`, `gallery.py` | Assisted tracking and annotation review. |
| `core.py` | Class registry, datasets, line-crossing logic and persistence. |
| `inference.py` | Asynchronous inference with latest-frame queues. |
| `train.py`, `training_engine.py` | Training configuration, transfer learning and fine-tuning. |
| `cloud_jobs.py`, `cloud_format.py`, `cloud_runner.py` | Portable job/result exchange, integrity checks and remote training execution. |
| `Vision_Training_Colab.ipynb` | Notebook for running exported jobs on a cloud GPU. |
| `storage.py` | Backup, export and recovery. |
| `demo.py`, `tests/` | Synthetic camera-free, model-free example and automated tests. |

### Engineering decisions

- Keeping entire capture bursts in either training or validation reduces the risk of overly optimistic evaluation due to near-identical images in both sets.
- A queue that retains the latest available frame prevents inference delays from accumulating in the interface. Frames may be skipped if the hardware is too slow.
- In line-counting mode, a deadband, repeated observations and intersection with a finite line segment help reduce spurious crossings. Each tracking ID is counted at most once per session; a tracking ID is not a permanent physical identity.
- Continued training preserves the compatible model architecture and order of classes, starting from active weights. It is a new fine-tuning run, not an exact resumption of an interrupted optimizer session.
- The previous active model is retained until new weights have been checked. A cloud result is matched to the exported job using job ID, SHA-256 hashes, options, labels and actual model class names.

## Running the project

### Dependency-free demonstration

With Python 3.12, from the repository root:

```bash
python app.py --demo
```

The demo uses synthetic trajectories of two types of components and a third object passing outside the counting line. It exercises the actual line counter and SQLite history. Expected output is one **Pieza A** (Part A), one **Pieza B** (Part B) and two events with timestamp, tracking ID and direction; temporary data is removed at exit. This is not a test of YOLO detection.

### Full application

Requirements: Python 3.12, Tkinter, an OpenCV-compatible camera, storage for datasets and weights, and the dependencies in `requirements.txt`. On Linux, you may need to install Tkinter through your system package manager. GPU training requires a compatible CUDA-enabled PyTorch installation.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Linux/macOS, where Tkinter and the required dependencies are available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The prototype was originally designed for Windows; it has not been validated on all operating systems. The interface remains in Spanish.

### Workflow

1. Connect a camera and add an object label such as "Pieza A".
2. Capture and review samples. Multiple bounding boxes may be drawn for different classes within the same image. The technical minimum is ten usable images for each class across at least two independent groups; a useful model requires an independently evaluated dataset with adequate diversity.
3. Choose a training profile (fast, balanced or detail), device and resolution. The first session may download a generic YOLO checkpoint. When adding classes, retain old and new samples for fine-tuning.
4. Train locally or export a cloud training job. Once a model is active, select the classes to count.
5. In snapshot mode, save a measurement of visible objects. In line mode, draw the segment, configure the direction and thresholds, and start detection.
6. Export measurements as CSV and evaluate real cases outside the training dataset.

### Optional remote training

1. In the **Entrenamiento** (Training) tab, configure the parameters and click **Exportar trabajo**. If you select continued training, the ZIP can include the previous weights along with images and labels.
2. Open `Vision_Training_Colab.ipynb` in Google Colab and select a GPU runtime.
3. Run the notebook, manually upload the exported ZIP and download `vision_training_result_<id>.zip`.
4. In the same installation that exported the job, select **Importar resultado**, verify the job and confirm activation. Retain the local manifests in `data/cloud_jobs`.
5. If you modify the local modules used by the notebook, regenerate its self-contained snapshot with `python tools/sync_colab.py`.

Images are not uploaded automatically. Use only your own or authorized images and weights, and verify the privacy of the destination before uploading a ZIP. Runtime, GPU access and quotas depend on the provider. Checkpoints from untrusted sources may contain executable serialized objects; never import them.

## Validation and limitations

```bash
python -m unittest discover -s tests -v
```

The tests cover annotation conversion, group-based splitting, unique crossings, tracking loss, history, backup/restoration, ZIP exchange, rejection of incorrect hashes or classes and consistency between the notebook and local source. When OpenCV is installed, an additional test exercises assisted tracking on synthetic pixels. Some training tests use mock weights.

The generalized edition passed all 25 automated tests in the preparation environment with OpenCV available, and the dependency-free demo was checked. The complete graphical interface, a physical camera, actual model training, inference accuracy and a GPU session on Colab have not been validated in that environment.

This is a prototype; it does not guarantee a particular accuracy. Results depend on samples, lighting, occlusions, perspective, object speed and hardware. No real-business metrics or identifiable data are provided. Inference, metrics and measurements should be validated with independent authorized data before operational use.

## Privacy and maintenance

No real datasets, trained weights, history, databases, logos, accounts or credentials are included. The application creates `data/` locally; keep it out of the repository. The `.gitignore` excludes common data, photos, checkpoints, backup packages and environment files. Do not migrate business data into a portfolio copy.

This project was developed iteratively with AI assistance to implement the design and functionality. Review dependency licensing before redistribution or commercial deployment, particularly the [Ultralytics license](https://www.ultralytics.com/license).
