	

# Face Recognition GUI

A local desktop application for collecting face images, training an OpenCV LBPH face recognizer, and checking a live webcam feed. Optional tools estimate facial expression, age range, and gender class.

## Features

- Tkinter desktop interface
- Webcam face capture and per-subject LBPH training
- Live face verification
- Optional emotion and age/gender estimates

## How it works

## Screenshots

| Home                                                         | Enrollment                                                         | Identity check                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| ![Home screen](<accet/Screenshot%202026-11-28%20122626.png>) | ![Enrollment screen](<accet/Screenshot%202026-11-28%20122643.png>) | ![Identity check screen](<accet/Screenshot%202026-11-28%20122711.png>) |

| Emotion recognition                                                  | Age and gender estimate                                                  | Emotion recognition preview                                                  |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| ![Emotion recognition](<accet/Screenshot%202026-11-28%20131523.png>) | ![Age and gender estimate](<accet/Screenshot%202026-11-28%20131632.png>) | ![Emotion recognition preview](<accet/Screenshot%202026-11-28%20131729.png>) |


### User workflow

```mermaid
flowchart LR
    A[Launch GUI] --> B[Enroll subject]
    B --> C[Capture face images]
    C --> D[Train LBPH classifier]
    D --> E[Select subject]
    E --> F[Verify with webcam]
```

### Application components

```mermaid
flowchart TD
    GUI[Tkinter GUI]
    GUI --> Capture[Webcam capture]
    Capture --> Dataset[(Local face dataset)]
    Dataset --> Trainer[LBPH trainer]
    Trainer --> Classifier[(Local classifier)]
    Classifier --> Verify[Live identity verification]
    GUI --> Optional[Optional predictions]
    Optional --> Emotion[Emotion model]
    Optional --> Demographic[Age and gender models]
    Download[Model downloader] --> Emotion
    Download --> Demographic
```


## Requirements

- Windows 10/11
- 64-bit Python 3.11 recommended (Python 3.10 also supported)
- Webcam and Windows desktop camera permission

## Install

Open PowerShell in the project folder and create the virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python.exe .\app-gui.py
```

In the GUI, enroll a subject, capture face images, train the model, then select the subject from **Verify Identity**. Press **q** or **Esc** in a webcam preview to close it.

## Optional emotion, age, and gender models

Download model files into the local `data\models` folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
.\.venv\Scripts\python.exe .\download_models.py
```

Restart the GUI when setup finishes. The emotion feature requires TensorFlow. Age and gender predictions are approximate classifications, not reliable identity or demographic verification.

## Local data and Git safety

Face images, enrolled names, trained classifiers, and downloaded model weights can contain sensitive data or large binary files. They stay local and are excluded from Git by `.gitignore`:

- `data/` — captured faces, trained classifiers, and model files
- `nameslist.txt` — enrolled subject names
- Model weight files, logs, caches, virtual environments, and generated output
- Unused legacy images `2.png`, `end.png`, and `homepagepic.png`

The GUI icon `icon.ico` is retained because the application uses it. Review `git status --short` before committing. `.gitignore` does not remove files already committed or staged; if sensitive files were previously added to Git, remove them from the index before pushing:

```powershell
git rm -r --cached -- data nameslist.txt
```

This keeps the local files in place while untracking them. If a repository has already been pushed with biometric data, removing files from the latest commit does not erase earlier copies from Git history or remote backups.

## Project files

| File                     | Purpose                                     |
| ------------------------ | ------------------------------------------- |
| `app-gui.py`           | Main desktop interface                      |
| `create_dataset.py`    | Webcam face capture                         |
| `create_classifier.py` | LBPH model training                         |
| `Detector.py`          | Live face verification                      |
| `gender_prediction.py` | Optional emotion and age/gender predictions |
| `download_models.py`   | Downloads optional pretrained model files   |
| `END_TO_END_MANUAL.md` | Detailed user guide                         |

## Troubleshooting

- **Webcam unavailable:** close other camera applications and enable camera access for desktop apps in Windows settings.
- **`cv2.face` missing:** install dependencies inside `.venv`; use `opencv-contrib-python` and do not install `opencv-python` beside it.
- **Optional model missing:** run `download_models.py` from the project folder.
- **Python mismatch:** verify with `.\.venv\Scripts\python.exe --version`.
