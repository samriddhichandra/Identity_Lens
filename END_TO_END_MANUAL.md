# Face Recognition GUI: End to End User Manual

This manual takes you from a fresh checkout to enrolling a person and verifying them with the webcam. It is written for Windows 10/11 and PowerShell.

## 1. What the application does

The main workflow has three stages:

1. **Enroll:** enter a subject name and capture face images from a webcam.
2. **Train:** build an LBPH face classifier from the captured images.
3. **Verify:** choose the enrolled subject and check a live webcam feed against that subject's classifier.

The app uses OpenCV's bundled face detector. It creates a `data` folder for captured images and classifiers the first time you capture images.

## 2. Requirements

- Windows 10 or 11
- 64-bit Python 3.11 (recommended) or Python 3.10
- Webcam connected and available to desktop applications
- Internet access for the one-time Python package installation

Check that the Python launcher can find Python 3.11:

```powershell
py -3.11 --version
```

If that command is not found, install 64-bit Python 3.11 and enable the Python launcher during installation.

## 3. Install the application

Open PowerShell and move to the project folder. For this checkout:

```powershell
cd "$HOME\Downloads\FaceRecognition-GUI-APP-master\FaceRecognition-GUI-APP-master"
```

Create an isolated Python environment and install the required packages:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the `.venv` folder already exists and was created with Python 3.11, you can reuse it and skip the first command. To check its Python version:

```powershell
.\.venv\Scripts\python.exe --version
```

## 4. Start the GUI

From the project folder, run:

```powershell
.\.venv\Scripts\python.exe .\app-gui.py
```

The main window has four choices:

- **Enroll New Subject:** register a name and capture its face images.
- **Verify Identity:** select a registered name and start face verification.
- **System Diagnostics:** show basic application status and the number of saved names.
- **Shutdown System:** close the application.

Use the window's close button or **Shutdown System** to exit normally so the registered names are saved.

## 5. Enroll a subject and capture images

1. Click **Enroll New Subject**.
2. Enter a name using letters, numbers, spaces, underscores, or hyphens. Names can be up to 40 characters.
3. Click **Initiate Capture** and read the instruction prompt.
4. Look toward the webcam. Keep your face visible and vary your expression or head angle slightly while capture runs.
5. The webcam preview closes after 300 detected face images, or press **q** or **Esc** while the preview is active to stop earlier.
6. Return to the app. The capture count is shown on the capture page.

The camera needs to be accessible to OpenCV. If another application is using it, close that application and retry. Capturing too few images may reduce recognition quality; the app expects at least 300 images before training.

## 6. Train the classifier

After capture finishes:

1. Click **Train Neural Model**.
2. Wait for the training confirmation.
3. The app saves the classifier under `data\classifiers` and takes you to the identification page.

Training reads the face images under `data\<subject name>`. If training reports that no images were found, capture images again for that subject and check that the `data` directory has not been moved or deleted.

## 7. Verify an identity

1. Return to the start page and click **Verify Identity**.
2. Select the subject from the dropdown, or type their enrolled name in the text field. If both are filled, the text field takes priority.
3. Click **Verify Identity**.
4. The recognition preview runs for about five seconds. Keep the subject's face in view during this time. Press **q** or **Esc** to close the preview early.
5. The app reports whether a face matched the selected subject's classifier.

If the classifier file is missing, capture and train that subject before verifying. If the match is unreliable, recapture with good lighting, the face centered and unobstructed, and a variety of angles.

## 8. Where application data is saved

All paths below are relative to the project folder:

| Path | Contents |
| --- | --- |
| `nameslist.txt` | Registered subject names, saved when the GUI closes normally |
| `data\<subject name>\` | Captured face images for that subject |
| `data\classifiers\<subject name>_classifier.xml` | Trained LBPH classifier used for verification |

Keep these files in the project directory. Back up `nameslist.txt` and `data` together if you need to preserve enrollments. Deleting a subject's image folder or classifier removes the corresponding recognition data; deleting `nameslist.txt` clears the names shown by the GUI.

## 9. Emotion and age/gender estimates

These tools use pretrained models that are downloaded separately from the main face recognition data. From PowerShell in the project folder, run:

```powershell
.\.venv\Scripts\python.exe .\download_models.py
```

This downloads the emotion, age, and gender model files into `data\models`. Emotion recognition also needs TensorFlow:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

Restart the GUI after installing the models and dependencies. On the identification page, click **Emotion Recognition** or **Age & Gender Estimate**. Each tool opens a live camera preview; press **q** or **Esc** in that preview to close it. Age is reported as a range. Both outputs are approximate predictions and should not be treated as certain facts.

The downloaded Mini-Xception emotion weights come from [oarriaga/face_classification](https://github.com/oarriaga/face_classification), and the age/gender weights come from [GilLevi/AgeGenderDeepLearning](https://github.com/GilLevi/AgeGenderDeepLearning). Review the upstream terms and attribution before redistributing model files.

## 10. Troubleshooting

### The app window does not start

Run the command from the project folder so Python can find `Detector.py` and the other application files. If an error mentions a missing package, reinstall the requirements into this environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### The webcam cannot be opened

- Close video meeting, camera, and browser apps that may be using the webcam.
- Check Windows **Settings → Privacy & security → Camera** and allow desktop applications to access it.
- Confirm that the webcam appears in Windows Camera.

### OpenCV has no `face` module

The project requires `opencv-contrib-python`, which supplies the LBPH face recognizer. Reinstall the project dependencies in `.venv`. Do not install `opencv-python` alongside it in the same environment.

### Capture finishes with fewer than 300 images

The app only saves frames where its face detector finds a face. Improve lighting, move closer to the camera, remove obstructions, and retry. You can press **q** or **Esc** to end capture, but training requires at least 300 captured images in the current GUI workflow.

### The app says the subject is not verified

Make sure the selected name matches the subject that was trained. Ensure the face is lit, in focus, and visible to the camera. If needed, recapture and retrain that subject.

### PowerShell does not allow environment activation

Activation is optional. Run the app directly with:

```powershell
.\.venv\Scripts\python.exe .\app-gui.py
```

## 11. Privacy and responsible use

Face images and classifiers are biometric data. Get clear permission before enrolling anyone, limit access to the project folder, and remove a person's files when they should no longer be enrolled. This demo is not an access-control security system; do not rely on it as the sole identity check for sensitive decisions.
