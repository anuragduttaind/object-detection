# Object Detection with OpenCV

Face, eye, pedestrian, and car detection in images, video files, and a live webcam, using classic OpenCV detectors (Haar cascades and HOG).

<p align="center">
  <img src="images/pedestrian-detection.png" alt="Pedestrian detection on a sample video with the full-body Haar cascade" width="600">
</p>
## Overview
This project is a Jupyter notebook that starts with basic image handling in OpenCV (read, display, resize, grayscale, save). It then uses pre-trained detectors to find objects. Haar cascade classifiers find faces, eyes, full bodies, and cars. The HOG + linear SVM people detector finds pedestrians in the webcam feed. No model is trained in this project.

## Results
| Task | Detector | Input | Output |
|---|---|---|---|
| Face and eye detection | Haar cascades (frontal face, eye) | `data/sample-face.jpg` | Finds the face and both eyes (image below) |
| Pedestrian detection | Haar cascade (full body) | `data/walking.avi` | Boxes around people in each frame (image above) |
| Pedestrian detection | HOG + linear SVM | Webcam | Live boxes around people |
| Face and eye detection | Haar cascades | Webcam | Live boxes around faces and eyes |
| Car detection | Haar cascade (`cars.xml`) | `data/cars.avi` | Boxes around cars (image below) |

<p align="center">
  <img src="images/face-eye-detection.png" alt="Face and eye detection on the sample image" width="600">
</p>
<p align="center">
  <img src="images/car-detection.png" alt="Car detection on a sample traffic video" width="600">
</p>
Haar cascades are fast but not very accurate. They miss some objects and give false boxes, and the results depend on the `scaleFactor` and `minNeighbors` values. For example, in the pedestrian frame at the top, one person is not detected. On the car video, `scaleFactor=1.4` gave at least one box in only 79 of 750 frames, so the notebook uses `1.1`, which gives boxes in 742 of 750 frames.

## Approach
- Load images with `cv2.imread` and convert them to grayscale, because the detectors work on grayscale input.
- Detect objects with `detectMultiScale` and draw a rectangle around each result with `cv2.rectangle`.
- For eyes, search only inside each detected face region.
- For video and webcam, read frames in a loop with `cv2.VideoCapture` and run the detector on each frame.
- For pedestrians on the webcam, use `cv2.HOGDescriptor` with the default people detector.

## Project structure
```
.
├── data/
│   ├── sample-face.jpg      # Sample image (public domain NASA photo)
│   ├── walking.avi          # Sample video for pedestrian detection
│   └── cars.avi             # Sample video for car detection
├── images/                  # Result images used in this README
├── notebooks/
│   └── object-detection.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Run locally
```
git clone https://github.com/anuragduttaind/object-detection.git
cd object-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/object-detection.ipynb
```

Notes:
- The display cells open an OpenCV window. Press any key to close an image window. Press `q` to stop a video or webcam loop.
- The webcam cells need a camera.
- OpenCV does not ship a car cascade. Download `cars.xml` from [andrewssobral/vehicle_detection_haarcascades](https://github.com/andrewssobral/vehicle_detection_haarcascades) and save it as `data/cars.xml` before you run the car detection cell.

## Tech stack
Python, OpenCV, NumPy, Jupyter
