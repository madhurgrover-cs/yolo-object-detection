# Real-Time Object Detection Using YOLO

A web app that detects objects live from a webcam or in an uploaded image. It runs two YOLO models: a general one for everyday objects, and a hand gesture model trained on Roboflow.

**Roboflow project:** https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8

![App detecting people and a bus](docs/demo.jpg)

## Features

- Live webcam detection with boxes, labels, confidence scores and FPS
- Image upload
- Switch between the two models
- Adjustable confidence threshold
- Count of each detected object

## Run it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and click **Start webcam**. The YOLO11 weights download automatically on the first run.

### Turn on the hand gesture model

This model runs in the Roboflow cloud, so it needs an API key. Create a file named `.env` next to `app.py` containing:

```
ROBOFLOW_API_KEY=your_key_here
```

Restart the app and choose **Hand gestures** in the model list. Never upload `.env` to GitHub.

## Models

| | Everyday objects | Hand gestures |
|---|---|---|
| Architecture | YOLO11 nano | YOLO26 small |
| Trained by | Ultralytics, on COCO | This project, on Roboflow |
| Classes | 80 (person, car, bottle, ...) | 4 (face, paper, peace-sign, rock) |
| Runs on | Your computer | Roboflow cloud API |

### Training the hand gesture model

- 1,203 labelled images: 863 train, 198 validation, 142 test
- Input size 640 x 640
- Trained on Roboflow

`train.py` does the same kind of training outside Roboflow, using a dataset exported in YOLO11 format. Put the resulting `best.pt` next to `app.py` to use it as the local model.

## How it works

1. The browser captures a frame and sends it to the Flask server.
2. The chosen YOLO model predicts all boxes and classes in a single pass over the image.
3. The server returns the boxes as JSON and the browser draws them.
4. The next frame is sent as soon as the previous result arrives.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask server and detection |
| `templates/index.html` | Frontend |
| `train.py` | Optional training script |

## Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- Dataset: [rockpaperscissors by Brian Test](https://universe.roboflow.com/brian-test/rockpaperscissors-szdkh) (CC BY 4.0), copied into this project's Roboflow workspace
