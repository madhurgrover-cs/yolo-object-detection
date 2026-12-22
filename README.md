# Real-Time Object Detection Using YOLO

A web app that detects objects live from a webcam or in an uploaded image. It has three YOLO models: a reliable one for 80 everyday objects (the default), one that knows 4,585 object names, and a hand gesture model trained on Roboflow.

## Links

| | |
|---|---|
| **Live app** | https://madhurgrover-cs.github.io/yolo-object-detection/ |
| **Roboflow project** | https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8 |
| **GitHub repository** | https://github.com/madhurgrover-cs/yolo-object-detection |

![App detecting four people and a bus](docs/demo.jpg)

## Features

- Live webcam detection with boxes, labels, confidence scores and FPS
- Image upload
- Switch between the three models
- Adjustable confidence threshold
- Keeps webcam labels steady by ignoring one-frame guesses
- Count of each detected object

## Run it

Needs Python 3.10 or newer.

**Windows:** double-click `run.bat`. The first run installs everything, which can take several minutes. After that it starts quickly.

**Any system:**

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and click **Start webcam**. Model weights download automatically the first time each model is used.

### Turn on the hand gesture model

This model runs in the Roboflow cloud, so it needs an API key. Create a file named `.env` next to `app.py` containing:

```
ROBOFLOW_API_KEY=your_key_here
```

Restart the app and choose **Hand gestures** in the model list. Never upload `.env` to GitHub.

## Models

| | Everything | Common objects | Hand gestures |
|---|---|---|---|
| Architecture | YOLOE-11 small | YOLO26 small | YOLO26 small |
| Trained by | Ultralytics | Ultralytics, on COCO | This project, on Roboflow |
| Classes | 4,585 names | 80 | 4 (face, paper, peace-sign, rock) |
| Runs on | Your computer | Your computer | Roboflow cloud API |

The Everything model recognises far more objects, but it is slower and its rarer names are sometimes wrong. Raise the confidence slider to hide weak guesses.

### Training the hand gesture model

- 1,203 labelled images: 863 train, 198 validation, 142 test
- Input size 640 x 640
- Trained on Roboflow

| Test set result | Score |
|---|---|
| mAP@50 | 86.8% |
| Precision | 86.4% |
| Recall | 89.4% |
| F1 | 87.9% |

The dataset's test split contains only `rock` examples, so these scores do not measure the other three classes. During training, mAP@50 on the validation split, which was also used to monitor training, reached 99.7%.

`train.py` does the same kind of training outside Roboflow, using a dataset exported in YOLO11 format. Put the resulting `best.pt` next to `app.py` to use it as the local model.

## How it works

1. The browser captures a frame and sends it to the Flask server.
2. The chosen YOLO model predicts all boxes and classes in a single pass over the image.
3. The server returns the boxes as JSON and the browser draws them.
4. The next frame is sent as soon as the previous result arrives.

## Online version

The live app is on GitHub Pages. It uses the same page, but YOLO runs inside the visitor's browser with ONNX Runtime Web, so no server is needed and images stay on the device. It has the Common objects and Everything models. Every push to `main` rebuilds it through `.github/workflows/deploy.yml`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask server and detection |
| `templates/index.html` | Frontend |
| `run.bat` | One-click setup and start on Windows |
| `web/` | Builds the online version |
| `train.py` | Optional training script |

## Credits

- [Ultralytics YOLO and YOLOE](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- Dataset: [rockpaperscissors by Brian Test](https://universe.roboflow.com/brian-test/rockpaperscissors-szdkh) (CC BY 4.0), copied into this project's Roboflow workspace
