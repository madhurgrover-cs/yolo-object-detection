"""Optional: fine-tune YOLO on a dataset exported from Roboflow.

Run on a GPU, for example on Google Colab (Runtime > Change runtime type > GPU):
    pip install ultralytics
    python train.py --data path/to/data.yaml --epochs 30
Then copy the best.pt it reports next to app.py; the app picks it up on restart.
"""
import argparse

from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="data.yaml from the Roboflow export")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--imgsz", type=int, default=640)
args = parser.parse_args()

model = YOLO("yolo11n.pt")
model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz)
metrics = model.val()
print(f"mAP50: {metrics.box.map50:.3f}   mAP50-95: {metrics.box.map:.3f}")
print("Trained weights:", model.trainer.best)
