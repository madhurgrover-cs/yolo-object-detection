"""Convert the YOLO models to ONNX so they can run inside a web browser (used by the deploy workflow)."""
import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

SIZE = 480  # must match SIZE in detector.js
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name, weights in {"local": "yolo26s.pt", "all": "yoloe-11s-seg-pf.pt"}.items():
    model = YOLO(weights)
    labels = [model.names[i] for i in range(len(model.names))]
    path = model.export(format="onnx", imgsz=SIZE, nms=True, conf=0.1)
    shutil.move(path, out / f"{name}.onnx")
    (out / f"{name}.json").write_text(json.dumps(labels))
