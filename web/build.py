"""Build the online version from the same page the Flask app uses, so there is only one frontend."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
page = (HERE.parent / "templates" / "index.html").read_text(encoding="utf-8")
script = (HERE / "detector.js").read_text(encoding="utf-8")
ort_url = re.search(r"const ORT = '(.+?)'", script).group(1) + "ort.webgpu.min.js"


def replace(old, new):
    global page
    if page.count(old) != 1:
        sys.exit(f"Expected exactly one match in index.html for: {old[:60]}")
    page = page.replace(old, new)


replace("{{ classes }}", "80")
replace('min="5"', 'min="10"')  # export.py drops anything below 10%
replace('          <option value="roboflow">Hand gestures (Roboflow)</option>\n', "")
replace(
    "YOLO detection from your webcam or an image",
    "YOLO detection from your webcam or an image. Everything runs in your browser, so your pictures stay on your device.",
)
replace("<script>\n", f'<script src="{ort_url}"></script>\n<script src="detector.js"></script>\n<script>\n')
# Swap the request to the Flask server for detection in the browser.
start = page.index("  const form = new FormData();")
end = page.index("  if (id === job) show(data);")
page = page[:start] + """  await toJpeg(source, w, h);
  const data = await detectInBrowser($('model').value, grab, $('conf').value / 100,
    progress => { if (id === job) setStatus('Downloading model: ' + progress); });
""" + page[end:]
(out / "index.html").write_text(page, encoding="utf-8")
(out / "detector.js").write_text(script, encoding="utf-8")
