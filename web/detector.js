// Runs YOLO inside the visitor's browser with ONNX Runtime Web. Images never leave the device.
const SIZE = 480; // must match SIZE in export.py
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const loaded = {};

async function download(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('Could not download the model');
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(total ? Math.min(100, Math.round(got / total * 100)) + '%' : Math.round(got / 1e6) + ' MB');
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function load(name, onProgress) {
  const [bytes, labels] = await Promise.all([
    download(`models/${name}.onnx`, onProgress),
    fetch(`models/${name}.json`).then(r => r.json()),
  ]);
  ort.env.wasm.wasmPaths = ORT;
  const blank = new ort.Tensor('float32', new Float32Array(3 * SIZE * SIZE), [1, 3, SIZE, SIZE]);
  const useGpu = navigator.gpu && !location.search.includes('cpu');
  for (const provider of useGpu ? ['webgpu', 'wasm'] : ['wasm']) {
    try {
      const session = await ort.InferenceSession.create(bytes.slice(), { executionProviders: [provider] });
      await session.run({ images: blank }); // proves this provider works before it is used
      return { session, labels, provider };
    } catch (err) {
      if (provider === 'wasm') throw err;
      console.warn('Graphics card not usable, using the processor instead', err);
    }
  }
}

const small = document.createElement('canvas');
small.width = small.height = SIZE;
const smallCtx = small.getContext('2d', { willReadFrequently: true });

// canvas: the picture to search. Returns the same shape of data as the Flask server.
async function detectInBrowser(name, canvas, conf, onProgress) {
  loaded[name] ??= load(name, onProgress).catch(err => { delete loaded[name]; throw err; });
  const { session, labels, provider } = await loaded[name];

  // Fit the picture into a square with grey padding, the way YOLO was trained.
  const scale = SIZE / Math.max(canvas.width, canvas.height);
  const w = Math.round(canvas.width * scale), h = Math.round(canvas.height * scale);
  const padX = Math.floor((SIZE - w) / 2), padY = Math.floor((SIZE - h) / 2);
  smallCtx.fillStyle = 'rgb(114,114,114)';
  smallCtx.fillRect(0, 0, SIZE, SIZE);
  smallCtx.drawImage(canvas, padX, padY, w, h);
  const pixels = smallCtx.getImageData(0, 0, SIZE, SIZE).data;
  const input = new Float32Array(3 * SIZE * SIZE);
  for (let i = 0, n = SIZE * SIZE; i < n; i++) {
    input[i] = pixels[i * 4] / 255;
    input[i + n] = pixels[i * 4 + 1] / 255;
    input[i + 2 * n] = pixels[i * 4 + 2] / 255;
  }

  const start = performance.now();
  const result = await session.run({ images: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) });
  const ms = Math.round(performance.now() - start);

  // Each row: x1, y1, x2, y2, confidence, class, then values this app does not use.
  const output = result[session.outputNames[0]];
  const [, rows, columns] = output.dims;
  const detections = [];
  for (let r = 0; r < rows; r++) {
    const row = output.data.subarray(r * columns, r * columns + 6);
    if (row[4] < conf) continue;
    const fit = (v, pad, max) => Math.max(0, Math.min(max, (v - pad) / scale));
    detections.push({
      label: labels[Math.round(row[5])],
      class_id: Math.round(row[5]),
      confidence: row[4],
      box: [fit(row[0], padX, canvas.width), fit(row[1], padY, canvas.height),
            fit(row[2], padX, canvas.width), fit(row[3], padY, canvas.height)],
    });
  }
  return { detections, width: canvas.width, height: canvas.height, ms, provider };
}
