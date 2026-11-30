"use strict";
// All inference, preprocessing and decoding run off the UI thread.
importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.js", "./decoder.js");
let config, session, inputCanvas, inputCtx, inputBuffer;
let inFlight = false;
function preprocess(source, width, height) {

    const size = config.input_size;

    const ratio = Math.min(
        size / width,
        size / height
    );

    const newWidth = Math.round(width * ratio);
    const newHeight = Math.round(height * ratio);

    const left = Math.round(
        (size - newWidth) / 2 - 0.1
    );

    const top = Math.round(
        (size - newHeight) / 2 - 0.1
    );

    inputCtx.fillStyle = "rgb(114,114,114)";

    inputCtx.fillRect(0, 0, size, size);

    inputCtx.drawImage(
        source,
        left,
        top,
        newWidth,
        newHeight
    );

    const rgba = inputCtx.getImageData(
        0, 0, size, size
    ).data;

    const pixels = size * size;

    const data = inputBuffer;

    for (let i = 0; i < pixels; i++) {

        data[i] = rgba[i * 4] / 255;

        data[pixels + i] =
            rgba[i * 4 + 1] / 255;

        data[pixels * 2 + i] =
            rgba[i * 4 + 2] / 255;
    }

    return {

        tensor: new ort.Tensor(
            "float32",
            data,
            [1, 3, size, size]
        ),

        metadata: {
            ratio,
            left,
            top,
            width,
            height
        }
    };
}

function intersectionOverUnion(a, b) {

    const x1 = Math.max(a[0], b[0]);
    const y1 = Math.max(a[1], b[1]);

    const x2 = Math.min(a[2], b[2]);
    const y2 = Math.min(a[3], b[3]);

    const intersection =
        Math.max(0, x2 - x1) *
        Math.max(0, y2 - y1);

    const areaA =
        Math.max(0, a[2] - a[0]) *
        Math.max(0, a[3] - a[1]);

    const areaB =
        Math.max(0, b[2] - b[0]) *
        Math.max(0, b[3] - b[1]);

    const union = areaA + areaB - intersection;

    return union > 0 ? intersection / union : 0;
}

function classAwareNMS(candidates) {

    candidates.sort(
        (a, b) => b.confidence - a.confidence
    );

    const selected = [];

    for (const candidate of candidates) {

        const overlaps = selected.some(
            previous =>
                previous.classId === candidate.classId &&
                intersectionOverUnion(
                    previous.box,
                    candidate.box
                ) > config.nms_iou
        );

        if (!overlaps)
            selected.push(candidate);

        if (selected.length >= 300)
            break;
    }

    return selected;
}

function postprocess(output, metadata) {

    const data = output.data;

    const channels = output.dims[1];
    const count = output.dims[2];

    if (
        output.dims[0] !== 1 ||
        channels !== 4 + config.num_classes ||
        count !== config.output_shape[2]
    ) {
        throw new Error("Unexpected ONNX output shape.");
    }

    const candidates = [];

    for (let i = 0; i < count; i++) {

        let bestScore = -Infinity;
        let bestClass = -1;

        for (let c = 0; c < config.num_classes; c++) {

            const score = data[(4 + c) * count + i];

            if (score > bestScore) {

                bestScore = score;
                bestClass = c;
            }
        }

        if (bestScore < config.confidence_threshold)
            continue;

        const x = data[i];
        const y = data[count + i];
        const w = data[2 * count + i];
        const h = data[3 * count + i];

        if (
            ![x, y, w, h].every(Number.isFinite) ||
            w <= 0 || h <= 0
        ) {
            continue;
        }

        candidates.push({

            classId: bestClass,

            class: config.class_names[bestClass],

            confidence: bestScore,

            box: [
                x - w / 2,
                y - h / 2,
                x + w / 2,
                y + h / 2
            ]
        });
    }

    const selected = classAwareNMS(candidates);

    const {
        ratio,
        left,
        top,
        width,
        height
    } = metadata;

    const clamp = (v, max) =>
        Math.max(0, Math.min(max, v));

    const detections = [];

    for (const detection of selected) {

        const box = detection.box;

        const x1 = clamp((box[0] - left) / ratio, width);
        const y1 = clamp((box[1] - top) / ratio, height);

        const x2 = clamp((box[2] - left) / ratio, width);
        const y2 = clamp((box[3] - top) / ratio, height);

        if (x2 <= x1 || y2 <= y1)
            continue;

        detections.push({

            ...detection,

            box: [x1, y1, x2, y2],

            center: [
                (x1 + x2) / 2,
                (y1 + y2) / 2
            ]
        });
    }

    return detections;
}


self.onmessage = async ({data:m}) => {
  if (m.type === "init") {
    try {
      config = m.config;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      session = await ort.InferenceSession.create(new URL(config.model_file, self.location.href).href, {executionProviders:["wasm"], graphOptimizationLevel:"all"});
      if (!session.inputNames.includes(config.input_name) || !session.outputNames.includes(config.output_name)) throw Error("Model input/output mismatch");
      inputCanvas = new OffscreenCanvas(config.input_size, config.input_size);
      inputCtx = inputCanvas.getContext("2d", {willReadFrequently:true});
      inputBuffer = new Float32Array(config.input_size * config.input_size * 3);
      const warm = new ort.Tensor("float32", inputBuffer, config.input_shape);
      let warmOut;
      try { warmOut = await session.run({[config.input_name]:warm}); }
      finally { warm.dispose(); if(warmOut) Object.values(warmOut).forEach(o=>o.dispose()); }
      self.postMessage({type:"ready"});
    } catch(e) { self.postMessage({type:"fatal", message:String(e.message || e)}); }
    return;
  }
  if(m.type !== "scan") return;
  const bitmap=m.bitmap;
  if(inFlight || !session) { bitmap.close(); self.postMessage({type:"error", id:m.id, message:"Worker not ready or busy"}); return; }
  inFlight=true;
  let tensor, outputs;
  const t=performance.now();
  try {
    const prep=preprocess(bitmap, bitmap.width, bitmap.height);
    tensor=prep.tensor;
    outputs=await session.run({[config.input_name]:tensor});
    const detections=postprocess(outputs[config.output_name],prep.metadata);
    const decoded=decodeDetections(detections,{...config, automatic_recognition_bands:m.mode === "experimental" ? config.experimental_automatic_recognition_bands : config.automatic_recognition_bands});
    self.postMessage({type:"result", id:m.id, width:bitmap.width,height:bitmap.height,detections,decoded,worker_ms:performance.now()-t});
  } catch(e) { self.postMessage({type:"error",id:m.id,message:String(e.message || e)}); }
  finally { bitmap.close(); if(tensor) tensor.dispose(); if(outputs) Object.values(outputs).forEach(o=>o.dispose()); inFlight=false; }
};
