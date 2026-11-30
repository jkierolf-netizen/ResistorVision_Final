"use strict";
// All inference, preprocessing and decoding run off the UI thread.
importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.js", "./decoder.js");
let config, session, inputCanvas, inputCtx, inputBuffer;
let inFlight = false;
function preprocess(source, region) {
    const {x, y, w:width, h:height} = region;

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
        source, x, y, width, height,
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

function postprocess(output, metadata, fallback=false) {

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

        if (bestClass < 0 || !Number.isFinite(bestScore) || bestScore < (fallback ? (config.class_names[bestClass] === "resistor" ? config.roi.resistor_conf : config.roi.band_conf) : config.confidence_threshold))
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



// Each pass is independent. Never assemble a sequence by mixing colors from different passes.
function region(x,y,w,h,W,H){
  const l=Math.max(0,Math.floor(x)), t=Math.max(0,Math.floor(y));
  const r=Math.min(W,Math.ceil(x+w)), b=Math.min(H,Math.ceil(y+h));
  return {x:l,y:t,w:r-l,h:b-t};
}
function centerRegion(W,H){return region(W*(1-config.roi.width_fraction)/2,H*(1-config.roi.height_fraction)/2,W*config.roi.width_fraction,H*config.roi.height_fraction,W,H);}
function offsetDetection(d,r){return {...d,box:[d.box[0]+r.x,d.box[1]+r.y,d.box[2]+r.x,d.box[3]+r.y],center:[d.center[0]+r.x,d.center[1]+r.y]};}
function mergeResistors(ds){
  const rs=ds.filter(d=>d.class==="resistor").sort((a,b)=>b.confidence-a.confidence);
  const merged=[];
  for(const d of rs){
    const hit=merged.find(p=>intersectionOverUnion(p.box,d.box)>=config.roi.duplicate_iou);
    if(!hit){merged.push({...d,box:[...d.box],center:[...d.center]});continue;}
    // Use union of overlapping candidates for the next crop, not a second object.
    hit.box=[Math.min(hit.box[0],d.box[0]),Math.min(hit.box[1],d.box[1]),Math.max(hit.box[2],d.box[2]),Math.max(hit.box[3],d.box[3])];
    hit.center=[(hit.box[0]+hit.box[2])/2,(hit.box[1]+hit.box[3])/2];
  }
  return [...merged,...ds.filter(d=>d.class!=="resistor")];
}
function bodyRegion(d,W,H){
  const [x1,y1,x2,y2]=d.box,w=x2-x1,h=y2-y1;
  // Pad narrow bodies generously along the short axis; preserve image aspect ratio.
  const px=Math.max(w*.30,h*.30),py=Math.max(h*.55,w*.18);
  return region(x1-px,y1-py,w+2*px,h+2*py,W,H);
}
function touchesEdge(d,r){
  const [x1,y1,x2,y2]=d.box;
  return x1-r.x<r.w*.02 || y1-r.y<r.h*.02 || r.x+r.w-x2<r.w*.02 || r.y+r.h-y2<r.h*.02;
}
async function inferPass(bitmap,r,label,settings,fallback){
  const prep=preprocess(bitmap,r); let outputs;
  try {
    outputs=await session.run({[config.input_name]:prep.tensor});
    let ds=postprocess(outputs[config.output_name],prep.metadata,fallback).map(d=>offsetDetection(d,r));
    if(fallback) ds=mergeResistors(ds);
    let decoded=decodeDetections(ds,settings);
    const rs=ds.filter(d=>d.class==="resistor");
    if(fallback && rs.length===1 && decoded.status==="success" && touchesEdge(rs[0],r)) decoded=decoderFailure("crop_edge",decoded.band_count);
    return {label,detections:ds,decoded,region:r};
  } finally {prep.tensor.dispose();if(outputs)Object.values(outputs).forEach(o=>o.dispose());}
}
function rankFailure(p){const rs=p.detections.filter(d=>d.class==="resistor");return (rs.length===1?100:0)+(p.decoded.band_count||0)*10+Math.max(0,...rs.map(d=>d.confidence));}
async function scanBitmap(bitmap,settings){
  const W=bitmap.width,H=bitmap.height,full={x:0,y:0,w:W,h:H};
  const passes=[];
  const original=await inferPass(bitmap,full,"full",settings,false);passes.push(original);
  if(original.decoded.status==="success")return {chosen:original,passes};
  // Do not let a crop hide genuinely distinct resistors in the full frame.
  const fullMerged=mergeResistors(original.detections), fullRs=fullMerged.filter(d=>d.class==="resistor");
  if(fullRs.length>1)return {chosen:original,passes};
  // Try center crop when the original pass cannot localize a resistor.
  let candidate=fullRs[0];
  if(!candidate){
    const center=await inferPass(bitmap,centerRegion(W,H),"center_roi",settings,true);passes.push(center);
    if(center.decoded.status==="success"||center.decoded.status==="multiple_resistors")return {chosen:center,passes};
    candidate=center.detections.find(d=>d.class==="resistor");
  }
  if(candidate){
    const r=bodyRegion(candidate,W,H);
    if(r.w>=8&&r.h>=8&&(r.w*r.h)<W*H*.95){
      const body=await inferPass(bitmap,r,"body_roi",settings,true);passes.push(body);
      if(body.decoded.status==="success"||body.decoded.status==="multiple_resistors")return {chosen:body,passes};
    }
  }
  return {chosen:passes.reduce((a,b)=>rankFailure(b)>rankFailure(a)?b:a),passes};
}
self.onmessage = async ({data:m}) => {
  if (m.type === "init") {
    try {
      config = m.config;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const modelUrl=new URL(config.model_file,self.location.href);
      const response=await fetch(modelUrl);
      if(!response.ok)throw Error(`Model download HTTP ${response.status}: ${modelUrl.href}`);
      const bytes=await response.arrayBuffer();
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
      if(hash!==config.model_sha256)throw Error("ONNX model hash mismatch; upload the correct model.");
      session = await ort.InferenceSession.create(bytes, {executionProviders:["wasm"], graphOptimizationLevel:"all"});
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
    const settings={...config, automatic_recognition_bands:m.mode === "experimental" ? config.experimental_automatic_recognition_bands : config.automatic_recognition_bands};
    const {chosen,passes}=await scanBitmap(bitmap,settings);
    self.postMessage({type:"result",id:m.id,width:bitmap.width,height:bitmap.height,detections:chosen.detections,decoded:chosen.decoded,pass:chosen.label,pass_count:passes.length,pass_details:passes.map(p=>({pass:p.label,status:p.decoded.status,detections:p.detections.map(d=>({class:d.class,confidence:d.confidence}))})),worker_ms:performance.now()-t});
  } catch(e) { self.postMessage({type:"error",id:m.id,message:String(e.message || e)}); }
  finally { bitmap.close(); if(tensor) tensor.dispose(); if(outputs) Object.values(outputs).forEach(o=>o.dispose()); inFlight=false; }
};
