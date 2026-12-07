// Runs the Whisper speech model on this device. Audio never leaves the phone;
// the only network use is the one-time download of the model files.
import { pipeline, env } from './vendor/transformers.min.js';
env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = new URL('./vendor/', self.location.href).href;
env.backends.onnx.wasm.numThreads = 1;
let asr = null, loaded = null;
self.onmessage = async (e) => {
  const { id, model, audio } = e.data;
  try {
    if (!asr || loaded !== model) {
      asr = null;
      asr = await pipeline('automatic-speech-recognition', model, {
        dtype: 'q8', device: 'wasm',
        progress_callback: (p) => { if (p.status === 'progress') self.postMessage({ id, type: 'progress', stage: 'download', file: p.file, loaded: p.loaded, total: p.total }); }
      });
      loaded = model;
    }
    self.postMessage({ id, type: 'progress', stage: 'run' });
    const out = await asr(audio, { chunk_length_s: 30, stride_length_s: 5 });
    self.postMessage({ id, type: 'done', text: (out.text || '').trim() });
  } catch (err) {
    self.postMessage({ id, type: 'error', message: String((err && err.message) || err) });
  }
};
