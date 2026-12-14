// Runs the compact classifier off the main thread, so the card shuffle stays smooth while it reads.
// Messages in: {id, type: 'load'} and {id, type: 'run', pixels: Float32Array(3*224*224), size}.
// Messages out: {id, ok, probabilities?, error?}.
importScripts('ort.wasm.min.js');

const here = new URL('.', self.location.href).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = here;
let session = null;

self.onmessage = async (event) => {
  const { id, type } = event.data;
  try {
    if (type === 'load') {
      if (!session) {
        const response = await fetch(here + 'weights.json');
        if (!response.ok) throw new Error('model file: HTTP ' + response.status);
        const packed = await response.json();  // the ONNX model, in base64
        const binary = atob(packed.data);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
        if (bytes.length !== packed.bytes) throw new Error('model file is incomplete');
        session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
      }
      self.postMessage({ id, ok: true });
    } else if (type === 'run') {
      const size = event.data.size;
      const output = await session.run({ pixels: new ort.Tensor('float32', event.data.pixels, [1, 3, size, size]) });
      self.postMessage({ id, ok: true, probabilities: Array.from(output.probabilities.data) });
    }
  } catch (error) {
    self.postMessage({ id, ok: false, error: String((error && error.message) || error) });
  }
};
