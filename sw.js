const NAME="piper-app-v1";
const ORT="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
const PH="https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize";
const FILES=["./","index.html","worker.js",ORT+"ort.min.js",ORT+"ort-wasm-simd.wasm",PH+".js",PH+".wasm",PH+".data"];
self.addEventListener("install",e=>{self.skipWaiting();e.waitUntil(caches.open(NAME).then(c=>c.addAll(FILES)))});
self.addEventListener("activate",e=>e.waitUntil(clients.claim()));
self.addEventListener("fetch",e=>{
  if(e.request.method!=="GET"||e.request.url.startsWith("https://huggingface.co"))return;
  e.respondWith(caches.match(e.request,{cacheName:NAME}).then(hit=>hit||fetch(e.request)));
});
