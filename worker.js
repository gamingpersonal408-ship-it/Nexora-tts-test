const ORT="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
const PH="https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize";
const HF="https://huggingface.co/rhasspy/piper-voices/resolve/main/";
let session,config,current,assets,chain=Promise.resolve();
async function get(url){const r=await fetch(url);if(!r.ok)throw Error("Download fail "+r.status+": "+url.split("/").pop());return r}
async function cached(url,progress){
  const c=await caches.open("piper-models");
  const hit=await c.match(url);if(hit)return hit.arrayBuffer();
  const r=await get(url),total=+r.headers.get("content-length")||63200000,reader=r.body.getReader(),parts=[];
  let got=0,last=-1;
  for(;;){const{done,value}=await reader.read();if(done)break;parts.push(value);got+=value.length;
    const pc=Math.min(99,Math.floor(got*100/total));
    if(progress&&pc!==last){last=pc;postMessage({progress:pc,mb:(got/1048576).toFixed(1)})}}
  const blob=new Blob(parts);
  try{await c.put(url,new Response(blob))}catch(e){postMessage({info:"Cache नहीं हुआ (storage देखें): "+e.message})}
  return blob.arrayBuffer();
}
async function load(voice){
  if(!assets){
    importScripts(ORT+"ort.min.js",PH+".js");
    ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1;
    const[wasm,data]=await Promise.all([".wasm",".data"].map(x=>get(PH+x).then(r=>r.arrayBuffer())));
    assets={wasm,data};
  }
  if(current===voice)return;
  if(session){await session.release();session=null;current=null}
  config=JSON.parse(new TextDecoder().decode(await cached(HF+voice+".onnx.json")));
  session=await ort.InferenceSession.create(await cached(HF+voice+".onnx",true),{executionProviders:["wasm"]});
  current=voice;postMessage({info:"Model load: "+voice.split("/").pop()});
}
async function phonemes(text){
  let out,err="";
  const m=await createPiperPhonemize({wasmBinary:assets.wasm,getPreloadedPackage:()=>assets.data,
    locateFile:f=>PH.replace("piper_phonemize","")+f,print:s=>out=s,printErr:s=>err+=s});
  m.callMain(["-l",config.espeak.voice,"--input",JSON.stringify([{text}]),"--espeak_data","/espeak-ng-data"]);
  if(!out)throw Error("Phonemizer fail "+err);
  return JSON.parse(out).phoneme_ids;
}
function toWav(f,rate){
  const d=new DataView(new ArrayBuffer(44+f.length*2)),w=(o,s)=>[...s].forEach((c,i)=>d.setUint8(o+i,c.charCodeAt(0)));
  w(0,"RIFF");d.setUint32(4,36+f.length*2,true);w(8,"WAVEfmt ");d.setUint32(16,16,true);d.setUint16(20,1,true);d.setUint16(22,1,true);
  d.setUint32(24,rate,true);d.setUint32(28,rate*2,true);d.setUint16(32,2,true);d.setUint16(34,16,true);w(36,"data");d.setUint32(40,f.length*2,true);
  f.forEach((v,i)=>d.setInt16(44+i*2,Math.max(-1,Math.min(1,v))*32767,true));
  return new Blob([d],{type:"audio/wav"});
}
async function speak({id,voice,text}){
  try{
    await load(voice);
    const ids=await phonemes(text),i=config.inference;
    const feeds={input:new ort.Tensor("int64",BigInt64Array.from(ids,BigInt),[1,ids.length]),
      input_lengths:new ort.Tensor("int64",BigInt64Array.from([BigInt(ids.length)]),[1]),
      scales:new ort.Tensor("float32",Float32Array.from([i.noise_scale,i.length_scale,i.noise_w]),[3])};
    const res=await session.run(feeds);
    postMessage({id,wav:toWav(res.output.data,config.audio.sample_rate)});
  }catch(e){postMessage({id,error:String(e&&e.message||e)})}
}
onmessage=e=>{chain=chain.then(()=>speak(e.data))};
