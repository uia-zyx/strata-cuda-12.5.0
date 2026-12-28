// Exercise the benchmark through the *real* Strata native HTTP gateway
// against a deterministic, model-free engine with eight active request slots.
// These are HTTP/queue/usage fixtures, not physical GPU throughput numbers.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { nativeGateway } from '../../app/host/server/native-gateway.mjs';
import { nativeModelEntries } from '../../app/host/server/native-models.mjs';

const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const benchPath = fileURLToPath(new URL('./benchmark_cuda125.py', import.meta.url));
const root = await mkdtemp(join(tmpdir(), 'strata-gateway-fixture-'));
const files = join(root, 'report.json');
let active = 0, peakActive = 0, peakQueued = 0, requests = 0, peakOutstanding = 0;
const queue = [];
const inflight = new Map(), completed = [];
let rid = 0;
const emitJSON = (res, value) => {
  res.writeHead(200, { 'content-type': 'application/json' });
  res.end(JSON.stringify(value));
};
const readJSON = async req => {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
};
const listen = async server => {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server.address().port;
};
const close = server => new Promise(resolve => {
  server.close(resolve);
  server.closeAllConnections();
});
let engine, gateway;
try {
  function pump() {
    while (active < 8 && queue.length) {
      const {res, answer} = queue.shift();
      ++active;
      peakActive = Math.max(peakActive, active);
      // Give the benchmark a chance to observe both active and waiting requests.
      setTimeout(() => {
        if (!res.destroyed) {
          res.writeHead(200, {'content-type':'text/event-stream','cache-control':'no-cache'});
          for (const value of [
            {choices:[{delta:{role:'assistant'}}]},
            {choices:[{delta:{reasoning_content:'fixture'}}]},
            {choices:[{delta:{content:answer}}]},
            {choices:[{delta:{},finish_reason:'stop'}]},
            {choices:[],usage:{prompt_tokens:4,completion_tokens:9}},
          ]) res.write('data: '+JSON.stringify(value)+'\n\n');
          res.end('data: [DONE]\n\n');
        }
        --active;
        pump();
      }, 240);
    }
  }
  engine = createServer(async (req,res) => {
    try {
      assert.equal(req.url, '/v1/chat/completions');
      assert.equal(req.headers.authorization,'Bearer fixture-private-key');
      const body = await readJSON(req);
      assert.equal(body.model, 'fixture-model');
      assert.equal(body.stream, true);
      assert.deepEqual(body.stream_options,{include_usage:true});
      const prompt = body.messages[0].content;
      const answer = prompt.startsWith('Reply with only this exact text: ') ? prompt.split(': ').at(-1) : 'fixture warmup';
      ++requests;
      queue.push({res,answer});
      pump();
      peakQueued = Math.max(peakQueued, queue.length);
      peakOutstanding = Math.max(peakOutstanding, active+queue.length);
    } catch (error) {
      res.writeHead(500);
      res.end(JSON.stringify({error:{message:String(error.message)}}));
    }
  });
  const enginePort = await listen(engine);
  const instance = {
    id:'selected',apiModelId:'fixture-model', model:'fixture', aliases:['fixture-alias'],
    status:'ready', gpus:[0,1], parallel:8, key:'fixture-private-key', port:enginePort,
  };
  const control = {
    resolveInstance(model) {
      assert.ok(model===instance.apiModelId || model===instance.id || instance.aliases.includes(model));
      return instance;
    },
    state:() => ({instances:[instance]}),
  };
  const serving = {
    open(value) { const id=String(++rid);inflight.set(id,{...value,id});return {id}; },
    mark(id,values) { Object.assign(inflight.get(id),values); },
    finish(id,values) { completed.push({...inflight.get(id),...values});inflight.delete(id); },
  };
  gateway = createServer(async (req,res) => {
    if (req.url==='/v1/models') return emitJSON(res,{data:nativeModelEntries([instance])});
    if (req.url==='/api/native') return emitJSON(res,{instances:[
      {id:'selected',status:'ready',parallel:8,metrics:{time:Date.now(),live:{
        queued:queue.length,waiting:queue.length,running:active,parallel:8,
        slots:Array.from({length:8},(_,i)=>({state:i<active?'decoding':'idle'})),
      },hardware:{gpus:[{index:0,mem_used:20<<20},{index:1,mem_used:30<<20}]}}},
      {id:'unrelated',status:'ready',parallel:99,metrics:{live:{queued:99,parallel:99},
        hardware:{gpus:[{index:0,mem_used:99<<20}]}}},
    ]});
    if (req.url==='/v1/chat/completions' && req.method==='POST') {
      return nativeGateway({req,res,path:req.url,body:await readJSON(req),control,serving});
    }
    res.writeHead(404);res.end();
  });
  const port = await listen(gateway);
  const child = spawn(python,[benchPath,'--url',`http://127.0.0.1:${port}`,'--concurrency','1,2,4,8,16,32',
    '--repeat','1','--max-tokens','64','--echo-check','--out',files],{stdio:['ignore','pipe','pipe']});
  let stdout='',stderr='';
  child.stdout.on('data',data=>stdout+=data);
  child.stderr.on('data',data=>stderr+=data);
  const deadline=setTimeout(()=>child.kill(),60000);
  const [code] = await once(child,'close');clearTimeout(deadline);
  assert.equal(code,0,`benchmark failed: ${stdout}\n${stderr}`);
  const report=JSON.parse(await readFile(files,'utf8'));
  assert.equal(report.model,'fixture-model'); // canonical model despite an alias row
  assert.deepEqual(report.server_capacity,{requested:8,serving:8});
  assert.deepEqual(report.runs.map(r=>r.concurrency),[1,2,4,8,16,32]);
  for(const r of report.runs) {
    assert.equal(r.succeeded,r.concurrency);
    assert.equal(r.echo_exact,r.concurrency);
    assert.equal(r.completion_tokens,r.concurrency*9);
    assert.ok(r.p95_ttft_s>0);
    assert.equal(r.telemetry.source,'native_cached');
    assert.equal(r.telemetry.peak_parallel,8);
    assert.deepEqual(r.telemetry.peak_gpu_used_mib,{'0':20,'1':30});
  }
  assert.equal(requests,64); // 63 benchmark users + warm-up
  assert.equal(completed.length,64);
  assert.equal(inflight.size,0);
  assert.equal(peakActive,8);
  assert.ok(peakQueued>=8 && peakOutstanding>=16);
  assert.ok(report.runs.at(-1).telemetry.peak_queued>0);
  assert.ok(completed.every(r=>r.tokensIn===4&&r.tokensOut===9&&r.usageSource==='reported'&&!r.error));
  console.log(`native gateway fixture: 64 requests completed, peak active=${peakActive}, peak queued=${peakQueued}, peak outstanding=${peakOutstanding}; token accounting and selected telemetry verified (no GPU)`);
} finally {
  if(gateway) await close(gateway);
  if(engine) await close(engine);
  await rm(root,{recursive:true,force:true});
}
