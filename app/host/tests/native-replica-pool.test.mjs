import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { nativeModelEntries, replicaPools, pickReplica } from '../server/native-models.mjs';
import { nativeGateway } from '../server/native-gateway.mjs';

const member = (gpu, patch={}) => ({
  id: 'i'+gpu, apiModelId: 'qwen-iq3'+(gpu ? '--2' : ''), model: 'qwen-iq3', status: 'ready',
  arch: 'qwen4', engineVersion: 'cuda125', context: 16384, vision: false, gpus: [gpu],
  port: 6100+gpu, key: 'secret'+gpu, parallel: 2, aliases: [], ...patch,
});
const poolId = 'qwen-iq3--pool';
test('pool listing preserves exact IDs and includes member metadata', () => {
  const rows = nativeModelEntries([member(0), member(1)]);
  assert.deepEqual(rows.map(r=>r.id), ['qwen-iq3','qwen-iq3--2',poolId]);
  assert.deepEqual(rows[2].meta, {pool:true,instanceIds:['i0','i1'],gpus:[0,1], label:undefined,endpoints:['/v1/chat/completions'],n_ctx:16384});
  assert.equal(rows[2].context_length, 16384);
  assert.equal(rows[2].alias_of, undefined);
});
test('pool refuses mixed model tags, overlapping devices, readiness, incompatible contexts/versions/modalities, and ID collisions', () => {
  for (const patch of [
    {model:'other'}, {gpus:[0]}, {gpus:['0']}, {gpus:[0,1]}, {gpus:[]}, {status:'loading'},
    {context:8192}, {metrics:{engine:{max_context:8192}}}, {engineVersion:'cuda13'}, {arch:'other'},
    {vision:true}, {apiModelId:poolId}, {aliases:[poolId]},
  ]) assert.equal(replicaPools([member(0),member(1,patch)]).size,0,JSON.stringify(patch));
  assert.equal(replicaPools([member(0),member(1),member(2,{status:'loading',apiModelId:poolId})]).size,0);
});
test('slot-weighted assignment accounts for outstanding requests', () => {
  const a=member(0), b=member(1,{parallel:4});
  assert.equal(pickReplica([a,b],()=>0),b);
  assert.equal(pickReplica([a,b],id=>id==='i0'?0:1),a);
  assert.equal(pickReplica([a,b],id=>id==='i0'?1:1),b);
  assert.equal(pickReplica([a,b],id=>id==='i0'?1:4),a);
});

const listen=server=>new Promise(r=>server.listen(0,'127.0.0.1',()=>r(server.address().port)));
const close=server=>new Promise(r=>{server.closeAllConnections();server.close(r);});

test('concurrent pool requests use both engines; exact IDs, stale pools and other endpoints remain safe', {timeout:10000}, async()=>{
  const records=[], calls=[], release=[];
  let ready=[member(0),member(1)];
  const control={readyInstances:()=>ready,resolveInstance:id=>{
    const i=ready.find(i=>i.apiModelId===id||i.id===id||i.aliases.includes(id))??(!id&&ready.length===1?ready[0]:undefined);
    if(!i) throw Error('Choose a loaded model ID.'); return i;
  }};
  const serving={
    open:r=>{const row={...r,id:String(records.length),state:'queued'};records.push(row);return row;},
    mark:(id,r)=>Object.assign(records[Number(id)],r),
    finish:(id,r)=>Object.assign(records[Number(id)],r,{state:r.error?'error':'done'}),
    inFlightForInstance:id=>records.filter(r=>r.instanceId===id&&['queued','generating'].includes(r.state)).length,
  };
  const fetcher=async(url,opt)=>{
    const payload=JSON.parse(opt.body);calls.push({url,payload,authorization:opt.headers.authorization});
    if(payload.messages?.[0]?.content==='hold') await new Promise(r=>release.push(r));
    return new Response(JSON.stringify({model:payload.model,usage:{prompt_tokens:2,completion_tokens:3}}),{status:200,headers:{'content-type':'application/json'}});
  };
  const gateway=http.createServer(async(req,res)=>{
    let body=''; for await(const chunk of req)body+=chunk;
    await nativeGateway({req,res,path:req.url,body:JSON.parse(body),control,serving,fetcher});
  });
  const p=await listen(gateway);
  const post=(model,content='test',path='/v1/chat/completions',extra={})=>fetch('http://127.0.0.1:'+p+path,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({model,messages:[{role:'user',content}],...extra})});
  try {
    const pending=Array.from({length:4},()=>post(poolId,'hold'));
    for(let i=0;i<100&&release.length<4;i++)await new Promise(r=>setTimeout(r,10));
    assert.equal(release.length,4);
    assert.deepEqual(records.map(r=>r.instanceId),['i0','i1','i0','i1']);
    assert.deepEqual(calls.map(c=>c.authorization),['Bearer secret0','Bearer secret1','Bearer secret0','Bearer secret1']);
    release.splice(0).forEach(r=>r());
    const responses=await Promise.all(pending);for(const r of responses){assert.equal(r.status,200);await r.json();}
    assert.equal(serving.inFlightForInstance('i0'),0);
    const exact=await post('qwen-iq3--2');assert.equal(exact.status,200);assert.equal((await exact.json()).model,'qwen-iq3--2');
    const before=calls.length;
    for(const path of ['/v1/responses','/v1/messages']){const r=await post(poolId,'test',path);assert.equal(r.status,400);await r.text();}
    const mcp=await post(poolId,'test','/v1/chat/completions',{strata_mcp:true});assert.equal(mcp.status,400);await mcp.text();
    ready=[member(0)];
    const stale=await post(poolId);assert.equal(stale.status,404);await stale.text();assert.equal(calls.length,before);
    ready=[member(0,{apiModelId:poolId})];
    const collision=await post(poolId);assert.equal(collision.status,200);await collision.text();
  }finally{release.splice(0).forEach(r=>r());await close(gateway);}
});
