import { DecimalInput } from './DecimalInput';
import { tr } from '../lib/i18n';
import {nativeSettingsResponse,nativeSettingsValues} from '../lib/native-settings-response';
import { describeChange, type TunedChange } from '../lib/tune-values';
import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { refreshNative, useNative, nativeAction, type NativeField, type NativeJob } from '../lib/native';
import { Btn, ErrorNotice, Icon, Select } from './ui';
import { draftingChoices } from '../lib/drafting';
import { NativeMcpEditor } from './NativeMcpEditor';
import { choiceOptions, choiceValue, isNumberChoice, withChoice } from '../lib/speed-choice';
import { HY4_FAMILY, HY4_PARALLEL_CHOICES, INKLING_FAMILY, LING_FAMILY, NEMOCHONK_FAMILY, GLIMMER_FAMILY, DSV41_FAMILY, nativeCatalogModels } from '../lib/native-catalog';
import { GLIMMER_EFFORT_CHOICES, GLIMMER_PARALLEL_CHOICES } from '../lib/glimmer-catalog';
import { DSV41_EFFORT_CHOICES, DSV41_PARALLEL_CHOICES } from '../lib/dsv41-catalog';
import { QWEN4_FAMILY, QWEN4_EFFORT_CHOICES, QWEN4_PARALLEL_CHOICES, qwen4LoopReady, qwen4MtpReady, qwen4ParallelOffered, nativeFieldShown } from '../lib/qwen4';
/** Native engine fields that apply only to the Qwen Flash-Next engine (strata-hy4 ignores them). */
const HY4_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'parallel', 'effort_position', 'anthropic_thinking']);
/** Native engine fields that Inkling-2-Mini (strata-inkling) ignores — no thinking mode, and `parallel` (1..64) IS shown! */
const INKLING_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking']);
/** Native engine fields that Ling-3.2-Air (strata-ling32) ignores: the Flash-Next memory options, the drafting choice (its draft layer is the MTP switch), a thinking budget; `thinking` (the default of a request that says nothing) belongs to it alone. */
/** NemoChonk-Nano-95B-A7B (strata-nemochonk): the Flash-Next memory options, the drafting choice (its draft layer is the DMTP5 switch) and a thinking budget are not its; Concurrent requests (1 to 8) and the effort by default are. */
const NEMO_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking', 'thinking', 'parallel']);
const GLIMMER_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking', 'thinking']);
const DSV41_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking', 'thinking']);
const LING_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'parallel', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking']);
/** One of the speed features: what it is called, what it does, whether it is on by default, and the engine environment it writes outside its default (server/native-settings.mjs). */
interface SpeedSwitch {
    id: string;
    label: string;
    hint: string;
    default: 'on' | 'off';
    env: Record<string, string>;
    /** What an earlier test build wrote for the same state: it reads as set, and goes with it. */
    legacy?: Record<string, string>;
    /** The Expert settings group the row is in (Speed when not given). */
    group?: string;
    /** The two option names instead of On / Off (only the route tail skip choice has them since 0.2.17: its default option's word is "Off (default)"). */
    words?: { on: string; off: string };
    /** A value to choose instead of on / off (STRATA_ROUTE_TAIL_SKIP): [value, word] besides the default, which writes no entry. */
    choices?: [string, string][];
    /** Shown under the dropdown while a choice that is its own number is picked. */
    choiceNote?: string;
}
const switchGroup = (sw: SpeedSwitch) => sw.group ?? 'Speed';
const switchHas = (entries: Record<string, string> | undefined, env: Record<string, string> | undefined) => !!entries && Object.keys(entries).length > 0 && Object.entries(entries).every(([name, value]) => env?.[name] === value);
const switchIsSet = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchHas(sw.env, env) || switchHas(sw.legacy, env);
const switchIsOn = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchIsSet(sw, env) !== (sw.default === 'on');
export function NativeSettings({ model }: {
    model: string;
}) {
    const native = useNative();
    const [revision,setRevision]=useState(0);
    const [performance,setPerformance]=useState<{inherited?:Record<string,string>;backend?:string|null}>({});
    const [reloadId,setReloadId]=useState('');
    const [hints, setHints] = useState<Record<string, string>>({});   // a field's hint worded for this model (the Drafting size)
    const [switches, setSwitches] = useState<SpeedSwitch[]>([]);   // the speed switches that apply to this model on this PC
    const [tuned, setTuned] = useState<{ preset: { name: string } | null; changed: TunedChange[] } | null>(null);
    const [values, setValues] = useState<Record<string, any>>({}), [mcp, setMcp] = useState('{}'), [original, setOriginal] = useState(''), [text, setText] = useState(''), [tab, setTab] = useState('performance'), [pending, setPending] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState(''), [query, setQuery] = useState('');
    useEffect(() => {
        let active = true;
        setOriginal('');
        setValues({});
        setText('');
        setMcp('{}');
        setError('');
        setNotice('');
        void api.get<{
            values: Record<string, any>;
            mcp: Record<string, any>;
            tuned?: { preset: { name: string } | null; changed: TunedChange[] } | null;
            hints?: Record<string, string>;
            speedSwitches?: SpeedSwitch[];
            performance?: {inherited?:Record<string,string>;backend?:string|null};
        }>(`/api/native/models/${model}/settings`).then(input => {
            if (!active)
                return;
            setSwitches(input.speedSwitches ?? []);
            setPerformance(input.performance ?? {});
            setTuned(input.tuned ?? null);
            setHints(input.hints ?? {});
            const value = nativeSettingsResponse(input);
            setValues(value.values);
            setText(JSON.stringify(value.values, null, 2));
            setMcp(JSON.stringify(value.mcp ?? {}, null, 2));
            setOriginal(JSON.stringify({ values: value.values, mcp: value.mcp ?? {} }));
        }).catch(e => {
            if (active)
                setError(e.message);
        });
        return () => { active = false; };
    }, [model,revision]);
    const change = (id: string, value: any) => { const next = { ...values, [id]: value }; setValues(next); setText(JSON.stringify(next, null, 2)); setNotice(''); };
    /** The default removes the switch's environment entries, the other state writes them: the model's file then carries nothing for a default launch. */
    const changeSwitch = (sw: SpeedSwitch, on: boolean) => { const env = { ...(values.env ?? {}) }; const write = on !== (sw.default === 'on'); for (const [name, value] of Object.entries(sw.env)) { if (write) env[name] = value; else delete env[name]; } if (!write) for (const name of Object.keys(sw.legacy ?? {})) delete env[name]; change('env', env); };
    async function save() {
        setPending(true);
        setError('');
        try {
            const parsed = nativeSettingsValues(tab === 'json' ? JSON.parse(text) : values);
            const tools = JSON.parse(mcp);
            const input = await api.patch<{
                values: Record<string, any>;
                mcp: Record<string, any>;
            }>(`/api/native/models/${model}/settings`, { values: parsed, mcp: tools, base: JSON.parse(original ?? "{}").values });
            const result = nativeSettingsResponse(input);
            setValues(result.values);
            setMcp(JSON.stringify(result.mcp, null, 2));
            setText(JSON.stringify(result.values, null, 2));
            setOriginal(JSON.stringify({ values: result.values, mcp: result.mcp }));
            setNotice('Saved. Load the model again to apply these settings. A backup of the previous configuration was kept.');
            await refreshNative(true);
        }
        catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setPending(false);
        }
    }
    function chooseTab(next: string) {
        if (tab === 'json') {
            try {
                setValues(nativeSettingsValues(JSON.parse(text)));
            }
            catch {
                setError('Fix the JSON before changing tabs.');
                return;
            }
        }
        setTab(next);
    }
    const dirty = (() => {
        try {
            return original !== JSON.stringify({ values: tab === 'json' ? JSON.parse(text) : values, mcp: JSON.parse(mcp) });
        }
        catch {
            return true;
        }
    })();
    if (!original) return <details className="native-settings" open={!!error}>
      <summary className="native-settings__summary"><span>{tr('Native engine settings')}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>
      {error ? <><ErrorNotice message={tr('Couldn’t load model settings.')} next={tr('Check that the engine is connected and this model is installed, then try again.')} onRetry={() => setRevision(value => value + 1)}/><details className="native-settings-diagnostic"><summary className="small">{tr('Details')}</summary><p className="small muted">{error}</p></details></> : <p className="small muted" role="status">{tr('Reading saved settings…')}</p>}
    </details>;
    const family = (native?.catalog?.families ?? []).find(f => f.sizes.some(s => s.id === model))?.family ?? null;
    const isHy4 = family === HY4_FAMILY || /^hy4-flash/i.test(model);
    const isHy4Gguf = isHy4 && !/sq-\d+/i.test(model);        // Hy4.1-Flash GGUF defaults to C1 (parallel=1) with opt-in concurrency selector (1/2/4/8)
    const isInkling = family === INKLING_FAMILY || /^inkling-2-mini/i.test(model);
    const isLing = family === LING_FAMILY || /^ling-3\.2-air/i.test(model);
    const isQwen4 = family === QWEN4_FAMILY || /^qwen4-35b-a3b/i.test(model);
    const isNemo = family === NEMOCHONK_FAMILY || /^nemochonk/i.test(model);
    const isGlimmer = family === GLIMMER_FAMILY || /^(?:muse-glimmer|glimmer-)/i.test(model);
    const isDsv41 = family === DSV41_FAMILY || /^deepseek(?:-v4\.1-flash|41)/i.test(model);
    const withCustom = nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models);        // the person's own builds are versions here too (#8588): the raw catalog does not know them
    const ownQuant4 = isQwen4 && !withCustom.some(f => f.sizes.some(s => s.id === model && s.custom));        // Loop (2 steps) is for Strata's own Qwen4 quantization only
    const q4Size = withCustom.flatMap(f => f.sizes).find(s => s.id === model);
    const q4MtpReady = !isQwen4 || qwen4MtpReady(q4Size?.model, undefined, q4Size?.qwen4?.backend);        // a .strata build: the engine takes no MTP yet (qwen4_family.STRATA_BUILD_FLAG_READY)
    const q4LoopReady = ownQuant4 && qwen4LoopReady(q4Size?.model, q4Size?.qwen4?.backend);        // Loop (2 steps) per build and backend (qwen4_family.LOOP_READY)
    const q4ParallelOffered = ownQuant4 && qwen4ParallelOffered(q4Size?.model, q4Size?.qwen4?.backend);        // Concurrent requests: a .strata build on the standalone host, (the engine takes --parallel since 0.2.27)
    const q4ParallelLocked = q4ParallelOffered && values.q4_loop === 'on';        // Loop (2 steps) runs one request at a time
    // Fields that belong to one family only: Ling's (thinking default, draft layer, expert skip), Qwen4's (effort, draft layer, loop), NemoChonk's, Glimmer's, and DeepSeek-V4.1's (effort, draft layer)
    const ownField = (id: string) => nativeFieldShown(id, { isLing, isQwen4, ownQuant4, isNemo, isGlimmer, isDsv41 });
    const draftingOpts = isHy4 ? ['dfly2.1', 'dfly2', 'mtp', 'off'] : isInkling ? ['dflash2', 'off'] : draftingChoices(family, native?.capabilities?.dflash2);
    const draftingOffered = !!draftingOpts;
    const rows = (native?.fields ?? []).filter(f => (f.id !== 'drafting' || draftingOffered) && (!isHy4 || !HY4_HIDDEN_FIELDS.has(f.id) || (isHy4Gguf && f.id === 'parallel')) && (!isInkling || !INKLING_HIDDEN_FIELDS.has(f.id)) && (!isLing || !LING_HIDDEN_FIELDS.has(f.id)) && (!isNemo || !NEMO_HIDDEN_FIELDS.has(f.id)) && (!isGlimmer || !GLIMMER_HIDDEN_FIELDS.has(f.id)) && (!isDsv41 || !DSV41_HIDDEN_FIELDS.has(f.id)) && (!isQwen4 || !LING_HIDDEN_FIELDS.has(f.id) || (f.id === 'parallel' && q4ParallelOffered)) && ownField(f.id) && `${tr(f.label)} ${f.id} ${tr(f.group)}`.toLowerCase().includes(query.toLowerCase())).map(f => f.id === 'drafting' && draftingOpts ? { ...f, choices: draftingOpts } : f);
    const qfn = ['qwen','coder','unsloth','gyro','swift','nvfp4'].includes(family ?? '') || /qwen3[._-]8.*flash[-_ ]?next/i.test(model);
    const cuda = performance.backend === 'cuda' || (!performance.backend && (native?.hardware?.gpus ?? []).some(g => /nvidia|a40|rtx/i.test(g.name)));
    const a40 = cuda && (native?.hardware?.gpus ?? []).filter(g => /\bA40\b/i.test(g.name) && g.usable !== false).length >= 2;
    const instances = (native?.instances ?? []).filter(i => i.model === model);
    const activeJob = (native?.jobs ?? []).some(j => j.state === 'running');
    const reloadJob = (native?.jobs ?? []).find(j => j.id === reloadId);
    const ready = instances.filter(i => i.status === 'ready');
    const [on,off] = ['1','0'];
    const envRows: {name:string;label:string;hint:string;choices:string[]}[] = cuda ? [
        {name:'STRATA_CUDA_P2P',label:'Direct GPU-to-GPU transfer',hint:'1: verify both directions before direct transfers. 0: force staging. Auto preserves engine policy.',choices:['auto',on,off]},
        {name:'CUDA_MODULE_LOADING',label:'CUDA module loading',hint:'LAZY defers unused modules; EAGER moves loading to startup.',choices:['LAZY','EAGER']},
        {name:'CUDA_DEVICE_MAX_CONNECTIONS',label:'CUDA stream connections',hint:'Experiment with compute/copy scheduling; larger is not always faster.',choices:['1','2','4','8','16','32']},
        {name:'STRATA_ADMIT_SHORT_FIRST',label:'Prioritize short prefill requests',hint:'Token threshold; 0 disables. Long requests age into priority after the wait limit.',choices:['0','512','1024','2048','4096']},
        {name:'STRATA_ADMIT_MAX_WAIT_S',label:'Long-request aging (seconds)',hint:'Applies when short-first admission is enabled.',choices:['5','10','20','30','60']},
        {name:'CUDA_CACHE_MAXSIZE',label:'CUDA JIT disk cache (bytes)',hint:'Size limit only. The existing Docker cache volume and CUDA version are unchanged.',choices:['268435456','536870912','1073741824','2147483648','4294967296']},
        ...(qfn ? [
            {name:'STRATA_SPLIT_ENGINE',label:'QFN memory placement',hint:'Auto checks both GPUs. 0 keeps GPU + RAM layer split. 1 requests all-expert GPU split only if it fits. A forced Docker setting wins.',choices:['auto',off,on]},
            {name:'STRATA_PREFILL_HELP',label:'Idle GPU prompt helper (experimental)',hint:'Lends the idle split stage to the active stage for eligible streamed experts; may change rounding.',choices:[on,off]},
            {name:'STRATA_PREFILL_HELP_P2P',label:'Direct P2P for prompt helper (experimental)',hint:'Requires verified P2P and the prompt helper. Falls back to mapped host memory; benchmark before use.',choices:[on,off]},
            {name:'STRATA_PREFILL_HELP_FRAC',label:'Prompt helper share',hint:'Inherit uses the engine’s adaptive share. Fixed shares can slow long prompts.',choices:['0','0.2','0.3','0.4','0.5']},
            {name:'STRATA_KVA',label:'Faster long prompts (experimental)',hint:'QFN KVA; only eligible prompt shapes use it.',choices:[on,off]},
            {name:'STRATA_SPLIT_OWN',label:'Per-GPU prompt buffers (experimental)',hint:'Uses memory on each stage; auto limits the buffer budget. Output may differ slightly.',choices:['auto',on,off]},
            {name:'STRATA_SPLIT_MTP_BATCH',label:'Batched draft prompt KV (experimental)',hint:'Only supported native packs and compatible draft K/V formats.',choices:[on,off]},
            {name:'STRATA_PREFILL_PIPE',label:'Prompt pipeline ratio (experimental)',hint:'Choose chunking ratio; calibrate on the target GPUs. Inherit uses the engine default.',choices:['0.5','1','2','4']},
            {name:'STRATA_SPLIT_RING',label:'Streamed expert ring slots (experimental)',hint:'Larger rings consume pinned RAM/VRAM; inherit preserves the existing planner.',choices:['0','32','64','96']},
            {name:'STRATA_SPLIT_CHUNK16K',label:'Larger prompt chunks (experimental)',hint:'Retains the higher chunk ceiling where supported; can increase VRAM usage.',choices:[on,off]},
            {name:'STRATA_SPLIT_OVERLAP',label:'Overlapped stage hand-off (experimental)',hint:'Benchmark; no established NVIDIA throughput gain.',choices:[on,off]},
            {name:'STRATA_STAGE_TRIM',label:'Stage-local dense weights',hint:'Default trim releases memory for experts. Off retains weights for every stage.',choices:[on,off]},
        ] : []),
    ] : [];
    function changeEnv(name:string,value:string) {
        const env={...(values.env ?? {})};if(value==='')delete env[name];else env[name]=value;change('env',env);
    }
    function applyA40(slots:number) {
        const env:Record<string,string>={...(values.env ?? {}),STRATA_CUDA_P2P:'1',STRATA_PREFILL_HELP:'0',STRATA_PREFILL_HELP_P2P:'0'};
        delete env.STRATA_PREFILL_HELP_FRAC;
        // Do not change the memory planner, context or GPU placement. The experimental helper stays independent.
        const next={...values,env,parallel:slots,batchMtp:false};
        setValues(next);setText(JSON.stringify(next,null,2));setNotice('');
    }
    async function reload(instanceId:string) {
        if(dirty||pending||activeJob)return;
        setPending(true);setError('');setNotice('');
        try{const j=await nativeAction<NativeJob>('operations',{kind:'load',args:{model,reloadInstanceId:instanceId}});setReloadId(j.id);}
        catch(e){setError(e instanceof Error?e.message:String(e));}
        finally{setPending(false);}
    }
    const switchRows = switches.filter(sw => `${tr(sw.label)} ${sw.id} ${tr(switchGroup(sw))}`.toLowerCase().includes(query.toLowerCase()));
    // A choice switch (owner, 0.2.16: STRATA_ROUTE_TAIL_SKIP): the default writes no entry, every other choice writes its value (src/lib/speed-choice.ts). 0.2.17: the default is Off, On is 7.
    const choiceRow = (sw: SpeedSwitch) => { const known = choiceValue(sw, values.env), numbered = isNumberChoice(sw, known);
        return <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small>{tr(numbered && sw.choiceNote ? <small>{tr(sw.choiceNote)}</small> : null)}</span><Select ariaLabel={tr(sw.label)} value={known} options={choiceOptions(sw)} onChange={v => change('env', withChoice(sw, values.env, v))}/></label>; };
    const switchRow = (sw: SpeedSwitch) => sw.choices?.length ? choiceRow(sw) : <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small></span><Select ariaLabel={tr(sw.label)} value={switchIsOn(sw, values.env) ? 'on' : 'off'} options={sw.words ? [{ value: sw.default, label: sw.words[sw.default] }, { value: sw.default === 'on' ? 'off' : 'on', label: sw.words[sw.default === 'on' ? 'off' : 'on'] }] : sw.default === 'on' ? [{ value: 'on', label: 'On (recommended)' }, { value: 'off', label: 'Off' }] : [{ value: 'off', label: 'Off (recommended)' }, { value: 'on', label: 'On' }]} onChange={v => changeSwitch(sw, v === 'on')}/></label>;
    return <details className="native-settings" open><summary className="native-settings__summary"><span>{tr("Performance, concurrency & .env")}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>{tr(tuned?.changed?.length ? <div className="native-tuned"><p className="small"><strong>{tr("Your tuning '{0}' sets", [tuned.preset?.name ?? ''])}</strong></p><ul>{tuned.changed.map(c => { const d = describeChange(c); return <li key={c.flag}><span>{d.name}</span><b>{d.now || tr('off')}</b>{d.was !== null ? <small className="muted">{tr("was {0}", [d.was])}</small> : null}</li>; })}</ul></div> : null)}<p className="small muted">{tr(!original ? 'Reading saved settings… ' : '')}{tr("Settings for this model. Blank values use Strata\u2019s defaults.")}</p><div className="native-settings__toolbar"><div className="editor-tabs" role="tablist" aria-label={tr("Native settings editor")}>{tr(['performance', 'fields', 'json', 'tools'].map(t => <button key={t} role="tab" aria-selected={tab === t} onClick={() => chooseTab(t)}>{tr(t === 'performance' ? 'Performance & .env' : t === 'fields' ? 'Parameters' : t === 'json' ? 'JSON' : 'MCP tools')}</button>))}</div>{tr(tab === 'fields' ? <input className="st-input native-settings__search" type="search" aria-label={tr("Search native parameters")} placeholder={tr("Search parameters…")} value={query} onChange={e => setQuery(e.target.value)}/> : null)}</div>
  {tab === 'performance' ? <>
    <section className="native-settings-group"><h3 className="h4">{tr('Concurrent requests & reload')}</h3>
      <p className="small muted">{tr('Request slots are not user accounts. More users can share the API, but excess requests wait; each active slot consumes memory. The engine can reduce the requested count to fit.')}</p>
      {qfn ? <label className="native-setting-row"><span><strong>{tr('Requested concurrent requests (QFN)')}</strong><small>{tr('Auto aims for 4, subject to the memory planner and drafter. 1–8 ordinary batch slots.')}</small></span><Select ariaLabel={tr('Requested concurrent requests')} value={values.parallel==null?'':String(values.parallel)} options={[{value:'',label:'Auto'},...Array.from({length:8},(_,i)=>({value:String(i+1),label:String(i+1)}))]} onChange={v=>change('parallel',v===''?null:Number(v))}/></label> : <p className="small muted">{tr('Other architectures use their own supported concurrency choices in Parameters.')}</p>}
      {rows.filter(f=>['max_queue','queue_timeout'].includes(f.id)||(qfn&&['batchMtp','vram_elastic','vram_reserve_mib','split_skip_if_fits','gpu_order','prompt_cache_spread'].includes(f.id))).map(f=><label key={f.id} className="native-setting-row"><span><strong>{tr(f.label)}</strong><small>{tr(f.hint ?? '')}</small></span><NativeFieldInput field={f} value={values[f.id]} onChange={v=>change(f.id,v)}/></label>)}
      {instances.length===0 ? <p className="small muted">{tr('Load this model to see actual slots and queue activity.')}</p> : instances.map(i=><div key={i.id} className="native-setting-row"><span><strong>{i.apiModelId} · {i.gpus.map(g=>'GPU '+(g+1)).join(', ') || 'CPU'}</strong><small>{i.status} · {tr('Slots')}: {i.metrics?.live?.parallel ?? '—'} · {tr('In flight')}: {i.metrics?.live?.running ?? '—'} · {tr('Queued')}: {i.metrics?.live?.queued ?? '—'}</small></span><Btn disabled={dirty||pending||activeJob||i.status!=='ready'} onClick={()=>void reload(i.id)}>{tr('Reload this instance')}</Btn></div>)}
      {reloadJob ? <p role="status" className="small">{reloadJob.error ?? reloadJob.summary}</p> : null}
      {dirty && ready.length ? <p className="small muted">{tr('Save changes before reloading. Active requests must finish first; other instances stay loaded.')}</p> : null}
    </section>
    {a40 && qfn ? <section className="native-settings-group"><h3 className="h4">2 × NVIDIA A40 · QFN</h3><p className="small muted">{tr('Choose a starting profile; select the two cards in GPU placement. Memory planning is unchanged. Measure C1, C4 and C8 on this server; experimental acceleration is separate.')}</p><div className="native-settings-actions"><Btn disabled={pending} onClick={()=>applyA40(1)}>{tr('Low latency · C1')}</Btn><Btn disabled={pending} onClick={()=>applyA40(4)}>{tr('Throughput · C4')}</Btn><Btn disabled={pending} onClick={()=>applyA40(8)}>{tr('Throughput · C8')}</Btn></div></section> : null}
    {envRows.length ? <section className="native-settings-group"><h3 className="h4">{tr('Engine environment (.env overrides)')}</h3><p className="small muted">{tr('Per-model overrides are stored with the model in the data volume. Inherit removes the override; it does not edit the host’s Docker .env. Changes apply on reload.')}</p>
    {envRows.map(r=>{const current=values.env?.[r.name]??'';const inherited=performance.inherited?.[r.name];return <label className="native-setting-row" key={r.name}><span><strong>{tr(r.label)}</strong><small>{r.name} · {tr(r.hint)}</small></span><Select ariaLabel={r.name} value={current} options={[{value:'',label:inherited===undefined?'Inherit':('Inherit ('+inherited+')')},...r.choices.map(v=>({value:v,label:v})),...(current&&!r.choices.includes(current)?[{value:current,label:current}]:[])]} onChange={v=>changeEnv(r.name,v)}/></label>;})}
    </section> : null}
    </> : tr(tab === 'fields' ? <>{tr(['Responses', 'GPU & memory', 'Serving', 'Image reading', 'Tools', 'Recovery'].map(group => rows.some(f => f.group === group) || switchRows.some(sw => switchGroup(sw) === group) ? <section className="native-settings-group" key={group}><h3 className="h4">{tr(group)}</h3>{tr(rows.filter(f => f.group === group).map(f => <label className="native-setting-row" key={f.id}><span><strong>{tr(f.id === 'q4_loop' && !q4LoopReady ? "Loop (2 steps) - coming soon" : f.id === 'q4_mtp' && !q4MtpReady ? "Draft layer (MTP) - coming with the engine" : f.label)}</strong>{tr(f.supported === false ? <small>{tr("Requires a newer Strata installation.")}</small> : f.hint ? <small>{tr(f.id === 'q4_loop' && !q4LoopReady ? "Coming soon: Loop (2 steps) needs engine support that is not in this release yet. It stays off for now." : f.id === 'q4_mtp' && !q4MtpReady ? "Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now." : f.id === 'parallel' && q4ParallelLocked ? "Loop (2 steps) runs one request at a time." : hints[f.id] ?? f.hint)}</small> : null)}</span><NativeFieldInput field={f} value={values[f.id]} loopReady={q4LoopReady} mtpReady={q4MtpReady} dflash2Ready={q4Size?.qwen4?.dflash2_ready === true} parallelChoices={isHy4Gguf && f.id === 'parallel' ? HY4_PARALLEL_CHOICES : isDsv41 && f.id === 'parallel' ? DSV41_PARALLEL_CHOICES : isGlimmer && f.id === 'parallel' ? GLIMMER_PARALLEL_CHOICES : q4ParallelOffered && f.id === 'parallel' ? QWEN4_PARALLEL_CHOICES : undefined} parallelLocked={q4ParallelLocked} parallelDefault={q4Size?.qwen4?.parallel_default} onChange={v => change(f.id, v)}/></label>))}{tr(switchRows.filter(sw => switchGroup(sw) === group).map(switchRow))}</section> : null))}{tr(switchRows.some(sw => switchGroup(sw) === 'Speed') ? <section className="native-settings-group"><h3 className="h4">{tr("Speed")}</h3>{tr(switchRows.filter(sw => switchGroup(sw) === 'Speed').map(switchRow))}</section> : null)}<section className="native-settings-group"><h3 className="h4">{tr("Sampling")}</h3>{tr([['temperature', 'Temperature'], ['top_p', 'Top-p'], ['top_k', 'Top-k'], ['min_p', 'Min-p'], ['repetition_penalty', 'Repetition penalty'], ['presence_penalty', 'Presence penalty'], ['frequency_penalty', 'Frequency penalty'], ['penalty_last_n', 'Penalty window'], ['seed', 'Seed']].map(([id, label]) => <label className="native-setting-row" key={id}><span><strong>{tr(label)}</strong></span><DecimalInput ariaLabel={tr("Native {0}", [label])} value={values.sampling?.[id] ?? null} onChange={n => { const sampling = { ...values.sampling }; if (n === null) delete sampling[id]; else sampling[id] = n; change('sampling', sampling); }}/></label>))}</section></> : tab === 'json' ? <><p className="small muted">{tr("Engine arguments and STRATA or approved CUDA environment flags are editable here. Program paths and network access remain managed by the host.")}</p><textarea className="st-input native-json" aria-label={tr("Native configuration JSON")} spellCheck={false} value={text} onChange={e => { setText(e.target.value); setNotice(''); }}/></> : <><p className="small muted">{tr("Add local programs or HTTP MCP servers. Connected tools can read or change the resources you give them access to. Enable tools in chat when you want the model to use them.")}</p><NativeMcpEditor text={mcp} onChange={value => { setMcp(value); setNotice(''); }}/><details><summary className="small">{tr("Configuration example")}</summary><pre className="native-example">{'{\n  "files": {\n    "command": "npx",\n    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/your/folder"],\n    "disabled": false\n  }\n}'}</pre><p className="xs muted">{tr("Saved credentials are masked. Keep the mask to preserve an existing value; type a new value to replace it.")}</p></details></>)}
  <div className="native-settings-actions"><Btn disabled={pending || !original || !dirty} variant="primary" onClick={() => void save()}>{tr(pending ? 'Saving…' : 'Save settings')}</Btn><Btn disabled={pending} onClick={() => { const saved = JSON.parse(original || '{"values":{},"mcp":{}}'); setValues(saved.values); setText(JSON.stringify(saved.values, null, 2)); setMcp(JSON.stringify(saved.mcp, null, 2)); setError(''); }}>{tr("Restore saved")}</Btn></div>{tr(notice ? <p role="status" className="small">{tr(notice)}</p> : null)}{tr(error ? <ErrorNotice message={error} onRetry={() => setRevision(value => value + 1)}/> : null)}
 </details>;
}
function NativeFieldInput({ field, value, onChange, loopReady, mtpReady, dflash2Ready, parallelChoices, parallelLocked, parallelDefault }: {
    field: NativeField;
    value: any;
    onChange: (v: any) => void;
    loopReady?: boolean;
    mtpReady?: boolean;
    dflash2Ready?: boolean;
    parallelChoices?: readonly number[];
    parallelDefault?: number;
    parallelLocked?: boolean;
}) {
    if (field.type === 'array')
        return <NativeAliases field={field} value={value} onChange={onChange}/>;
    if (field.type === 'boolean')
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value === null || value === undefined ? '' : String(value)} options={[{ value: '', label: 'Default' }, { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onChange={v => onChange(v === '' ? null : v === 'true')}/>;
    if (field.id === 'ling_skip')    // Expert skip: Off (the default) or Medium, in words; a value written by hand stays as it is until the person picks one of the two
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'off'} options={[{ value: 'off', label: tr("Off") }, { value: 'medium', label: tr("Medium") }, ...(value === 'custom' ? [{ value: 'custom', label: tr("Custom (set in the run config)") }] : [])]} onChange={v => onChange(String(v))}/>;
    if (field.id === 'effort')    // Qwen4-35B-A3B's four thinking levels, in words (High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'high'} options={QWEN4_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'glimmer_effort')    // Meta Muse-Glimmer 1.5's four ATEM effort levels (X-High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'xhigh'} options={GLIMMER_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'dsv41_effort')    // DeepSeek-V4.1-Flash-1214's five effort levels (High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'high'} options={DSV41_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'q4_mtp' && mtpReady === false)    // a .strata build: no draft layer yet
        return <Select disabled ariaLabel={tr(field.label)} value="off" options={[{ value: 'off', label: tr("Off") }]} onChange={() => {}}/>;
    if (field.id === 'q4_mtp') {
        const opts = ['auto', 'on', ...(dflash2Ready ? ['dflash2'] : []), 'off'];
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={!dflash2Ready && value === 'dflash2' ? 'auto' : (value ?? '')} options={[{ value: '', label: 'Default' }, ...opts.map(v => ({ value: v, label: v === 'dflash2' ? 'DFlash2' : v }))]} onChange={v => onChange(v || null)}/>;
    }
    if (field.id === 'parallel' && parallelChoices)    // Qwen4 .strata: 1 to 64 requests at once; nothing saved shows the measured default of this card (the catalog row's parallel_default); 1 and disabled while Loop is on
        return <Select disabled={field.supported === false || parallelLocked} ariaLabel={tr(field.label)} value={parallelLocked ? '1' : String(value ?? parallelDefault ?? 1)} options={parallelChoices.map(n => ({ value: String(n), label: String(n) }))} onChange={v => onChange(Number(v))}/>;
    if (field.id === 'q4_loop')    // Loop (2 steps): Off (the default) or On; disabled ("coming soon") until the engine supports it
        return <Select disabled={field.supported === false || !loopReady} ariaLabel={tr(field.label)} value={loopReady ? value ?? 'off' : 'off'} options={[{ value: 'off', label: tr("Off") }, { value: 'on', label: tr("On") }]} onChange={v => onChange(String(v))}/>;
    if (field.type === 'enum')
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? ''} options={[{ value: '', label: 'Default' }, ...(field.choices ?? []).map(v => ({ value: v, label: v }))]} onChange={v => onChange(v || null)}/>;
    if (field.type === 'number')
        return <DecimalInput disabled={field.supported === false} ariaLabel={tr(field.label)} placeholder={tr("Default")} value={value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? null : Number(value)} onChange={onChange}/>;
    return <input disabled={field.supported === false} className="st-input" aria-label={tr(field.label)} placeholder={tr("Default")} value={Array.isArray(value) ? value.join(', ') : value ?? ''} onChange={e => onChange(e.target.value === '' ? null : field.type === 'array' ? e.target.value.split(',').map(s => s.trim()).filter(Boolean) : field.type === 'number' ? Number(e.target.value) : e.target.value)}/>;
}
function NativeAliases({ field, value, onChange }: {
    field: NativeField;
    value: any;
    onChange: (value: any) => void;
}) { const [draft, setDraft] = useState(Array.isArray(value) ? value.join(', ') : ''); useEffect(() => setDraft(Array.isArray(value) ? value.join(', ') : ''), [JSON.stringify(value)]); return <input className="st-input" aria-label={tr(field.label)} disabled={field.supported === false} placeholder={tr("chat, coding")} value={draft} onChange={e => setDraft(e.target.value)} onBlur={() => onChange(draft.trim() ? draft.split(',').map(v => v.trim()).filter(Boolean) : null)}/>; }
