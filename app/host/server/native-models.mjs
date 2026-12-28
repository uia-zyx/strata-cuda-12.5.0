/** The native model list for GET /v1/models. meta.n_ctx is the context window in tokens, the key serve/server.py uses; it is left out when unknown, never 0 (#351, #3931).
 * #6180: the rows mirror the rest of the engine's /v1/models shape too — a status object, architecture modalities, and one entry per alias
 * (an alias row repeats its instance's entry with the id swapped and alias_of naming the canonical id), so a client that auto-detects
 * through the app sees the same thing as through the engine's private port. */
const tokens = value => Number.isInteger(value) && value > 0 ? value : undefined;

/** Opt-in alias for one identical model on separate single-GPU engines.
 * Never mix model tags, contexts, engine versions, architectures or modalities. */
export function replicaPools(instances) {
  const groups = new Map(), reserved = new Set();
  for (const i of instances ?? []) {
    for (const name of [i.id, i.apiModelId, ...(i.aliases ?? [])]) reserved.add(name);
    if (i.status !== 'ready' || typeof i.model !== 'string' || !i.model) continue;
    if (!groups.has(i.model)) groups.set(i.model, []);
    groups.get(i.model).push(i);
  }
  const pools = new Map();
  const context = i => tokens(i.metrics?.engine?.max_context) ?? tokens(i.context);
  const signature = i => JSON.stringify([i.arch ?? null, i.engineVersion ?? null, context(i) ?? null, !!i.vision]);
  for (const [model, members] of groups) {
    const id = model + '--pool';
    if (members.length < 2 || reserved.has(id)) continue;
    if (!members.every(i => i.id && i.apiModelId && i.gpus?.length === 1 && i.gpus[0] != null && signature(i) === signature(members[0]))) continue;
    if (new Set(members.map(i => String(i.gpus[0]))).size !== members.length) continue;
    pools.set(id, members);
  }
  return pools;
}

/** All gateway requests are registered synchronously before forwarding, including
 * queued ones. Prefer an idle engine, then the least outstanding work per slot. */
export function pickReplica(members, inFlight) {
  let best, bestLoad = Infinity, bestCapacity = 0;
  for (const i of members) {
    const capacity = tokens(i.parallel) ?? 1;
    const load = inFlight(i.id) / capacity;
    if (load < bestLoad || (load === bestLoad && capacity > bestCapacity)) {
      best = i; bestLoad = load; bestCapacity = capacity;
    }
  }
  return best;
}

export function nativeModelEntries(instances) {
  const rows = [];
  for (const i of instances ?? []) {
    if (i.status !== 'ready') continue;
    const n_ctx = tokens(i.metrics?.engine?.max_context) ?? tokens(i.context);
    // #5893: also as context_length, the field OpenAI-style clients read; a client that needs the window then has no reason to use the
    // engine's private port, whose key is new at every load
    const entry = {
      id: i.apiModelId,
      object: 'model',
      owned_by: 'strata',
      status: { value: 'loaded' },
      architecture: { input_modalities: i.vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
      ...(n_ctx ? { context_length: n_ctx } : {}),
      meta: { instanceId: i.id, gpus: i.gpus, label: i.label, aliases: i.aliases, ...(n_ctx ? { n_ctx } : {}) },
    };
    rows.push(entry);
    // Alias rows mirror the engine: full entries that name their canonical id. The app's default alias is often the model tag itself,
    // so an alias equal to the canonical id is skipped rather than duplicating the row.
    for (const alias of i.aliases ?? []) {
      if (typeof alias !== 'string' || !alias || alias === i.apiModelId) continue;
      rows.push({ ...entry, id: alias, alias_of: i.apiModelId });
    }
  }
  for (const [id, members] of replicaPools(instances)) {
    const entry = rows.find(row => row.id === members[0].apiModelId && !row.alias_of);
    if (!entry) continue;
    rows.push({ ...entry, id, meta: {
      pool: true, instanceIds: members.map(i => i.id), gpus: members.flatMap(i => i.gpus),
      label: members[0].label, endpoints: ['/v1/chat/completions'],
      ...(entry.meta.n_ctx ? { n_ctx: entry.meta.n_ctx } : {}),
    } });
  }
  return rows;
}
