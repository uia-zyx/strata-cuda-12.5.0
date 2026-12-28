import assert from 'node:assert/strict';
import test from 'node:test';
import { createControl } from '../server/control-runtime.mjs';

const controlConfig = dir => ({ dir, python: 'python3', cli: `${dir}/strata.py` });
const report = version => ({ usable: true, engine: { version } });

test('passive engine status on all platforms joins a pending CLI read and expires a usable result', async () => {
  let time = 0;
  const reads = [];
  const control = createControl({
    control: controlConfig('/first'),
    now: () => time,
    run: () => new Promise(resolve => reads.push(value => resolve({ code: 0, json: value }))),
  });

  const first = control.engine({ passive: true });
  const parallel = control.engine({ passive: true });
  await Promise.resolve();
  assert.equal(reads.length, 1);
  reads[0](report('0.1.1'));
  assert.deepEqual(await Promise.all([first, parallel]), [report('0.1.1'), report('0.1.1')]);

  time = 44_999;
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.1'));
  assert.equal(reads.length, 1);
  time = 45_000;
  const later = control.engine({ passive: true });
  assert.equal(reads.length, 2);
  reads[1](report('0.1.2'));
  assert.deepEqual(await later, report('0.1.2'));
});

test('passive engine status retries a missing component or subprocess error', async () => {
  const answers = [
    { code: 5, json: { usable: false, notice: 'No engine installed.' } },
    new Error('could not start Control'),
    { code: 0, json: report('0.1.2') },
  ];
  const control = createControl({
    control: controlConfig('/install'),
    run: async () => {
      const next = answers.shift();
      if (next instanceof Error) throw next;
      return next;
    },
  });
  assert.equal((await control.engine({ passive: true })).usable, false);
  await assert.rejects(control.engine({ passive: true }), /could not start Control/);
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.2'));
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.2'));
  assert.equal(answers.length, 0);
});

test('explicit backend bypasses passive cache and fresh default reads invalidate a pending result', async () => {
  const reads = [];
  const control = createControl({
    control: controlConfig('/install'),
    run: args => new Promise(resolve => {
      reads.push({ args, complete: value => resolve({ code: 0, json: value }) });
    }),
  });
  const stale = control.engine({ passive: true });
  const explicit = control.engine({ backend: 'hip', passive: true });
  assert.deepEqual(reads[1].args.slice(-2), ['--backend', 'hip']);
  reads[1].complete(report('explicit'));
  assert.deepEqual(await explicit, report('explicit'));

  const direct = control.engine();
  reads[2].complete(report('direct'));
  assert.deepEqual(await direct, report('direct'));
  reads[0].complete(report('stale'));
  assert.deepEqual(await stale, report('stale'));

  const next = control.engine({ passive: true });
  assert.equal(reads.length, 4);
  reads[3].complete(report('next'));
  assert.deepEqual(await next, report('next'));
});

test('switching Control drops a pending passive result from the old installation', async () => {
  const reads = [];
  const control = createControl({
    control: controlConfig('/old'),
    run: () => new Promise(resolve => reads.push(value => resolve({ code: 0, json: value }))),
  });
  const old = control.engine({ passive: true });
  assert.equal(control.reload({ find: () => controlConfig('/new') }), true);
  const next = control.engine({ passive: true });
  reads[1](report('new'));
  assert.deepEqual(await next, report('new'));
  reads[0](report('old'));
  assert.deepEqual(await old, report('old'));
  const cached = control.engine({ passive: true });
  assert.equal(reads.length, 2);
  assert.deepEqual(await cached, report('new'));
});

test('switching the installed engine invalidates the usable passive report', async () => {
  let version = '0.1.1';
  let polls = 0;
  const control = createControl({
    control: controlConfig('/install'),
    run: async args => {
      if (args[1] === 'use') {
        version = '0.1.2';
        return { code: 0, json: { ok: true } };
      }
      polls++;
      return { code: 0, json: report(version) };
    },
  });
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.1'));
  await control.useEngine({ family: 'sycl', folder: 'new' });
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.2'));
  assert.equal(polls, 2);
});


test('a shape-only engine report is cached for Docker and other hosts', async () => {
  let reads = 0;
  const value = { usable: false, shapes: [{ shape: 'glimmer', usable: true }] };
  const control = createControl({ control: controlConfig('/install'), run: async () => { reads++; return { code: 5, json: value }; } });
  assert.deepEqual(await control.engine({ passive: true }), value);
  assert.deepEqual(await control.engine({ passive: true }), value);
  assert.equal(reads, 1);
});

test('passive downloads join one CLI read and poll idle queues less often than active queues', async () => {
  let time = 0;
  const reads = [];
  const control = createControl({ control: controlConfig('/install'), now: () => time,
    run: () => new Promise(resolve => reads.push(value => resolve({ code: 0, json: value }))) });
  const idle = { ok: true, active: 0, items: [] };
  const active = { ok: true, active: 1, items: [{ id: 'a', percent: 5 }] };
  const first = control.downloadsList({ passive: true });
  const parallel = control.downloadsList({ passive: true });
  assert.equal(reads.length, 1);
  reads[0](idle);
  assert.deepEqual(await Promise.all([first, parallel]), [idle, idle]);
  time = 9_999;
  assert.deepEqual(await control.downloadsList({ passive: true }), idle);
  assert.equal(reads.length, 1);
  time = 10_000;
  const next = control.downloadsList({ passive: true });
  reads[1](active);
  assert.deepEqual(await next, active);
  time = 10_999;
  assert.deepEqual(await control.downloadsList({ passive: true }), active);
  assert.equal(reads.length, 2);
  time = 11_000;
  const fresh = control.downloadsList({ passive: true });
  reads[2](idle);
  assert.deepEqual(await fresh, idle);
});

test('download mutations and Control reload invalidate in-flight passive snapshots', async () => {
  const reads = [];
  const control = createControl({ control: controlConfig('/old'), run: async args => {
    if (args[1] !== 'list') return { code: 0, json: { ok: true, item: { id: 'a' } } };
    return new Promise(resolve => reads.push(value => resolve({ code: 0, json: value })));
  }});
  const old = control.downloadsList({ passive: true });
  await control.downloadsAdd('/models');
  const current = control.downloadsList({ passive: true });
  reads[1]({ ok: true, active: 1 });
  assert.equal((await current).active, 1);
  reads[0]({ ok: true, active: 0 });
  assert.equal((await old).active, 0);
  assert.equal((await control.downloadsList({ passive: true })).active, 1);
  await control.downloadsAction('pause', 'a');
  const paused = control.downloadsList({ passive: true });
  reads[2]({ ok: true, active: 0 });
  assert.equal((await paused).active, 0);
  assert.equal(control.reload({ find: () => controlConfig('/new') }), true);
  const reloaded = control.downloadsList({ passive: true });
  reads[3]({ ok: true, active: 2 });
  assert.equal((await reloaded).active, 2);
});

test('download list failures never cache a stale or failed read', async () => {
  let reads = 0;
  const control = createControl({ control: controlConfig('/install'), run: async () => {
    if (++reads === 1) throw new Error('could not start Control');
    return { code: 0, json: { ok: true, active: 0 } };
  }});
  await assert.rejects(control.downloadsList({ passive: true }), /could not start Control/);
  assert.equal((await control.downloadsList({ passive: true })).active, 0);
  assert.equal(reads, 2);
});
