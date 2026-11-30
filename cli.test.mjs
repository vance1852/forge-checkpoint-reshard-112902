import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('.', import.meta.url));

function cli(...args) {
  const out = execFileSync(process.execPath, [join(root, 'cli.mjs'), ...args], { encoding: 'utf8' });
  return JSON.parse(out);
}

test('cli plan：为快照编译迁移计划', () => {
  const plan = cli('plan', join(root, 'fixtures'));
  assert.equal(plan.storages.W.recoverable.step, 7);
  assert.equal(plan.storages.M.mixedCoverage, true);
  assert.deepEqual(plan.pending.M, [{ rect: [0, 4, 0, 2], version: { epoch: 1, step: 7 } }]);
  assert.equal(plan.steps.length, 2); // 只有 W 的两片可调度
  assert.equal(plan.blocked.length, 2);
});

test('cli load：分批交接后给出可装载结果', () => {
  const { batches, result } = cli('load', join(root, 'fixtures'));
  assert.equal(batches.length, 2);
  assert.deepEqual(batches[0].resumable, []);
  assert.equal(batches[1].resumable[0].version.step, 7);
  const w0 = result.results.find(r => r.tensor === 'W' && r.tile === 0);
  assert.deepEqual(w0.values, [1, 5, 9, 13, 2, 6, 10, 14]);
  assert.equal(result.results.find(r => r.tensor === 'M' && r.tile === 1).origin, 'committed');
});

test('cli assess：新设备布局下给出仍待交接区段与可装载结果', () => {
  const out = cli('assess', join(root, 'fixtures'), '--load', 'two by tile rows 1');
  assert.deepEqual(out.pending, {});
  // 行带厚度 1 → 每张量 4 片，共 8 片
  assert.equal(out.result.results.length, 8);
});
