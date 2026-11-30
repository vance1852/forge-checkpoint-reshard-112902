import test from 'node:test';
import assert from 'node:assert/strict';
import { readInput } from './input.mjs';
import { parseLayout, parseLoadLine } from './src/layout.mjs';
import { createLoader } from './src/loader.mjs';

async function fixture() {
  const { source, records } = await readInput();
  const program = parseLayout(source);
  const loader = createLoader(program, { target: records.target, mapping: records.mapping });
  return { program, records, loader };
}

test('分批交接：较迟动量分片到达后，分组才能从同一迭代继续训练', async () => {
  const { records, loader } = await fixture();
  loader.acknowledge(records.receipts);

  const before = loader.ingest(records.shards, '初始分片');
  // 仅推理：W 自身及其转置视图可用；动量不齐不影响
  assert.deepEqual(before.inferenceOnly, [
    { tensor: 'W', version: { epoch: 1, step: 7 } },
    { view: 'tied', of: 'W', version: { epoch: 1, step: 7 } },
  ]);
  // 没有分组能续训：M 被多版本拼满但无单一版本覆盖
  assert.deepEqual(before.resumable, []);
  assert.deepEqual(before.pending, {
    M: [{ rect: [0, 4, 0, 2], version: { epoch: 1, step: 7 } }],
  });
  // 回执：W 列带 [0,2) 可复用；M 列带 [2,4) 暂存待凑齐
  assert.deepEqual(before.receipts.reusable.map(r => [r.tensor, r.tile]), [['W', 0]]);
  assert.deepEqual(before.receipts.stagedWaiting.map(r => [r.tensor, r.tile]), [['M', 1]]);

  const after = loader.ingest([records.late], '较迟动量分片');
  assert.deepEqual(after.resumable, [
    { group: 'W', members: ['W', 'M'], version: { epoch: 1, step: 7 } },
  ]);
  assert.deepEqual(after.pending, {});
  assert.deepEqual(after.receipts.commits.map(r => [r.tensor, r.tile]), [['M', 1]]);
  assert.deepEqual(after.storages.M.stale, ['f2']); // step 6 的动量片滞留
});

test('装载结果：复用回执、提交暂存、按目标写序落值', async () => {
  const { records, loader } = await fixture();
  loader.acknowledge(records.receipts);
  loader.ingest(records.shards, '初始分片');
  loader.ingest([records.late], '较迟动量分片');

  const result = loader.execute();
  const byKey = Object.fromEntries(result.results.map(r => [`${r.tensor}#${r.tile}`, r]));

  // W 列带 [0,2)：回执已完成，直接复用（值仍按列优先给出）
  assert.equal(byKey['W#0'].origin, 'receipt');
  assert.deepEqual(byKey['W#0'].values, [1, 5, 9, 13, 2, 6, 10, 14]);
  assert.equal(byKey['W#0'].unit, 1); // permutation [1,0]

  // W 列带 [2,4)：本轮装载
  assert.equal(byKey['W#1'].origin, 'loaded');
  assert.deepEqual(byKey['W#1'].values, [3, 7, 11, 15, 4, 8, 12, 16]);

  // M 列带 [0,2)：来自较迟分片
  assert.equal(byKey['M#0'].origin, 'loaded');
  assert.deepEqual(byKey['M#0'].values, [3, 3, 3, 3, 3, 3, 3, 3]);

  // M 列带 [2,4)：暂存提交，不重传
  assert.equal(byKey['M#1'].origin, 'committed');
  assert.deepEqual(byKey['M#1'].values, [2, 2, 2, 2, 2, 2, 2, 2]);

  assert.deepEqual(result.pending, {});
  assert.deepEqual(result.stale, []);

  // 已完成的逻辑范围可复用：再次执行不重传
  const again = loader.execute();
  assert.ok(again.results.every(r => r.origin === 'reused'));
  assert.deepEqual(again.loadedNow, []);
});

test('视图回查实际存储：tied 的查询落到 W 的片段与偏移', async () => {
  const { records, loader } = await fixture();
  loader.ingest(records.shards, '初始分片');

  // tied 行带 [0,2)x[0,4) = W 列带 [0,4)x[0,2)
  const hit = loader.resolveView('tied', [0, 2, 0, 4]);
  assert.equal(hit.storage, 'W');
  assert.deepEqual(hit.rect, [0, 4, 0, 2]);
  assert.deepEqual(hit.version, { epoch: 1, step: 7 });
  assert.deepEqual(
    hit.fragments.map(f => ({ fragment: f.fragment, rect: f.rect, offsets: f.offsets })),
    [
      { fragment: 'f0', rect: [0, 2, 0, 2], offsets: [0, 1, 4, 5] },
      { fragment: 'f1', rect: [2, 4, 0, 2], offsets: [0, 1, 4, 5] },
    ],
  );

  // 缺省查询整个视图；张量名也可直接查
  const whole = loader.resolveView('tied');
  assert.equal(whole.fragments.length, 2);
  assert.equal(loader.resolveView('W', [0, 2, 0, 4]).fragments.length, 1);
  assert.throws(() => loader.resolveView('nope'), /未知视图或张量/);
});

test('视图名分片装载：两个名字引用同一组权重', async () => {
  const { program } = await fixture();
  const loader = createLoader(program, { target: { singleBufferValues: 8, writeOrder: 'column' } });
  // 以 tied 名义交接的 W 权重（tied 自然次序为列优先）
  loader.ingest([
    { tensor: 'tied', epoch: 1, step: 7, rect: [0, 2, 0, 4], values: [1, 2, 5, 6, 9, 10, 13, 14] },
    { tensor: 'tied', epoch: 1, step: 7, rect: [2, 4, 0, 4], values: [3, 4, 7, 8, 11, 12, 15, 16] },
  ], '视图分片');

  const status = loader.status();
  assert.deepEqual(status.storages.W.recoverable, { epoch: 1, step: 7 });
  assert.deepEqual(status.inferenceOnly.map(x => x.tensor ?? x.view), ['W', 'tied']);
  assert.deepEqual(status.resumable, []); // 动量未到，分组不能续训

  const result = loader.execute();
  const byKey = Object.fromEntries(result.results.map(r => [`${r.tensor}#${r.tile}`, r]));
  assert.deepEqual(byKey['W#0'].values, [1, 5, 9, 13, 2, 6, 10, 14]);
  assert.deepEqual(byKey['W#1'].values, [3, 7, 11, 15, 4, 8, 12, 16]);
});

test('过期回执不能复用，需重新交接', async () => {
  const { records, loader } = await fixture();
  loader.acknowledge([{ tensor: 'W', columns: [0, 2], step: 6, state: 'complete' }]);
  const status = loader.ingest(records.shards, '初始分片');
  assert.deepEqual(status.receipts.reusable, []);
  assert.equal(status.receipts.redeliver.length, 1);
  assert.equal(status.receipts.redeliver[0].tensor, 'W');
});

test('另一次保存记录使旧完成范围失效', async () => {
  const { records, loader } = await fixture();
  loader.acknowledge(records.receipts);
  loader.ingest(records.shards, '初始分片');
  loader.ingest([records.late], '较迟动量分片');
  loader.execute();

  // 另一台设备交来 W 的 step 8 全量
  const w8 = records.shards.filter(s => s.tensor === 'W')
    .map(s => ({ ...s, step: 8, values: s.values.map(v => v + 100) }));
  const status = loader.ingest(w8, '另一保存记录');
  assert.deepEqual(status.storages.W.recoverable, { epoch: 1, step: 8 });
  // step 7 的回执与暂存不再可复用
  assert.deepEqual(status.receipts.reusable, []);
  assert.ok(status.receipts.redeliver.some(r => r.tensor === 'W'));

  const result = loader.execute();
  const w0 = result.results.find(r => r.tensor === 'W' && r.tile === 0);
  assert.equal(w0.origin, 'loaded');
  assert.deepEqual(w0.values, [101, 105, 109, 113, 102, 106, 110, 114]);
  // 会话内已装载的 step 7 范围失效
  assert.ok(result.stale.some(s => s.key === 'W#0'));
  // 动量仍停在 step 7，分组只能在 step 7 续训
  const final = loader.status();
  assert.deepEqual(final.resumable, [
    { group: 'W', members: ['W', 'M'], version: { epoch: 1, step: 7 } },
  ]);
});

test('新设备布局：同一批片段按新切分给出待交接与装载结果', async () => {
  const { source, records } = await readInput();
  const program = parseLayout(source);
  program.load = parseLoadLine('load two by tile rows 2'); // 改为行带接收
  const loader = createLoader(program, { target: records.target, mapping: records.mapping });
  loader.ingest(records.shards, '初始分片');
  loader.ingest([records.late], '较迟动量分片');

  const result = loader.execute();
  const w0 = result.results.find(r => r.tensor === 'W' && r.tile === 0);
  assert.deepEqual(w0.rect, [0, 2, 0, 4]);
  // 行带内仍按目标写序（列优先）落值
  assert.deepEqual(w0.values, [1, 5, 2, 6, 3, 7, 4, 8]);
  assert.deepEqual(result.pending, {});
});

test('缓冲收紧时分段读写，落值不变', async () => {
  const { records, program } = await fixture();
  const loader = createLoader(program, {
    target: { ...records.target, singleBufferValues: 4 },
    mapping: records.mapping,
  });
  loader.ingest(records.shards, '初始分片');
  loader.ingest([records.late], '较迟动量分片');
  const result = loader.execute();
  const w0 = result.results.find(r => r.tensor === 'W' && r.tile === 0);
  assert.deepEqual(w0.values, [1, 5, 9, 13, 2, 6, 10, 14]);
  // W#0 被分成两段写，每段峰值 4
  const steps = result.loadedNow.find(l => l.tensor === 'W' && l.tile === 0).steps;
  assert.equal(steps.length, 2);
  assert.ok(steps.every(s => s.bufferPeak === 4));
});
