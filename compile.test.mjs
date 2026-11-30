import test from 'node:test';
import assert from 'node:assert/strict';
import { readInput } from './input.mjs';
import { parseLayout } from './src/layout.mjs';
import {
  compilePlan, compileFromFragments, normalizeShard, tileRects, coverPieces, chunkTile,
} from './src/compile.mjs';
import { rectFromFlat } from './src/rects.mjs';

async function fixture() {
  const { source, records } = await readInput();
  const program = parseLayout(source);
  const options = { target: records.target, mapping: records.mapping, tensors: records.tensors };
  return { program, records, options };
}

test('编译：参数可恢复，动量被多版本拼满但不可恢复', async () => {
  const { program, records, options } = await fixture();
  const plan = compilePlan(program, records.shards, options);

  const W = plan.storages.get('W');
  assert.deepEqual(W.recoverable, { epoch: 1, step: 7 });
  assert.deepEqual(W.completeVersions, [{ epoch: 1, step: 7 }]);

  const M = plan.storages.get('M');
  assert.equal(M.recoverable, null);
  assert.equal(M.unionCovers, true); // 并集确实填满
  assert.equal(M.mixedCoverage, true); // 但没有单一版本填满 → 不能认定可恢复
  assert.deepEqual(M.pending, [{ rect: [[0, 4], [0, 2]], version: { epoch: 1, step: 7 } }]);
  assert.deepEqual(M.pendingAlternatives, [{ version: { epoch: 1, step: 6 }, missing: [[[0, 4], [2, 4]]] }]);

  // 只有 W 的两个目标片可调度；M 的两片被阻塞并给出待交接区段
  assert.equal(plan.steps.length, 2);
  assert.equal(plan.blocked.length, 2);
  assert.ok(plan.warnings.some(w => w.includes('多个版本')));
});

test('编译：分片边界不一致时按目标片分段读，峰值不超过缓冲预算', async () => {
  const { program, records, options } = await fixture();
  const plan = compilePlan(program, records.shards, options);

  // W 按行带保存、按列带装载：每个目标片要拼两个源片段的各一半
  const s0 = plan.steps.find(s => s.tensor === 'W' && s.tile === 0);
  assert.deepEqual(s0.rect, [[0, 4], [0, 2]]);
  assert.deepEqual(s0.reads, [
    { fragment: 'f0', rect: [[0, 2], [0, 2]] },
    { fragment: 'f1', rect: [[2, 4], [0, 2]] },
  ]);
  assert.equal(s0.bufferPeak, 8);
  assert.ok(plan.steps.every(s => s.bufferPeak <= records.target.singleBufferValues));

  const perTile = plan.boundary.perTile.find(b => b.tensor === 'W' && b.tile === 0);
  assert.deepEqual(perTile.fragments, ['f0', 'f1']);
  assert.equal(perTile.assembled, true);
  const f0 = plan.boundary.perFragment.find(b => b.fragment === 'f0');
  assert.deepEqual(f0.tiles, [0, 1]); // 一个源片段只覆盖每个目标片的一部分
  assert.equal(f0.partial, true);

  // 单元指派按 mapping.permutation 置换
  assert.equal(plan.tiles.find(t => t.tensor === 'W' && t.index === 0).unit, 1);
  assert.equal(plan.tiles.find(t => t.tensor === 'W' && t.index === 1).unit, 0);

  // 实际分片与 save 声明对照：W 一致，M 不一致
  assert.equal(plan.saveCheck.find(s => s.tensor === 'W').matches, true);
  assert.equal(plan.saveCheck.find(s => s.tensor === 'M').matches, false);
});

test('编译：较迟动量分片使同一迭代可恢复，旧步数片段滞留', async () => {
  const { program, records, options } = await fixture();
  const plan = compilePlan(program, [...records.shards, records.late], options);

  const M = plan.storages.get('M');
  assert.deepEqual(M.recoverable, { epoch: 1, step: 7 });
  assert.equal(M.mixedCoverage, false);
  assert.deepEqual(M.stale, ['f2']); // step 6 的片段被 step 7 完全覆盖
  assert.deepEqual(M.versionOverlaps.length, 1); // 新旧版本重叠被记录而非混用

  assert.equal(plan.steps.length, 4);
  const mTile0 = plan.steps.find(s => s.tensor === 'M' && s.tile === 0);
  assert.deepEqual(mTile0.reads, [{ fragment: 'f4', rect: [[0, 4], [0, 2]] }]);
  assert.deepEqual(plan.blocked, []);
});

test('编译：同版本重叠——值一致为合法冗余，不一致为冲突', async () => {
  const { program, records, options } = await fixture();
  const wShards = records.shards.filter(s => s.tensor === 'W');

  const dup = compilePlan(program, [...wShards, { ...wShards[0] }], options);
  assert.equal(dup.storages.get('W').redundant.length, 1);
  assert.deepEqual(dup.storages.get('W').recoverable, { epoch: 1, step: 7 });
  // 冗余副本不改变调度：读取仍只取先到的片段
  assert.equal(dup.steps.length, 2);

  const corrupted = { ...wShards[0], values: wShards[0].values.map(v => v + 100) };
  const bad = compilePlan(program, [...wShards, corrupted], options);
  assert.equal(bad.storages.get('W').conflicts.length, 1);
  assert.equal(bad.storages.get('W').recoverable, null); // 冲突版本作废
});

test('编译：两个版本各自完整覆盖时取最新，不算混合陷阱', async () => {
  const { program, records, options } = await fixture();
  const w6 = records.shards.filter(s => s.tensor === 'W')
    .map(s => ({ ...s, step: 6, values: s.values.map(v => -v) }));
  const plan = compilePlan(program, [...records.shards, ...w6], options);
  const W = plan.storages.get('W');
  assert.deepEqual(W.completeVersions, [{ epoch: 1, step: 6 }, { epoch: 1, step: 7 }]);
  assert.deepEqual(W.recoverable, { epoch: 1, step: 7 });
  assert.equal(W.mixedCoverage, false);
  assert.ok(plan.steps.every(s => s.version.step === 7));
});

test('调度：缓冲不足整片时沿最长轴分段，预算过小则报错', async () => {
  const { program, records, options } = await fixture();
  const wShards = records.shards.filter(s => s.tensor === 'W');

  const tight = compilePlan(program, wShards, { ...options, target: { ...options.target, singleBufferValues: 4 } });
  const chunks = tight.steps.filter(s => s.tensor === 'W' && s.tile === 0);
  assert.equal(chunks.length, 2);
  assert.deepEqual(chunks[0].rect, [[0, 2], [0, 2]]);
  assert.deepEqual(chunks[1].rect, [[2, 4], [0, 2]]);
  assert.ok(chunks.every(s => s.bufferPeak === 4 && s.reads.length === 1));

  assert.throws(
    () => compilePlan(program, wShards, { ...options, target: { ...options.target, singleBufferValues: 1 } }),
    /缓冲预算 1 装不下最小分段/,
  );
});

test('视图名分片归入基础存储，坐标与值序随之变换', async () => {
  const { program } = await fixture();
  // tied(i,j) = W(j,i)；tied 行带 [0,2)x[0,4) 即 W 的列带 [0,4)x[0,2)
  const frag = normalizeShard(program, {
    tensor: 'tied', epoch: 1, step: 7,
    rect: [0, 2, 0, 4],
    values: [1, 2, 5, 6, 9, 10, 13, 14], // 与基础存储同序展开
  }, 'f0');
  assert.equal(frag.storage, 'W');
  assert.equal(frag.via, 'tied');
  assert.deepEqual(frag.rect, [[0, 4], [0, 2]]);
  assert.deepEqual(frag.axes, [0, 1]); // 归入基础存储后按 W 自身次序线性化
});

test('记录与布局交叉校验', async () => {
  const { program, records, options } = await fixture();
  assert.throws(
    () => compilePlan(program, records.shards, { ...options, tensors: { W: [8, 8] } }),
    /形状 \[8,8\] 与布局声明 \[4,4\] 不符/,
  );
  assert.throws(
    () => compilePlan(program, [{ tensor: 'Q', epoch: 1, step: 1, rect: [0, 1, 0, 1], values: [0] }], options),
    /未知的张量或视图 "Q"/,
  );
  assert.throws(
    () => compilePlan(program, [{ tensor: 'W', epoch: 1, step: 1, rect: [0, 2, 0, 4], values: [1, 2] }], options),
    /values 长度 2 与区域元素数 8 不符/,
  );
});

test('tileRects / coverPieces / chunkTile 单元行为', async () => {
  assert.deepEqual(tileRects([4, 4], 0, 2), [[[0, 2], [0, 4]], [[2, 4], [0, 4]]]);
  assert.deepEqual(tileRects([4, 4], 1, 3), [[[0, 4], [0, 3]], [[0, 4], [3, 4]]]);

  const { program } = await fixture();
  const frags = [
    normalizeShard(program, { tensor: 'W', epoch: 1, step: 7, rect: [0, 2, 0, 4], values: [1, 2, 3, 4, 5, 6, 7, 8] }, 'a'),
    normalizeShard(program, { tensor: 'W', epoch: 1, step: 7, rect: [2, 4, 0, 4], values: [9, 10, 11, 12, 13, 14, 15, 16] }, 'b'),
  ];
  const { pieces, uncovered } = coverPieces(rectFromFlat([0, 4, 0, 2]), frags);
  assert.equal(uncovered.length, 0);
  assert.deepEqual(pieces.map(p => [p.fragment.id, p.rect]), [['a', [[0, 2], [0, 2]]], ['b', [[2, 4], [0, 2]]]]);

  assert.deepEqual(chunkTile(rectFromFlat([0, 4, 0, 2]), 8).length, 1);
  assert.equal(chunkTile(rectFromFlat([0, 4, 0, 2]), 4).length, 2);
});
