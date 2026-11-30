import test from 'node:test';
import assert from 'node:assert/strict';
import { readInput } from './input.mjs';
import { parseLayout, parseLoadLine } from './src/layout.mjs';

test('解析 fixture 源声明：张量、动量、视图、保存与装载', async () => {
  const { source } = await readInput();
  const program = parseLayout(source);

  const W = program.tensorMap.get('W');
  assert.deepEqual(W.shape, [4, 4]);
  assert.deepEqual(W.axes, [0, 1]);
  assert.equal(W.kind, 'param');

  const M = program.tensorMap.get('M');
  assert.equal(M.kind, 'optimizer');
  assert.equal(M.optimizerOf, 'W');
  assert.deepEqual(M.shape, [4, 4]); // 形状随基准继承
  assert.deepEqual(M.axes, [1, 0]); // column → 列优先

  const tied = program.viewMap.get('tied');
  assert.equal(tied.base, 'W');
  assert.deepEqual(tied.perm, [1, 0]);
  assert.deepEqual(tied.shape, [4, 4]);

  assert.deepEqual(program.save, { units: 4, axisWord: 'rows', tile: 2 });
  assert.deepEqual(program.load, { units: 2, axisWord: 'cols', tile: 2 });
  assert.deepEqual(program.groups, [{ name: 'W', members: ['W', 'M'] }]);
});

test('语言扩展：显式轴置换、alias/permute 视图、复制因子、数字单元、注释', () => {
  const program = parseLayout(`
# 合成布局
tensor A shape [2,3,4] layout [2,1,0]
tensor B shape [4,4]
tensor Bm optimizer_of B layout column
view Av = permute(A, [2,1,0])
view Bcopy = alias(B)
replica B 2
save step at 8 by tile rows 2
load 4 by tile cols 1
`);
  assert.deepEqual(program.tensorMap.get('A').axes, [2, 1, 0]);
  assert.deepEqual(program.viewMap.get('Av').perm, [2, 1, 0]);
  assert.deepEqual(program.viewMap.get('Av').shape, [4, 3, 2]);
  assert.deepEqual(program.viewMap.get('Bcopy').perm, [0, 1]);
  assert.equal(program.replicas.get('B'), 2);
  assert.equal(program.save.units, 8);
  assert.equal(program.load.units, 4);
  assert.deepEqual(program.groups.map(g => g.members), [['A'], ['B', 'Bm']]);
});

test('解析错误：重复声明、未知引用、非法置换、缺少声明', () => {
  assert.throws(() => parseLayout('tensor W shape [4,4]'), /缺少 save 声明/);
  assert.throws(
    () => parseLayout('tensor W shape [4,4]\ntensor W shape [4,4]\nsave step at two by tile rows 2\nload two by tile cols 2'),
    /重复声明/,
  );
  assert.throws(
    () => parseLayout('tensor W shape [4,4]\ntensor M optimizer_of Q\nsave step at two by tile rows 2\nload two by tile cols 2'),
    /未声明的张量: Q/,
  );
  assert.throws(
    () => parseLayout('tensor W shape [4,4]\nview v = transpose(Q)\nsave step at two by tile rows 2\nload two by tile cols 2'),
    /未声明的张量: Q/,
  );
  assert.throws(
    () => parseLayout('tensor W shape [4,4]\nview v = permute(W, [0,0])\nsave step at two by tile rows 2\nload two by tile cols 2'),
    /置换非法/,
  );
  assert.throws(
    () => parseLayout('tensor W shape [4,4]\nsave step at two by tile rows 2\nload two by tile cols 2\nfrobnicate x'),
    /无法识别的声明/,
  );
  assert.throws(
    () => parseLayout('tensor W shape [4,4]\nsave step at two by tile rows 2\nload two by tile diag 2'),
    /rows 或 cols/,
  );
});

test('单独解析新设备布局行', () => {
  assert.deepEqual(parseLoadLine('load three by tile rows 1'), { units: 3, axisWord: 'rows', tile: 1 });
  assert.throws(() => parseLoadLine('load two by tile cols'), /正整数|多余内容|单元数/);
});
