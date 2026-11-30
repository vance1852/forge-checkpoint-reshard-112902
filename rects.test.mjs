import test from 'node:test';
import assert from 'node:assert/strict';
import {
  fullRect, rectFromFlat, rectToFlat, rectArea, rectIntersect, rectContains,
  rectSubtract, rectMissing, rectCovered, orderAxes, linearIndex, coordsOf,
  viewRectToBase, baseRectToView,
} from './src/rects.mjs';

test('扁平 rect 与成对 rect 互转', () => {
  assert.deepEqual(rectFromFlat([0, 2, 0, 4]), [[0, 2], [0, 4]]);
  assert.deepEqual(rectToFlat([[0, 2], [0, 4]]), [0, 2, 0, 4]);
  assert.throws(() => rectFromFlat([1, 2, 3]), /偶数长度/);
});

test('矩形求交与包含', () => {
  const a = rectFromFlat([0, 4, 0, 4]);
  const b = rectFromFlat([0, 2, 0, 4]);
  assert.deepEqual(rectIntersect(a, b), [[0, 2], [0, 4]]);
  assert.equal(rectIntersect(b, rectFromFlat([2, 4, 0, 4])), null);
  assert.equal(rectContains(a, b), true);
  assert.equal(rectContains(b, a), false);
});

test('矩形相减与缺口', () => {
  const full = fullRect([4, 4]);
  const left = rectFromFlat([0, 4, 0, 2]);
  const right = rectFromFlat([0, 4, 2, 4]);
  assert.deepEqual(rectSubtract(full, left), [[[0, 4], [2, 4]]]);
  assert.equal(rectCovered(full, [left, right]), true);
  assert.deepEqual(rectMissing(full, [left]), [[[0, 4], [2, 4]]]);
  // 中心块相减产生四块
  const mid = rectSubtract(full, rectFromFlat([1, 3, 1, 3]));
  assert.equal(mid.length, 4);
  assert.equal(mid.reduce((s, r) => s + rectArea(r), 0), 12);
});

test('维度次序与线性化', () => {
  assert.deepEqual(orderAxes('row', 2), [0, 1]);
  assert.deepEqual(orderAxes('column', 2), [1, 0]);
  assert.deepEqual(orderAxes([2, 0, 1], 3), [2, 0, 1]);
  assert.throws(() => orderAxes([0, 0], 2), /置换/);
  // 行优先 (1,2) → 6；列优先 (1,2) → 9
  assert.equal(linearIndex([1, 2], [4, 4], [0, 1]), 6);
  assert.equal(linearIndex([1, 2], [4, 4], [1, 0]), 9);
});

test('按存储次序枚举坐标', () => {
  const rect = rectFromFlat([0, 2, 0, 2]);
  assert.deepEqual([...coordsOf(rect, [0, 1])], [[0, 0], [0, 1], [1, 0], [1, 1]]);
  assert.deepEqual([...coordsOf(rect, [1, 0])], [[0, 0], [1, 0], [0, 1], [1, 1]]);
});

test('视图坐标变换', () => {
  const perm = [1, 0];
  // 视图行带 [0,2)x[0,4) → 基础列带 [0,4)x[0,2)
  assert.deepEqual(viewRectToBase(rectFromFlat([0, 2, 0, 4]), perm), [[0, 4], [0, 2]]);
  assert.deepEqual(baseRectToView(rectFromFlat([0, 4, 0, 2]), perm), [[0, 2], [0, 4]]);
});
