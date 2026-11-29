import test from 'node:test';
import assert from 'node:assert/strict';
import { readInput } from './input.mjs';

test("两个动量片范围能拼满，但保存步数不同。", async () => {
  const { records } = await readInput();
  assert.equal(records.shards[2].rect[3],records.shards[3].rect[2]);
  assert.notEqual(records.shards[2].step,records.shards[3].step);
  assert.equal(records.late.step,records.shards[3].step);
});
