#!/usr/bin/env node
// 离线装载工具入口：
//   plan   为下一份合成快照编译迁移计划
//   load   模拟分批交接（初始分片 → 较迟分片）并给出可装载结果
//   assess 读取另一次保存记录和新设备布局，给出仍待交接的区段和可装载结果
import { readFile, writeFile } from 'node:fs/promises';
import { readInput } from './input.mjs';
import { parseLayout, parseLoadLine } from './src/layout.mjs';
import { compilePlan, serializePlan } from './src/compile.mjs';
import { createLoader } from './src/loader.mjs';

const USAGE = `用法:
  node cli.mjs plan [资料目录] [--out 计划.json]
  node cli.mjs load [资料目录]
  node cli.mjs assess [资料目录] [--with 另一保存记录.json] [--load "two by tile cols 2"]`;

const [cmd, folder = 'fixtures', ...rest] = process.argv.slice(2);

function flagsOf(args) {
  const flags = {};
  for (let i = 0; i < args.length; i += 2) flags[args[i]] = args[i + 1];
  return flags;
}

function print(obj) {
  process.stdout.write(`${JSON.stringify(obj, null, 2)}\n`);
}

async function main() {
  if (cmd === 'plan') {
    const flags = flagsOf(rest);
    const { source, records } = await readInput(folder);
    const program = parseLayout(source);
    const plan = compilePlan(program, records.shards ?? [], {
      target: records.target, mapping: records.mapping, tensors: records.tensors,
    });
    const out = serializePlan(plan);
    if (flags['--out']) await writeFile(flags['--out'], `${JSON.stringify(out, null, 2)}\n`);
    print(out);
    return;
  }
  if (cmd === 'load') {
    const { source, records } = await readInput(folder);
    const program = parseLayout(source);
    const loader = createLoader(program, { target: records.target, mapping: records.mapping });
    if (records.receipts) loader.acknowledge(records.receipts);
    const batches = [];
    batches.push(loader.ingest(records.shards ?? [], '初始分片'));
    if (records.late) batches.push(loader.ingest([records.late], '较迟分片'));
    print({ batches, result: loader.execute() });
    return;
  }
  if (cmd === 'assess') {
    const flags = flagsOf(rest);
    const { source, records } = await readInput(folder);
    const program = parseLayout(source);
    if (flags['--load']) program.load = parseLoadLine(flags['--load']);
    const loader = createLoader(program, { target: records.target, mapping: records.mapping });
    if (records.receipts) loader.acknowledge(records.receipts);
    loader.ingest(records.shards ?? [], '主记录');
    if (records.late) loader.ingest([records.late], '较迟分片');
    if (flags['--with']) {
      const other = JSON.parse(await readFile(flags['--with'], 'utf8'));
      loader.ingest(other.shards ?? [], `另一保存记录 ${flags['--with']}`);
    }
    const status = loader.status();
    print({ pending: status.pending, redeliver: status.receipts.redeliver, result: loader.execute() });
    return;
  }
  process.stderr.write(`${USAGE}\n`);
  process.exitCode = cmd ? 1 : 0;
}

main().catch(err => {
  process.stderr.write(`错误: ${err.message}\n`);
  process.exitCode = 1;
});
