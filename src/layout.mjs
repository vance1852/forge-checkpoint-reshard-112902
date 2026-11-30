// 检查点布局语言：声明维度次序、分片、复制与共享视图。
//
//   tensor W shape [4,4] layout row        参数张量，行优先存储
//   tensor M optimizer_of W layout column  W 的动量，列优先，形状随基准
//   view tied = transpose(W)               共享视图：alias / transpose / permute
//   replica W 2                            声明复制因子（默认 1）
//   save step at four by tile rows 2       源端：4 个计算单元，按行带每片 2 行
//   load two by tile cols 2                目标端：2 个计算单元，按列带每片 2 列
//
// tile rows|cols 指逻辑轴（rows=轴 0，cols=轴 1）上的等厚分带；
// 实际到达的片段可能与声明不一致，编译时以片段为准并对照声明告警。

import { orderAxes } from './rects.mjs';

const UNIT_WORDS = new Map(Object.entries({
  one: 1, two: 2, three: 3, four: 4, five: 5,
  six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
}));

function parseUnits(token) {
  if (UNIT_WORDS.has(token)) return UNIT_WORDS.get(token);
  const n = Number(token);
  if (Number.isInteger(n) && n > 0) return n;
  throw new SyntaxError(`无法识别的单元数 "${token}"`);
}

function parseShape(token) {
  const m = /^\[(\d+(?:,\d+)*)\]$/.exec(token ?? '');
  if (!m) throw new SyntaxError(`形状应写作 [d0,d1,...]，得到 "${token}"`);
  return m[1].split(',').map(Number);
}

function parseOrder(token) {
  if (token === 'row' || token === 'column') return token;
  const m = /^\[(\d+(?:,\d+)*)\]$/.exec(token ?? '');
  if (m) return m[1].split(',').map(Number);
  throw new SyntaxError(`layout 应为 row、column 或 [轴置换]，得到 "${token}"`);
}

function parseTensor(program, tokens) {
  const name = tokens[1];
  if (!name || !/^[A-Za-z_]\w*$/.test(name)) throw new SyntaxError('tensor 缺少合法名称');
  const t = { name, shape: null, order: 'row', kind: 'param', optimizerOf: null };
  for (let i = 2; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === 'shape') t.shape = parseShape(tokens[++i]);
    else if (tok === 'layout') t.order = parseOrder(tokens[++i]);
    else if (tok === 'optimizer_of') {
      t.kind = 'optimizer';
      t.optimizerOf = tokens[++i];
      if (!t.optimizerOf) throw new SyntaxError('optimizer_of 缺少基准张量名');
    } else throw new SyntaxError(`tensor 声明中的未知片段 "${tok}"`);
  }
  program.tensors.push(t);
}

function parseView(program, text) {
  const m = /^view\s+([A-Za-z_]\w*)\s*=\s*(alias|transpose|permute)\s*\(\s*([A-Za-z_]\w*)\s*(?:,\s*(\[[\d,\s]+\]))?\s*\)$/.exec(text);
  if (!m) throw new SyntaxError(`view 声明格式不正确: ${text}`);
  const [, name, op, base, permText] = m;
  let perm;
  if (op === 'alias') perm = 'alias';
  else if (op === 'transpose') perm = 'transpose';
  else {
    if (!permText) throw new SyntaxError('permute 视图需要显式置换，如 permute(W, [1,0])');
    perm = JSON.parse(permText.replace(/\s+/g, ''));
  }
  program.views.push({ name, base, perm });
}

function parseSaveLoad(tokens, kind) {
  let i = 1;
  if (kind === 'save') {
    if (tokens[1] !== 'step' || tokens[2] !== 'at') {
      throw new SyntaxError('save 声明应写作 "save step at <单元数> by tile <rows|cols> <厚度>"');
    }
    i = 3;
  }
  const units = parseUnits(tokens[i++]);
  if (tokens[i++] !== 'by' || tokens[i++] !== 'tile') throw new SyntaxError(`${kind} 声明缺少 "by tile"`);
  const axisWord = tokens[i++];
  if (axisWord !== 'rows' && axisWord !== 'cols') throw new SyntaxError(`tile 轴应为 rows 或 cols，得到 "${axisWord}"`);
  const tile = Number(tokens[i++]);
  if (!Number.isInteger(tile) || tile <= 0) throw new SyntaxError('tile 厚度应为正整数');
  if (i !== tokens.length) throw new SyntaxError(`${kind} 声明末尾有多余内容`);
  return { units, axisWord, tile };
}

// 单独解析一行 load 声明（用于"新设备布局"覆盖），load 关键字可省略。
export function parseLoadLine(text) {
  const line = String(text).replace(/#.*$/, '').trim();
  const tokens = line.split(/\s+/);
  return parseSaveLoad(tokens[0] === 'load' ? tokens : ['load', ...tokens], 'load');
}

export function parseLayout(source) {
  const program = { tensors: [], views: [], replicas: [], save: null, load: null };
  String(source).split(/\r?\n/).forEach((raw, idx) => {
    const text = raw.replace(/#.*$/, '').trim();
    if (!text) return;
    const tokens = text.split(/\s+/);
    try {
      if (tokens[0] === 'tensor') parseTensor(program, tokens);
      else if (tokens[0] === 'view') parseView(program, text);
      else if (tokens[0] === 'save') program.save = parseSaveLoad(tokens, 'save');
      else if (tokens[0] === 'load') program.load = parseSaveLoad(tokens, 'load');
      else if (tokens[0] === 'replica') {
        const factor = Number(tokens[2]);
        if (!tokens[1] || !Number.isInteger(factor) || factor < 1) {
          throw new SyntaxError('replica 应写作 "replica <张量> <因子≥1>"');
        }
        program.replicas.push({ name: tokens[1], factor });
      } else throw new SyntaxError(`无法识别的声明 "${tokens[0]}"`);
    } catch (err) {
      if (err instanceof SyntaxError) throw new SyntaxError(`第 ${idx + 1} 行: ${err.message}`);
      throw err;
    }
  });
  return linkProgram(program);
}

function linkProgram(p) {
  const tensorMap = new Map();
  for (const t of p.tensors) {
    if (tensorMap.has(t.name)) throw new SyntaxError(`张量重复声明: ${t.name}`);
    tensorMap.set(t.name, t);
  }
  for (const t of p.tensors) {
    if (t.optimizerOf) {
      const base = tensorMap.get(t.optimizerOf);
      if (!base) throw new SyntaxError(`optimizer_of 引用了未声明的张量: ${t.optimizerOf}`);
      if (base.kind !== 'param') throw new SyntaxError(`optimizer_of 的基准应为参数张量: ${t.optimizerOf}`);
      if (!t.shape) t.shape = [...base.shape];
      else if (JSON.stringify(t.shape) !== JSON.stringify(base.shape)) {
        throw new SyntaxError(`${t.name} 的形状与基准 ${t.optimizerOf} 不一致`);
      }
    }
    if (!t.shape) throw new SyntaxError(`张量 ${t.name} 缺少 shape，且未用 optimizer_of 继承`);
    t.axes = orderAxes(t.order, t.shape.length);
  }
  const viewMap = new Map();
  for (const v of p.views) {
    if (tensorMap.has(v.name) || viewMap.has(v.name)) throw new SyntaxError(`视图名称冲突: ${v.name}`);
    const base = tensorMap.get(v.base);
    if (!base) throw new SyntaxError(`视图 ${v.name} 引用了未声明的张量: ${v.base}`);
    const ndim = base.shape.length;
    if (v.perm === 'alias') v.perm = Array.from({ length: ndim }, (_, i) => i);
    else if (v.perm === 'transpose') v.perm = Array.from({ length: ndim }, (_, i) => ndim - 1 - i);
    const sorted = [...v.perm].sort((a, b) => a - b);
    if (sorted.length !== ndim || sorted.some((x, i) => x !== i)) {
      throw new SyntaxError(`视图 ${v.name} 的维度置换非法`);
    }
    v.shape = v.perm.map(pAxis => base.shape[pAxis]);
    viewMap.set(v.name, v);
  }
  const replicaMap = new Map();
  for (const r of p.replicas) {
    if (!tensorMap.has(r.name)) throw new SyntaxError(`replica 引用了未声明的张量: ${r.name}`);
    replicaMap.set(r.name, r.factor);
  }
  if (!p.save) throw new SyntaxError('缺少 save 声明');
  if (!p.load) throw new SyntaxError('缺少 load 声明');
  const groups = p.tensors.filter(t => t.kind === 'param').map(t => ({
    name: t.name,
    members: [t.name, ...p.tensors.filter(o => o.optimizerOf === t.name).map(o => o.name)],
  }));
  return {
    tensors: p.tensors, tensorMap,
    views: p.views, viewMap,
    replicas: replicaMap,
    save: p.save, load: p.load, groups,
  };
}
