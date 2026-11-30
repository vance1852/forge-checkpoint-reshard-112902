// 编译迁移计划：把到达的片段归并到实际存储，做版本一致性分析，
// 并在目标缓冲与写序约束下生成分段读写步骤。
//
// 关键规则：
// - 只有单一 (epoch, step) 完整覆盖的张量才可恢复；多个版本拼满不算可恢复。
// - 同版本重叠：值一致为合法冗余，值不一致为冲突（该版本作废）。
// - 视图名分片按坐标变换归入基础存储；optimizer_of 只是同形不同值，进训练分组。
// - 目标片按 load 声明切分；同时保留的值不超过缓冲预算，超出则沿最长轴分段。

import {
  fullRect, rectFromFlat, rectToFlat, rectDims, rectArea, rectIntersect,
  rectSubtract, rectMissing, rectCovered, rectEqual, rectContains,
  linearIndex, coordsOf, viewRectToBase,
} from './rects.mjs';

export function versionKey(v) {
  return `${v.epoch ?? 0}:${v.step ?? 0}`;
}

export function compareVersions(a, b) {
  return (a.epoch ?? 0) - (b.epoch ?? 0) || (a.step ?? 0) - (b.step ?? 0);
}

function checkRect(rect, shape, name, id) {
  if (rect.length !== shape.length) {
    throw new Error(`片段 ${id}(${name}): 维度数 ${rect.length} 与张量维度 ${shape.length} 不符`);
  }
  rect.forEach(([lo, hi], ax) => {
    if (!(Number.isInteger(lo) && Number.isInteger(hi) && lo >= 0 && lo < hi && hi <= shape[ax])) {
      throw new Error(`片段 ${id}(${name}): 区域越界 [${lo},${hi})，轴 ${ax} 上限 ${shape[ax]}`);
    }
  });
}

// 把一条到达的分片记录归一化为片段：视图名归入基础存储，坐标随之变换。
export function normalizeShard(program, shard, id) {
  const name = shard.tensor;
  const version = { epoch: shard.epoch ?? 0, step: shard.step ?? 0 };
  let storage; let rect; let axes; let via = null;
  const tensor = program.tensorMap.get(name);
  if (tensor) {
    storage = name;
    rect = rectFromFlat(shard.rect);
    checkRect(rect, tensor.shape, name, id);
    axes = tensor.axes;
  } else {
    const view = program.viewMap.get(name);
    if (!view) throw new Error(`片段 ${id}: 未知的张量或视图 "${name}"`);
    const base = program.tensorMap.get(view.base);
    const viewRect = rectFromFlat(shard.rect);
    checkRect(viewRect, view.shape, name, id);
    storage = view.base;
    via = name;
    rect = viewRectToBase(viewRect, view.perm);
    // 坐标变换到基础存储后，值序即基础张量自身的存储次序（π∘π⁻¹∘o = o）
    axes = base.axes;
  }
  if (!Array.isArray(shard.values) || shard.values.length !== rectArea(rect)) {
    throw new Error(`片段 ${id}(${name}): values 长度 ${shard.values?.length} 与区域元素数 ${rectArea(rect)} 不符`);
  }
  return { id, name, storage, via, rect, version, values: shard.values, axes };
}

function compareFragmentValues(a, b, inter) {
  const dimsA = rectDims(a.rect);
  const dimsB = rectDims(b.rect);
  const mismatches = [];
  for (const coord of coordsOf(inter, a.axes)) {
    const va = a.values[linearIndex(coord.map((c, i) => c - a.rect[i][0]), dimsA, a.axes)];
    const vb = b.values[linearIndex(coord.map((c, i) => c - b.rect[i][0]), dimsB, b.axes)];
    if (va !== vb) mismatches.push({ coord, a: va, b: vb });
  }
  return mismatches;
}

// 单个实际存储的版本一致性分析。
export function analyzeStorage(storage, shape, frags) {
  const full = fullRect(shape);
  const byKey = new Map();
  for (const f of frags) {
    const key = versionKey(f.version);
    if (!byKey.has(key)) byKey.set(key, { version: f.version, frags: [] });
    byKey.get(key).frags.push(f);
  }
  const groups = [...byKey.values()].sort((a, b) => compareVersions(a.version, b.version));

  const conflicts = [];
  const redundant = [];
  const versionOverlaps = [];
  for (let i = 0; i < frags.length; i++) {
    for (let j = i + 1; j < frags.length; j++) {
      const a = frags[i]; const b = frags[j];
      const inter = rectIntersect(a.rect, b.rect);
      if (!inter) continue;
      if (versionKey(a.version) === versionKey(b.version)) {
        const mismatches = compareFragmentValues(a, b, inter);
        const entry = { rect: inter, fragments: [a.id, b.id], version: a.version };
        if (mismatches.length) conflicts.push({ ...entry, mismatches: mismatches.slice(0, 8) });
        else redundant.push(entry);
      } else {
        versionOverlaps.push({ rect: inter, fragments: [a.id, b.id], versions: [a.version, b.version] });
      }
    }
  }

  const conflictedKeys = new Set(conflicts.map(c => versionKey(c.version)));
  const versions = groups.map(g => {
    const missing = rectMissing(full, g.frags.map(f => f.rect));
    const complete = missing.length === 0 && !conflictedKeys.has(versionKey(g.version));
    return { version: g.version, fragments: g.frags.map(f => f.id), complete, missing };
  });
  const completeVersions = versions.filter(v => v.complete).map(v => v.version);
  const recoverable = completeVersions.length ? completeVersions[completeVersions.length - 1] : null;

  const unionCovers = frags.length > 0 && rectCovered(full, frags.map(f => f.rect));
  // 完整覆盖陷阱：并集填满，但没有任何单一版本填满。
  const mixedCoverage = !recoverable && groups.length > 1 && unionCovers;

  // 滞留片段：被更新版本完全覆盖的旧片段。
  const stale = [];
  for (const f of frags) {
    const newer = frags.filter(g => compareVersions(g.version, f.version) > 0);
    if (newer.length && rectCovered(f.rect, newer.map(g => g.rect))) stale.push(f.id);
  }

  // 仍待交接的区段：按"补齐最新已有版本"给出，并列出补齐旧版本的替代方案。
  let pending = [];
  let pendingAlternatives = [];
  if (!recoverable) {
    if (groups.length === 0) {
      pending = [{ rect: full, version: null, note: '尚未交接任何片段' }];
    } else {
      const newest = groups[groups.length - 1];
      pending = rectMissing(full, newest.frags.map(f => f.rect))
        .map(rect => ({ rect, version: newest.version }));
      pendingAlternatives = groups.slice(0, -1).map(g => ({
        version: g.version,
        missing: rectMissing(full, g.frags.map(f => f.rect)),
      })).filter(a => a.missing.length > 0);
    }
  }

  return {
    storage, shape, full, versions, completeVersions, recoverable,
    conflicts, redundant, versionOverlaps,
    unionCovers, mixedCoverage, stale, pending, pendingAlternatives,
  };
}

// 沿逻辑轴把张量切成等厚分带（末带可不足厚度）。
export function tileRects(shape, axis, thickness) {
  const out = [];
  for (let lo = 0; lo < shape[axis]; lo += thickness) {
    const rect = fullRect(shape);
    rect[axis] = [lo, Math.min(lo + thickness, shape[axis])];
    out.push(rect);
  }
  return out;
}

// 用同一版本的片段无重叠地覆盖 target；先到的片段优先，冗余重叠被扣除。
export function coverPieces(target, frags) {
  let remaining = [target.map(ax => [...ax])];
  const pieces = [];
  for (const fragment of frags) {
    const next = [];
    for (const r of remaining) {
      const inter = rectIntersect(r, fragment.rect);
      if (!inter) { next.push(r); continue; }
      pieces.push({ fragment, rect: inter });
      next.push(...rectSubtract(r, inter));
    }
    remaining = next;
  }
  return { pieces, uncovered: remaining };
}

// 预算装不下整片时沿最长轴分段；每段同时保留的值不超过 budget。
export function chunkTile(rect, budget) {
  const area = rectArea(rect);
  if (area <= budget) return [rect];
  const dims = rectDims(rect);
  let axis = 0;
  for (let i = 1; i < dims.length; i++) if (dims[i] > dims[axis]) axis = i;
  const other = area / dims[axis];
  const t = Math.floor(budget / other);
  if (t < 1) {
    throw new Error(`缓冲预算 ${budget} 装不下最小分段（沿轴 ${axis} 切一条也需 ${other} 个值）`);
  }
  const out = [];
  for (let lo = rect[axis][0]; lo < rect[axis][1]; lo += t) {
    const chunk = rect.map(ax => [...ax]);
    chunk[axis] = [lo, Math.min(lo + t, rect[axis][1])];
    out.push(chunk);
  }
  return out;
}

// 由已归一化片段编译迁移计划（内部结构，rect 用成对形式）。
export function compileFromFragments(program, fragments, constraints = {}) {
  const buffer = constraints.buffer ?? Infinity;
  const units = program.load.units;
  const permutation = constraints.permutation ?? null;
  const loadAxis = program.load.axisWord === 'rows' ? 0 : 1;
  const saveAxis = program.save.axisWord === 'rows' ? 0 : 1;

  const storages = new Map();
  for (const t of program.tensors) {
    storages.set(t.name, analyzeStorage(t.name, t.shape, fragments.filter(f => f.storage === t.name)));
  }

  // 实际分片与 save 声明对照：边界不一致是告警而非错误，调度以实际片段为准。
  const warnings = [];
  const saveCheck = [];
  for (const t of program.tensors) {
    const nominal = tileRects(t.shape, saveAxis, program.save.tile);
    const actual = fragments.filter(f => f.storage === t.name).map(f => f.rect);
    const unmatched = nominal.filter(n => !actual.some(a => rectEqual(a, n)));
    const matches = actual.length > 0 && unmatched.length === 0;
    saveCheck.push({ tensor: t.name, matches, nominal, unmatched });
    if (!matches && actual.length > 0) {
      warnings.push(`张量 ${t.name} 的实际分片边界与 save 声明不一致，按实际片段调度`);
    }
  }
  for (const [name, a] of storages) {
    if (a.mixedCoverage) {
      warnings.push(`张量 ${name} 被多个版本碰巧填满，但没有任何单一版本完整覆盖，不能认定为可恢复`);
    }
  }

  const tiles = [];
  for (const t of program.tensors) {
    if (t.shape.length <= loadAxis) {
      throw new Error(`张量 ${t.name} 维度不足，无法按 ${program.load.axisWord} 切分`);
    }
    tileRects(t.shape, loadAxis, program.load.tile).forEach((rect, index) => {
      const unit = permutation ? permutation[index % units] : index % units;
      tiles.push({ tensor: t.name, index, rect, unit });
    });
  }

  const steps = [];
  const blocked = [];
  for (const tile of tiles) {
    const analysis = storages.get(tile.tensor);
    const version = analysis.recoverable;
    if (!version) {
      blocked.push({ ...tile, reason: '没有单一版本完整覆盖该张量', pending: analysis.pending });
      continue;
    }
    const frags = fragments.filter(f => f.storage === tile.tensor && versionKey(f.version) === versionKey(version));
    const { pieces, uncovered } = coverPieces(tile.rect, frags);
    if (uncovered.length > 0) {
      blocked.push({ ...tile, reason: '可恢复版本内覆盖不足', uncovered });
      continue;
    }
    chunkTile(tile.rect, buffer).forEach((chunk, ci) => {
      const reads = [];
      for (const p of pieces) {
        const inter = rectIntersect(p.rect, chunk);
        if (inter) reads.push({ fragment: p.fragment.id, rect: inter });
      }
      steps.push({
        id: `s${steps.length}`, tensor: tile.tensor, tile: tile.index, chunk: ci,
        unit: tile.unit, rect: chunk, reads, version, bufferPeak: rectArea(chunk),
      });
    });
  }

  // 分片边界对照：每个目标片要拼哪些源片段、每个源片段只覆盖目标片的哪部分。
  const boundary = {
    perTile: tiles.map(tile => {
      const hits = fragments.filter(f => f.storage === tile.tensor && rectIntersect(f.rect, tile.rect));
      return { tensor: tile.tensor, tile: tile.index, fragments: hits.map(f => f.id), assembled: hits.length > 1 };
    }),
    perFragment: fragments.map(f => {
      const feeds = tiles.filter(t => t.tensor === f.storage && rectIntersect(t.rect, f.rect));
      return {
        fragment: f.id, storage: f.storage,
        tiles: feeds.map(t => t.index),
        partial: feeds.length > 0 && feeds.every(t => !rectContains(f.rect, t.rect)),
      };
    }),
  };

  return { constraints: { buffer, units, permutation }, storages, tiles, steps, blocked, boundary, saveCheck, warnings };
}

// 从原始记录编译迁移计划。
export function compilePlan(program, shards, options = {}) {
  if (options.tensors) {
    for (const [name, shape] of Object.entries(options.tensors)) {
      const t = program.tensorMap.get(name);
      if (!t) throw new Error(`记录中的张量 "${name}" 未在布局中声明`);
      if (JSON.stringify(t.shape) !== JSON.stringify(shape)) {
        throw new Error(`记录中的张量 "${name}" 形状 [${shape}] 与布局声明 [${t.shape}] 不符`);
      }
    }
  }
  const fragments = (shards ?? []).map((s, i) => normalizeShard(program, s, `f${i}`));
  return compileFromFragments(program, fragments, {
    buffer: options.target?.singleBufferValues ?? Infinity,
    permutation: options.mapping?.permutation ?? null,
  });
}

// 内部计划 → 可 JSON 序列化的报告（rect 扁平化，与记录格式一致）。
export function serializePlan(plan) {
  const fr = rectToFlat;
  const storages = {};
  for (const [name, a] of plan.storages) {
    storages[name] = {
      completeVersions: a.completeVersions,
      recoverable: a.recoverable,
      unionCovers: a.unionCovers,
      mixedCoverage: a.mixedCoverage,
      stale: a.stale,
      conflicts: a.conflicts.map(c => ({ ...c, rect: fr(c.rect) })),
      redundant: a.redundant.map(c => ({ ...c, rect: fr(c.rect) })),
      versionOverlaps: a.versionOverlaps.map(c => ({ ...c, rect: fr(c.rect) })),
      versions: a.versions.map(v => ({ ...v, missing: v.missing.map(fr) })),
      pending: a.pending.map(p => ({ ...p, rect: fr(p.rect) })),
      pendingAlternatives: a.pendingAlternatives.map(p => ({ ...p, missing: p.missing.map(fr) })),
    };
  }
  return {
    storages,
    tiles: plan.tiles.map(t => ({ ...t, rect: fr(t.rect) })),
    steps: plan.steps.map(s => ({ ...s, rect: fr(s.rect), reads: s.reads.map(r => ({ ...r, rect: fr(r.rect) })) })),
    blocked: plan.blocked.map(b => ({
      ...b,
      rect: fr(b.rect),
      pending: (b.pending ?? []).map(p => ({ ...p, rect: fr(p.rect) })),
      uncovered: (b.uncovered ?? []).map(fr),
    })),
    pending: Object.fromEntries(
      [...plan.storages].filter(([, a]) => a.pending.length > 0)
        .map(([n, a]) => [n, a.pending.map(p => ({ ...p, rect: fr(p.rect) }))]),
    ),
    boundary: plan.boundary,
    saveCheck: plan.saveCheck.map(s => ({ ...s, nominal: s.nominal.map(fr), unmatched: s.unmatched.map(fr) })),
    warnings: plan.warnings,
  };
}
