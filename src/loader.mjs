// 离线装载器：分批接收片段，回答
//   - 哪些独立参数可用于仅推理（inferenceOnly）
//   - 哪些分组确实能从同一迭代继续训练（resumable）
//   - 已经完成的逻辑范围是否还能复用（receipts / 会话内复用 / 失效重交）
//   - 仍待交接的区段（pending）与可装载结果（execute）
// 同一权重的多个视图可经 resolveView 回查实际存储。

import {
  fullRect, rectFromFlat, rectToFlat, rectDims, rectArea, rectIntersect,
  orderAxes, linearIndex, coordsOf, viewRectToBase,
} from './rects.mjs';
import {
  normalizeShard, compileFromFragments, serializePlan, versionKey, compareVersions,
} from './compile.mjs';

export function createLoader(program, options = {}) {
  const constraints = {
    buffer: options.target?.singleBufferValues ?? Infinity,
    writeOrder: options.target?.writeOrder ?? 'row',
    permutation: options.mapping?.permutation ?? null,
  };
  const state = { fragments: [], batches: [], receipts: [], loaded: new Map(), nextId: 0 };

  function plan() {
    return compileFromFragments(program, state.fragments, constraints);
  }

  function ingest(shards, label = `批次${state.batches.length + 1}`) {
    for (const s of shards) {
      const frag = normalizeShard(program, s, `f${state.nextId++}`);
      frag.batch = label;
      state.fragments.push(frag);
    }
    state.batches.push({ label, count: shards.length });
    return status();
  }

  function acknowledge(receipts) {
    for (const r of receipts ?? []) state.receipts.push(r);
    return status();
  }

  // 回执对照：complete 且版本仍是当前可恢复版本 → 可复用；
  // staged 且版本已凑齐 → 可提交；版本不符 → 需重新交接。
  function reconcile(p) {
    const reusable = [];
    const redeliver = [];
    const commits = [];
    const stagedWaiting = [];
    for (const r of state.receipts) {
      const tensor = program.tensorMap.get(r.tensor);
      if (!tensor) continue;
      let rect;
      if (r.rect) rect = rectFromFlat(r.rect);
      else if (r.columns && tensor.shape.length === 2) {
        rect = fullRect(tensor.shape);
        rect[1] = [r.columns[0], r.columns[1]];
      } else continue;
      const analysis = p.storages.get(r.tensor);
      const matchesReceipt = v => v.step === r.step && (r.epoch === undefined || v.epoch === r.epoch);
      const isCurrent = analysis.recoverable && matchesReceipt(analysis.recoverable);
      const tiles = p.tiles.filter(t => t.tensor === r.tensor && rectIntersect(t.rect, rect));
      for (const tile of tiles) {
        const entry = { tensor: r.tensor, tile: tile.index, rect: tile.rect, receipt: { epoch: r.epoch, step: r.step, state: r.state } };
        if (r.state === 'complete') {
          if (isCurrent) reusable.push({ ...entry, version: analysis.recoverable });
          else redeliver.push({ ...entry, reason: '回执版本与当前可恢复版本不一致，已完成范围不能复用' });
        } else if (r.state === 'staged') {
          if (isCurrent) commits.push({ ...entry, version: analysis.recoverable });
          else if (analysis.completeVersions.some(matchesReceipt)) {
            redeliver.push({ ...entry, reason: '暂存版本已被更新版本取代' });
          } else stagedWaiting.push({ ...entry, reason: '暂存数据所属版本尚未凑齐完整覆盖' });
        }
      }
    }
    return { reusable, redeliver, commits, stagedWaiting };
  }

  function status() {
    const p = plan();
    const rec = reconcile(p);

    const inferenceOnly = [];
    for (const t of program.tensors) {
      if (t.kind !== 'param') continue;
      const a = p.storages.get(t.name);
      if (a.recoverable) inferenceOnly.push({ tensor: t.name, version: a.recoverable });
    }
    for (const v of program.views) {
      const base = program.tensorMap.get(v.base);
      const a = p.storages.get(v.base);
      if (base.kind === 'param' && a?.recoverable) {
        inferenceOnly.push({ view: v.name, of: v.base, version: a.recoverable });
      }
    }

    const resumable = [];
    for (const g of program.groups) {
      const lists = g.members.map(m => p.storages.get(m).completeVersions);
      const common = lists.reduce((acc, l) => acc.filter(v => l.some(w => versionKey(w) === versionKey(v))));
      if (common.length > 0) {
        resumable.push({ group: g.name, members: g.members, version: [...common].sort(compareVersions).at(-1) });
      }
    }

    return {
      batches: state.batches,
      ...serializePlan(p),
      inferenceOnly,
      resumable,
      receipts: rec,
      views: program.views.map(v => ({ name: v.name, base: v.base, perm: v.perm })),
      loaded: [...state.loaded.keys()],
    };
  }

  function copyInto(frag, readRect, tileRect, targetAxes, buf) {
    const fragDims = rectDims(frag.rect);
    const tileDims = rectDims(tileRect);
    for (const coord of coordsOf(readRect, frag.axes)) {
      const src = linearIndex(coord.map((c, i) => c - frag.rect[i][0]), fragDims, frag.axes);
      const dst = linearIndex(coord.map((c, i) => c - tileRect[i][0]), tileDims, targetAxes);
      buf[dst] = frag.values[src];
    }
  }

  function materialize(p, tile, targetAxes) {
    const buf = new Array(rectArea(tile.rect)).fill(null);
    for (const s of p.steps.filter(x => x.tensor === tile.tensor && x.tile === tile.index)) {
      for (const read of s.reads) {
        const frag = state.fragments.find(f => f.id === read.fragment);
        copyInto(frag, read.rect, tile.rect, targetAxes, buf);
      }
    }
    return buf;
  }

  // 执行可装载步骤：版本一致的回执范围直接复用，暂存范围提交，
  // 会话内已装载且版本未变的范围不重传；版本失效的范围列入 stale。
  function execute() {
    const p = plan();
    const rec = reconcile(p);
    const reusableKeys = new Set(rec.reusable.map(r => `${r.tensor}#${r.tile}`));
    const commitKeys = new Set(rec.commits.map(c => `${c.tensor}#${c.tile}`));

    // 先列出失效的已完成范围：版本已不再是当前可恢复版本，不能复用
    const stale = [];
    for (const [key, entry] of state.loaded) {
      const tensor = key.split('#')[0];
      const a = p.storages.get(tensor);
      if (!a?.recoverable || versionKey(a.recoverable) !== versionKey(entry.version)) {
        stale.push({ key, version: entry.version });
      }
    }

    const results = [];
    const loadedNow = [];
    const reused = [];
    const committed = [];
    for (const tile of p.tiles) {
      const a = p.storages.get(tile.tensor);
      if (!a.recoverable) continue;
      const key = `${tile.tensor}#${tile.index}`;
      const t = program.tensorMap.get(tile.tensor);
      const targetAxes = orderAxes(constraints.writeOrder, t.shape.length);
      const prev = state.loaded.get(key);
      if (prev && versionKey(prev.version) === versionKey(a.recoverable)) {
        reused.push({ tensor: tile.tensor, tile: tile.index, via: 'session', version: prev.version });
        results.push({ tensor: tile.tensor, tile: tile.index, unit: tile.unit, rect: tile.rect, values: prev.values, origin: 'reused', version: prev.version });
        continue;
      }
      const values = materialize(p, tile, targetAxes);
      let origin = 'loaded';
      if (reusableKeys.has(key)) {
        origin = 'receipt';
        reused.push({ tensor: tile.tensor, tile: tile.index, via: 'receipt', version: a.recoverable });
      } else if (commitKeys.has(key)) {
        origin = 'committed';
        committed.push({ tensor: tile.tensor, tile: tile.index, version: a.recoverable });
      } else {
        const tileSteps = p.steps.filter(s => s.tensor === tile.tensor && s.tile === tile.index);
        loadedNow.push({
          tensor: tile.tensor, tile: tile.index, version: a.recoverable,
          steps: tileSteps.map(s => ({ id: s.id, rect: rectToFlat(s.rect), reads: s.reads.map(r => ({ fragment: r.fragment, rect: rectToFlat(r.rect) })), bufferPeak: s.bufferPeak })),
        });
      }
      state.loaded.set(key, { version: a.recoverable, values });
      results.push({ tensor: tile.tensor, tile: tile.index, unit: tile.unit, rect: tile.rect, values, origin, version: a.recoverable });
    }

    const units = {};
    for (const r of results) {
      (units[r.unit] ??= []).push({ tensor: r.tensor, tile: r.tile, rect: rectToFlat(r.rect), values: r.values, origin: r.origin });
    }
    const serialized = serializePlan(p);
    return {
      units,
      results: results.map(r => ({ ...r, rect: rectToFlat(r.rect) })),
      loadedNow, reused, committed, stale,
      blocked: serialized.blocked,
      pending: serialized.pending,
    };
  }

  // 视图（或张量）→ 实际存储：给出覆盖查询区的片段与元素偏移。
  function resolveView(name, rect = null) {
    const view = program.viewMap.get(name);
    const baseName = view ? view.base : name;
    const base = program.tensorMap.get(baseName);
    if (!base) throw new Error(`未知视图或张量: ${name}`);
    const query = rect ? rectFromFlat(rect) : fullRect(view ? view.shape : base.shape);
    const baseRect = view ? viewRectToBase(query, view.perm) : query;
    const a = plan().storages.get(baseName);
    const pool = a.recoverable
      ? state.fragments.filter(f => f.storage === baseName && versionKey(f.version) === versionKey(a.recoverable))
      : state.fragments.filter(f => f.storage === baseName);
    const hits = [];
    for (const f of pool) {
      const inter = rectIntersect(f.rect, baseRect);
      if (!inter) continue;
      const dims = rectDims(f.rect);
      const offsets = [...coordsOf(inter, f.axes)]
        .map(c => linearIndex(c.map((v, i) => v - f.rect[i][0]), dims, f.axes));
      hits.push({ fragment: f.id, tensor: f.storage, via: f.via, rect: rectToFlat(inter), version: f.version, offsets });
    }
    return {
      query: { name, rect: rectToFlat(query) },
      storage: baseName,
      rect: rectToFlat(baseRect),
      version: a.recoverable,
      fragments: hits,
    };
  }

  return { ingest, acknowledge, status, execute, resolveView, plan };
}
