// N 维左闭右开矩形运算、存储次序线性化与视图坐标变换。
// rect 写作 [[lo,hi), [lo,hi), ...]，与记录里的 [r0,r1,c0,c1] 扁平形式互转。

export function fullRect(shape) {
  return shape.map(d => [0, d]);
}

export function rectFromFlat(flat) {
  if (!Array.isArray(flat) || flat.length === 0 || flat.length % 2 !== 0) {
    throw new Error(`rect 应为偶数长度数组，得到 ${JSON.stringify(flat)}`);
  }
  const rect = [];
  for (let i = 0; i < flat.length; i += 2) rect.push([flat[i], flat[i + 1]]);
  return rect;
}

export function rectToFlat(rect) {
  return rect.flat();
}

export function rectDims(rect) {
  return rect.map(([lo, hi]) => hi - lo);
}

export function rectArea(rect) {
  return rectDims(rect).reduce((a, b) => a * b, 1);
}

export function rectEmpty(rect) {
  return rect.some(([lo, hi]) => hi <= lo);
}

export function rectEqual(a, b) {
  return a.length === b.length && a.every(([lo, hi], i) => lo === b[i][0] && hi === b[i][1]);
}

export function rectContains(outer, inner) {
  return outer.every(([lo, hi], i) => lo <= inner[i][0] && inner[i][1] <= hi);
}

export function rectIntersect(a, b) {
  const out = a.map(([lo, hi], i) => [Math.max(lo, b[i][0]), Math.min(hi, b[i][1])]);
  return rectEmpty(out) ? null : out;
}

function replaceAxis(rect, axis, range) {
  return rect.map((ax, i) => (i === axis ? [...range] : [...ax]));
}

// a \ b：返回互不重叠的矩形列表。
export function rectSubtract(a, b) {
  const inter = rectIntersect(a, b);
  if (!inter) return [a.map(ax => [...ax])];
  const out = [];
  let cur = a.map(ax => [...ax]);
  for (let ax = 0; ax < a.length; ax++) {
    const [lo, hi] = cur[ax];
    const [ilo, ihi] = inter[ax];
    if (ilo > lo) out.push(replaceAxis(cur, ax, [lo, ilo]));
    if (ihi < hi) out.push(replaceAxis(cur, ax, [ihi, hi]));
    cur = replaceAxis(cur, ax, [Math.max(lo, ilo), Math.min(hi, ihi)]);
  }
  return out.filter(r => !rectEmpty(r));
}

// target 未被 pieces 覆盖的部分。
export function rectMissing(target, pieces) {
  let remaining = [target.map(ax => [...ax])];
  for (const p of pieces) remaining = remaining.flatMap(r => rectSubtract(r, p));
  return remaining;
}

export function rectCovered(target, pieces) {
  return rectMissing(target, pieces).length === 0;
}

// 存储次序：'row' → 轴升序（行优先），'column' → 轴降序（列优先），或显式轴置换。
export function orderAxes(order, ndim) {
  if (order === 'row') return Array.from({ length: ndim }, (_, i) => i);
  if (order === 'column') return Array.from({ length: ndim }, (_, i) => ndim - 1 - i);
  if (Array.isArray(order)) {
    const sorted = [...order].sort((x, y) => x - y);
    if (sorted.length !== ndim || sorted.some((v, i) => v !== i)) {
      throw new Error(`非法维度次序 ${JSON.stringify(order)}，应为 0..${ndim - 1} 的置换`);
    }
    return [...order];
  }
  throw new Error(`未知维度次序 ${JSON.stringify(order)}`);
}

export function strides(dims, axes) {
  const out = new Array(dims.length);
  let acc = 1;
  for (let k = axes.length - 1; k >= 0; k--) {
    out[axes[k]] = acc;
    acc *= dims[axes[k]];
  }
  return out;
}

// coord 为相对坐标（已减去区域下界）。
export function linearIndex(coord, dims, axes) {
  const s = strides(dims, axes);
  let idx = 0;
  for (let ax = 0; ax < coord.length; ax++) idx += coord[ax] * s[ax];
  return idx;
}

// 按 axes（慢→快）枚举 rect 内全部坐标。
export function* coordsOf(rect, axes) {
  const coord = rect.map(([lo]) => lo);
  const total = rectArea(rect);
  for (let n = 0; n < total; n++) {
    yield [...coord];
    for (let k = axes.length - 1; k >= 0; k--) {
      const ax = axes[k];
      coord[ax] += 1;
      if (coord[ax] < rect[ax][1]) break;
      coord[ax] = rect[ax][0];
    }
  }
}

// 视图坐标 → 基础坐标：视图轴 i 读基础轴 perm[i]。
export function viewRectToBase(rect, perm) {
  const out = new Array(perm.length);
  for (let i = 0; i < perm.length; i++) out[perm[i]] = rect[i];
  return out;
}

// 基础坐标 → 视图坐标。
export function baseRectToView(rect, perm) {
  return rect.map((_, i) => rect[perm[i]]);
}
