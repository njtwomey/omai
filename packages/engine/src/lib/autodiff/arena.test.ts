import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  add,
  configureArena,
  linspace,
  mul,
  ones,
  retain,
  sum,
  type Tensor,
  tanh,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { checkpoint, customVjp } from './custom.ts'
import {
  grad,
  gradAndAux,
  hessian,
  hvp,
  jacfwd,
  jacobian,
  jacrev,
  jvp,
  linearize,
  valueAndGrad,
  vhp,
  vjp,
} from './transforms.ts'
import { vmap } from './vmap.ts'

// The arena opens around the transforms that finish before they return, so a small array a function computes from data it
// closes over is a view on a 4 KB chunk. Every test here runs with the poison setting on: a chunk is filled with 0xFF bytes
// (NaN as a float) when its call ends, so an array that escaped its call shows NaN where it is used.
let before: ReturnType<typeof configureArena>
beforeEach(() => {
  before = configureArena({ enabled: true, poison: true })
})
afterEach(() => {
  configureArena(before)
})

const n = 20
const c = linspace(0.5, 1.5, n) as Tensor
const x0 = linspace(1, 2, n) as Tensor
const flat = (v: Value): number[] => toFlat(v)
const chunk = (t: Value): boolean => (t as Tensor).data.buffer.byteLength === 4096
const exactStorage = (t: Value): boolean => (t as Tensor).data.buffer.byteLength === (t as Tensor).data.byteLength
const allNaN = (v: Value): boolean => flat(v).every(Number.isNaN)

/** Whether two lists of numbers hold the same bits (NaN equals NaN, +0 differs from -0). */
function sameBits(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => Object.is(v, b[i]))
}

const batchRows = (linspace(0, 1, 6 * n) as Tensor).backend.wrap(
  'float64',
  [6, n],
  (linspace(0, 1, 6 * n) as Tensor).data,
)
const f = (x: Value): Value => sum(mul(tanh(mul(x, c)), add(mul(x, x), 1)))
const g = (x: Value): Value => mul(tanh(x), c)

describe('where the arena opens', () => {
  it('a temporary computed from closed-over data is a view on a chunk inside a transform and an ordinary array outside', () => {
    const seen: Tensor[] = []
    const probe = (x: Value): Value => {
      seen.push(mul(c, 2) as Tensor)
      return sum(mul(x, c))
    }
    grad(probe)(x0)
    valueAndGrad(probe)(x0)
    gradAndAux((x: Value) => [probe(x), 0] as const)(x0)
    jvp(probe, x0, x0)
    jacrev(probe)(x0)
    jacfwd(probe)(x0)
    jacobian(probe)(x0)
    hessian(probe)(x0)
    hvp(probe, x0, x0)
    vhp(probe, x0, x0)
    vmap(probe)(x0 as Value)
    expect(seen.length).toBeGreaterThanOrEqual(11)
    expect(seen.every(chunk)).toBe(true)
    seen.length = 0
    // Not in a plain call, not with arena: false, not with the setting off.
    probe(x0)
    grad(probe, { arena: false })(x0)
    valueAndGrad(probe, { arena: false })(x0)
    gradAndAux((x: Value) => [probe(x), 0] as const, { arena: false })(x0)
    jvp(probe, x0, x0, { arena: false })
    jacrev(probe, { arena: false })(x0)
    jacfwd(probe, { arena: false })(x0)
    jacobian(probe, { arena: false })(x0)
    hessian(probe, { arena: false })(x0)
    hessian(probe, { arena: false, mode: 'reverse' })(x0)
    hvp(probe, x0, x0, { arena: false })
    vhp(probe, x0, x0, { arena: false })
    vmap(probe, 0, 0, { arena: false })(x0 as Value)
    configureArena({ enabled: false })
    grad(probe)(x0)
    expect(seen.length).toBeGreaterThanOrEqual(15)
    expect(seen.every(exactStorage)).toBe(true)
  })

  it('opens only when no transform is running: a grad inside a vjp or a linearize computes on the heap', () => {
    const seen: Tensor[] = []
    const inner = (x: Value): Value => {
      seen.push(mul(c, 2) as Tensor)
      return sum(mul(x, c))
    }
    const { out, pullback } = vjp((x: Value) => grad(inner)(x), x0)
    expect(seen.every(exactStorage)).toBe(true)
    expect(seen.length).toBeGreaterThan(0)
    expect(flat(out)).toEqual(flat(c))
    pullback(ones([n]) as Value)
  })

  it('linearize is not scoped: its function runs a jvp each time, which opens its own arena and copies out', () => {
    const { out, tangentAt } = linearize(g, x0)
    expect(exactStorage(out)).toBe(true)
    const t = tangentAt(x0)
    expect(exactStorage(t)).toBe(true)
    expect(sameBits(flat(t), flat(jvp(g, x0, x0).tangent))).toBe(true)
    expect(flat(t).every(Number.isFinite)).toBe(true)
  })

  it('a transform inside a transform shares the outer arena: only the outermost call copies out', () => {
    const seen: Tensor[] = []
    const inner = (x: Value): Value => {
      seen.push(mul(c, 2) as Tensor)
      return sum(mul(mul(x, x), mul(x, x)))
    }
    const h = hessian(inner)(x0)
    expect(seen.every(chunk)).toBe(true)
    expect(exactStorage(h)).toBe(true)
    // The regression of the first prototype: the Hessian of a sum of fourth powers, 12 where it was 0.
    const ones20 = ones([n]) as Value
    const h1 = flat(hessian(inner)(ones20))
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) expect(h1[i * n + j]).toBe(i === j ? 12 : 0)
    }
    expect(flat(hvp(inner, ones20, ones20))).toEqual(flat(ones([n]) as Value).map(() => 12))
    expect(flat(vhp(inner, ones20, ones20))).toEqual(flat(ones([n]) as Value).map(() => 12))
    expect(flat(jvp((x: Value) => grad(inner)(x), ones20, ones20).tangent)).toEqual(Array.from({ length: n }, () => 12))
  })
})

describe('an array that a function keeps, with the poison setting on', () => {
  it('a concrete temporary stored outside the call is poisoned, and the gradient is right', () => {
    let kept: Tensor | undefined
    const gr = grad((x: Value) => {
      const t = mul(c, 2) as Tensor
      kept = t
      return sum(mul(x, t))
    })(x0)
    expect(flat(gr)).toEqual(flat(mul(c, 2)))
    expect(kept && allNaN(kept)).toBe(true)
    expect(kept && chunk(kept)).toBe(true)
  })

  it('stays correct without the poison setting, pinning its chunk', () => {
    configureArena({ poison: false })
    let kept: Tensor | undefined
    grad((x: Value) => {
      const t = mul(c, 2) as Tensor
      kept = t
      return sum(mul(x, t))
    })(x0)
    expect(flat(kept as Tensor)).toEqual(flat(mul(c, 2)))
    expect(kept && chunk(kept)).toBe(true)
  })

  it('retain keeps it in storage of its own', () => {
    const history: Tensor[] = []
    const gr = grad((x: Value) => {
      history.push(retain(mul(c, 2) as Tensor))
      return sum(mul(x, history[history.length - 1] as Tensor))
    })(x0)
    expect(flat(gr)).toEqual(flat(mul(c, 2)))
    expect(history.every((t) => exactStorage(t) && sameBits(flat(t), flat(mul(c, 2))))).toBe(true)
  })

  it('customVjp: residuals used inside the call are right, one stored outside is poisoned unless retained', () => {
    let residual: Tensor | undefined
    let stored: Tensor | undefined
    const scaled = customVjp({
      name: 'arena-scaled',
      forward: (x) => {
        residual = mul(c, 3) as Tensor
        stored = retain(residual)
        return mul(x, residual)
      },
      vjp: (ct, [x]) => [mul(ct, residual as Tensor), mul(x as Value, 0)].slice(0, 1),
    })
    const gr = grad((x: Value) => sum(scaled(x)))(x0)
    expect(flat(gr)).toEqual(flat(mul(c, 3)))
    expect(residual && allNaN(residual)).toBe(true)
    expect(stored && exactStorage(stored)).toBe(true)
    expect(flat(stored as Tensor)).toEqual(flat(mul(c, 3)))
    // Differentiating twice goes through the rule in forward mode: the same arena, the same right answer.
    const h = flat(hessian((x: Value) => sum(mul(scaled(x), x)))(x0))
    for (let i = 0; i < n; i++) expect(h[i * n + i]).toBeCloseTo(6 * (c.data[i] as number), 12)
  })

  it('checkpoint: the recomputation in the backward pass reads no array of an ended call', () => {
    const layer = checkpoint((x: Value) => tanh(mul(x, c)), { policy: 'nothing' })
    const withLayer = flat(grad((x: Value) => sum(layer(x)))(x0))
    const plain = flat(grad((x: Value) => sum(tanh(mul(x, c))))(x0))
    expect(withLayer.every(Number.isFinite)).toBe(true)
    expect(sameBits(withLayer, plain)).toBe(true)
    configureArena({ enabled: false })
    expect(sameBits(flat(grad((x: Value) => sum(layer(x)))(x0)), withLayer)).toBe(true)
  })

  it('values returned inside arrays and records (aux included) are copied out, and a class instance is not entered', () => {
    class Box {
      constructor(readonly held: Value) {}
    }
    const { grad: gr, aux } = gradAndAux((x: Value) => {
      const t = mul(c, 2)
      return [
        sum(mul(x, t)),
        {
          stats: [t, { deep: mul(c, 3) }],
          label: 'a',
          count: 4,
          box: new Box(mul(c, 5)),
          safe: new Box(retain(mul(c, 6))),
        },
      ] as const
    })(x0)
    expect(exactStorage(gr)).toBe(true)
    expect(flat(aux.stats[0])).toEqual(flat(mul(c, 2)))
    expect(exactStorage(aux.stats[0])).toBe(true)
    expect(flat(aux.stats[1].deep)).toEqual(flat(mul(c, 3)))
    expect(exactStorage(aux.stats[1].deep)).toBe(true)
    expect(aux.label).toBe('a')
    expect(aux.count).toBe(4)
    // A tensor inside a class instance is outside what the copy-out walks: poisoned here, and pinned without the poison.
    expect(allNaN(aux.box.held)).toBe(true)
    expect(flat(aux.safe.held)).toEqual(flat(mul(c, 6)))
  })

  it('pytree parameters and outputs: every leaf of the gradient, the Jacobians and vmap is exact storage', () => {
    const params = { w: x0, b: ones([n]) as Value }
    const gr = grad((p: { w: Value; b: Value }) => sum(mul(p.w, p.b)))(params)
    expect(exactStorage(gr.w) && exactStorage(gr.b)).toBe(true)
    expect(flat(gr.w)).toEqual(flat(ones([n]) as Value))
    expect(flat(gr.b)).toEqual(flat(x0))
    const { out, tangent } = jvp((p: { w: Value }) => [mul(p.w, c), { s: mul(p.w, 2) }] as const, { w: x0 }, { w: x0 })
    expect(
      exactStorage(out[0]) && exactStorage(tangent[0]) && exactStorage(out[1].s) && exactStorage(tangent[1].s),
    ).toBe(true)
    const rows = vmap(grad(f))(batchRows)
    expect(exactStorage(rows)).toBe(true)
    expect(flat(rows).every(Number.isFinite)).toBe(true)
  })

  it('vmap of a function that needs a concrete value falls back to a loop over the examples, inside the arena', () => {
    const looped = vmap((r: Value) =>
      mul(
        c,
        toFlat(r).reduce((a, b) => a + b, 0),
      ),
    )(batchRows)
    expect(exactStorage(looped)).toBe(true)
    const sums = Array.from({ length: 6 }, (_, i) =>
      flat(batchRows)
        .slice(i * n, (i + 1) * n)
        .reduce((a, b) => a + b, 0),
    )
    const want = sums.flatMap((s) => flat(mul(c, s)))
    expect(sameBits(flat(looped), want)).toBe(true)
  })

  it('a result held after the call stays right through later calls, in storage of its own', () => {
    const run = grad(f)
    const first = run(x0)
    const snapshot = flat(first)
    for (let i = 0; i < 25; i++) run(mul(x0, 1 + i / 10) as Value)
    expect(sameBits(flat(first), snapshot)).toBe(true)
    expect(exactStorage(first)).toBe(true)
    expect(snapshot.every(Number.isFinite)).toBe(true)
  })
})

describe('what a call can hold', () => {
  it('a loop that leaks one temporary a call pins one 4 KB chunk each, and no more', () => {
    const leaks: Tensor[] = []
    const run = grad((x: Value) => {
      leaks.push(mul(c, 2) as Tensor, mul(c, 3) as Tensor, mul(c, 4) as Tensor)
      return sum(mul(x, c))
    })
    for (let i = 0; i < 300; i++) run(x0)
    const chunks = new Set(leaks.map((t) => t.data.buffer))
    expect(leaks.length).toBe(900)
    expect(chunks.size).toBe(300)
    expect([...chunks].every((b) => b.byteLength === 4096)).toBe(true)
  })

  it('a loop that keeps results and leaks nothing holds only the results', () => {
    const run = grad(f)
    const results = Array.from({ length: 300 }, () => run(x0))
    expect(results.every(exactStorage)).toBe(true)
    expect(results.reduce((bytes, r) => bytes + (r as Tensor).data.buffer.byteLength, 0)).toBe(300 * n * 8)
  })

  it('a long loop inside one call holds at most 4 MB of chunks, however many temporaries it makes', () => {
    const big = ones([100]) as Tensor
    const kept: Tensor[] = []
    grad((x: Value) => {
      for (let i = 0; i < 8000; i++) kept.push(mul(big, i) as Tensor)
      return sum(mul(x, c))
    })(x0)
    expect(kept.length).toBe(8000)
    const chunks = new Set(kept.map((t) => t.data.buffer).filter((b) => b.byteLength === 4096))
    expect(chunks.size).toBe(1024)
    expect(kept.filter((t) => exactStorage(t)).length).toBe(8000 - 5 * 1024)
  })
})

describe('results are bit-identical with and without the arena', () => {
  const x = linspace(0.3, 1.7, n) as Value
  const v = linspace(-1, 1, n) as Value

  function everything(options: { readonly arena?: boolean }): Record<string, number[]> {
    const withAux = gradAndAux((p: Value) => [f(p), { s: mul(p, c) }] as const, options)(x)
    const vg = valueAndGrad(f, options)(x)
    const j = jvp((p: Value) => tanh(mul(p, c)), x, v, options)
    return {
      grad: flat(grad(f, options)(x)),
      value: flat(vg.value),
      valueGrad: flat(vg.grad),
      aux: flat(withAux.aux.s),
      auxGrad: flat(withAux.grad),
      jvpOut: flat(j.out),
      jvpTangent: flat(j.tangent),
      jacrev: flat(jacrev(g, options)(x)),
      jacfwd: flat(jacfwd(g, options)(x)),
      jacobian: flat(jacobian(g, options)(x)),
      hessian: flat(hessian(f, options)(x)),
      hessianReverse: flat(hessian(f, { ...options, mode: 'reverse' })(x)),
      hvp: flat(hvp(f, x, v, options)),
      vhp: flat(vhp(f, x, v, options)),
      vmap: flat(vmap((r: Value) => mul(tanh(r), c), 0, 0, options)(batchRows)),
      vmapGrad: flat(vmap(grad(f), 0, 0, options)(batchRows)),
    }
  }

  it('for every transform, with arena: false and with the setting off', () => {
    const withArena = everything({})
    const optionOff = everything({ arena: false })
    configureArena({ enabled: false })
    const settingOff = everything({})
    for (const name of Object.keys(withArena)) {
      expect(sameBits(withArena[name] as number[], optionOff[name] as number[]), `${name} (option)`).toBe(true)
      expect(sameBits(withArena[name] as number[], settingOff[name] as number[]), `${name} (setting)`).toBe(true)
      expect((withArena[name] as number[]).every(Number.isFinite), name).toBe(true)
    }
  })

  it('for a loop of many calls (the same bits each time)', () => {
    const run = grad(f)
    const first = flat(run(x))
    for (let i = 0; i < 50; i++) expect(sameBits(flat(run(x)), first)).toBe(true)
    // Chunks are never reused: results from different calls never share storage.
    const a = run(x) as Tensor
    const b = run(x) as Tensor
    expect(a.data.buffer).not.toBe(b.data.buffer)
  })
})
