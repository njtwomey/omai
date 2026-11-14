// The typed parameters of a guide: the spec every guide of the registry produces, the round trip between the typed value and the
// string-keyed record, the checks made when one is built (with the site named), the two scales, and the loop's errors for wrong
// initial parameters.
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../../base/index.ts'
import { bernoulli, dirichlet, gamma, normal, poisson } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { add, item, mul, tensor, toFlat, zeros } from '../../../tensor/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { guideSpecOf, initialParams, svi } from '../engines/svi.ts'
import { amortisedGuide } from '../guides/guides-amortised.ts'
import { guides } from '../registry/guides.ts'
import {
  constrain,
  constrainRecord,
  fieldKeys,
  fromRecord,
  fromSites,
  mapTensors,
  sitesOf,
  toRecord,
  unconstrain,
} from './guide-params.ts'
import { type GuideParamsKind, guideParamsKinds, guideSpec } from './spec.ts'

const POSITIVE = { kind: 'positive' } as const
const LOWER = { kind: 'lowerCholesky' } as const

// Three latents on different supports under no plate, and a plated local latent.
const model: Model = () => {
  const m = sample('m', normal(0, 1))
  const s = sample('s', gamma(2, 2))
  const w = sample('w', dirichlet(tensor([2, 3, 4])))
  plate('n', 4, () => {
    const z = sample('z', normal(m, s))
    observe('y', normal(add(z, 0), 0.5), tensor([0.1, 0.4, -0.2, 0.9]))
  })
  observe('c', normal(mul(w, tensor([1, 2, 3])), 0.3), tensor([0.5, 1.4, 1.3]))
}

// The automatic discrete guide covers the discrete latents as well, which the others refuse.
const withDiscrete: Model = () => {
  const m = sample('m', normal(0, 1))
  const c = sample('c', bernoulli({ probs: 0.4 }))
  const k = sample('k', poisson(3))
  observe('y', normal(add(add(m, c), mul(k, 0.1)), 1), 1.5)
}

const specOf = (name: string): ReturnType<typeof guideSpecOf> => {
  const program = name === 'autoDiscrete' ? withDiscrete : model
  const guide = guides.get(name).make(program, {}) as never
  return guideSpecOf(guide, undefined, initialParams(key(0), program, guide, undefined))
}

describe('the spec of every guide of the registry', () => {
  const built = guides.entries.filter((g) => g.needs.length === 0)

  it('declares a params kind for every guide', () => {
    expect(guides.entries.map((g) => g.params)).toEqual([
      'meanField',
      'fullRank',
      'lowRank',
      'delta',
      'flow',
      'flow',
      'structured',
      'mixture',
      'laplace',
      'encoder',
      'discrete',
      'flow',
      'flow',
      'flow',
      'structured',
    ])
    for (const g of guides.entries) expect(guideParamsKinds).toContain(g.params)
  })

  for (const entry of built) {
    it(`makes ${entry.params} records from the parameters of ${entry.name}`, () => {
      const spec = specOf(entry.name)
      const kinds = new Set(spec.sites.map((s) => s.family))
      expect(kinds.has(entry.params as GuideParamsKind)).toBe(true)
      // Nothing is left free: every parameter of an automatic guide belongs to its family (the discrete guide's also make a
      // normal per continuous site and the rate of a count).
      // The hierarchical guide's matrix of log-scale dependences, auto_scale_dep, is the one free parameter beside its family.
      const expected =
        entry.params === 'discrete'
          ? ['meanField', 'discrete', 'count']
          : entry.name === 'autoHierarchical'
            ? ['structured', 'free']
            : [entry.params]
      expect([...kinds]).toEqual(expected)
    })
  }

  it('gives a point mass the site support and a mean-field site the unconstrained shape of the site', () => {
    const delta = specOf('autoDelta').sites.find((s) => s.site === 'w')
    expect(delta?.support).toEqual({ kind: 'simplex' })
    expect(delta?.shape).toEqual([3])
    expect(delta?.fields[0]?.unconstrainedShape).toEqual([2])
    const field = specOf('autoNormal').sites.find((s) => s.site === 'w')
    expect(field?.shape).toEqual([2])
    expect(field?.support).toEqual({ kind: 'simplex' })
  })

  it('gives a joint guide one site, the flat latent, with the dimension of all the sites', () => {
    const spec = specOf('autoMultivariateNormal')
    expect(spec.sites).toHaveLength(1)
    expect(spec.sites[0]?.site).toBe('_auto_latent')
    // m (1) + s (1) + w (stick-breaking, 2) + z (4)
    expect(spec.sites[0]?.shape).toEqual([8])
    expect(spec.sites[0]?.fields.map((f) => [f.name, f.support.kind, f.shape])).toEqual([
      ['loc', 'real', [8]],
      ['scaleTril', 'lowerCholesky', [8, 8]],
    ])
  })

  it('groups the encoder weights of an amortised guide and leaves its other sites mean-field', () => {
    const x = tensor([0.2, -0.4, 0.9, 1.3])
    const amortised: Model = () => {
      const g = sample('g', normal(0, 1))
      plate('n', 4, () => {
        const z = sample('z', normal(g, 1))
        observe('y', normal(z, 0.5), x)
      })
    }
    const guide = amortisedGuide(amortised, { sites: ['z'], input: () => x, hidden: [3] })
    const spec = guideSpecOf(guide, undefined, initialParams(key(0), amortised, guide, undefined))
    expect(spec.sites.map((s) => [s.family, s.site])).toEqual([
      ['meanField', 'g'],
      ['encoder', 'z'],
    ])
    expect(spec.sites[1]?.fields.map((f) => f.key)).toEqual(['z_enc_0', 'z_enc_1', 'z_enc_2', 'z_enc_3'])
  })

  it('groups the layers of a flow and gives a one-dimensional flow none', () => {
    const flow = specOf('autoIafNormal').sites[0]
    expect(flow?.family).toBe('flow')
    expect(flow?.fields.map((f) => f.name).slice(0, 2)).toEqual(['loc', 'scale'])
    expect(flow?.fields.length).toBeGreaterThan(2)
    const one: Model = () => {
      sample('x', normal(0, 1))
    }
    const guide = guides.get('autoIafNormal').make(one, {}) as never
    const spec = guideSpecOf(guide, undefined, initialParams(key(0), one, guide, undefined))
    expect(spec.sites[0]?.fields.map((f) => f.name)).toEqual(['loc', 'scale'])
  })
})

describe('the typed value and the string-keyed record', () => {
  const guide = guides.get('autoNormal').make(model, {}) as never
  const init = initialParams(key(1), model, guide, undefined)
  const spec = guideSpecOf(guide, undefined, init)

  it('round-trips: the record is the one it was made from, in its order and with the same tensors', () => {
    const p = fromRecord('constrained', spec, init.values)
    const back = toRecord(p)
    expect(Object.keys(back)).toEqual(Object.keys(init.values))
    for (const [k, v] of Object.entries(init.values)) expect(back[k]).toBe(v)
  })

  it('keeps the order of the record it was built from, as an optimiser that sorts the keys leaves it', () => {
    const sorted = Object.fromEntries(Object.entries(init.values).sort(([a], [b]) => (a < b ? -1 : 1)))
    expect(Object.keys(toRecord(fromRecord('unconstrained', spec, sorted as never)))).toEqual(Object.keys(sorted))
  })

  it('has one typed record per site, with loc and scale by name', () => {
    const p = fromRecord('constrained', spec, init.values)
    const m = sitesOf(p, 'meanField').find((s) => s.site === 'm')
    expect(m?.loc).toBe(init.values['m_auto_loc'])
    expect(m?.scale).toBe(init.values['m_auto_scale'])
    expect(fieldKeys(spec, 'm')).toEqual({ loc: 'm_auto_loc', scale: 'm_auto_scale' })
  })

  it('moves between the scales through the bijector of each support', () => {
    const constrained = fromRecord('constrained', spec, init.values)
    const u = unconstrain(constrained)
    // A positive scale is its log, a simplex point is stick-breaking: the unconstrained shape of w is [2].
    expect(item(toRecord(u)['s_auto_scale'] as never)).toBeCloseTo(
      Math.log(item(init.values['s_auto_scale'] as never)),
      12,
    )
    expect(u.phase).toBe('unconstrained')
    const back = toRecord(constrain(u))
    for (const [k, v] of Object.entries(init.values))
      for (const [i, x] of toFlat(back[k] as never).entries()) expect(x).toBeCloseTo(toFlat(v)[i] as number, 12)
  })

  it('constrains a record of traced values as the loop does, and leaves a key the spec does not know alone', () => {
    const u = toRecord(unconstrain(fromRecord('constrained', spec, init.values)))
    const c = constrainRecord(spec, { ...u, other: tensor(7) })
    expect(item(c['other'] as never)).toBe(7)
    expect(item(c['s_auto_scale'] as never)).toBeCloseTo(item(init.values['s_auto_scale'] as never), 12)
  })

  it('maps its tensors and rebuilds from site records', () => {
    const p = fromRecord('constrained', spec, init.values)
    const doubled = mapTensors(p, 'constrained', (v) => mul(v, 2) as never)
    expect(item(toRecord(doubled)['m_auto_loc'] as never)).toBe(2 * item(init.values['m_auto_loc'] as never))
    const same = fromSites('constrained', spec, p.sites)
    expect(toRecord(same)).toEqual(toRecord(p))
    expect(() => fromSites('constrained', spec, p.sites.slice(1))).toThrow(OmaiError)
  })
})

describe('what is checked when a spec or a value is built', () => {
  const shapeError = (f: () => unknown): OmaiError => {
    try {
      f()
    } catch (e) {
      return e as OmaiError
    }
    throw new Error('did not throw')
  }

  it('names the site and the field of a tensor of the wrong shape, with the code shape', () => {
    const spec = guideSpec({ x_auto_loc: tensor([0, 0]), x_auto_scale: tensor([1, 1]) }, { x_auto_scale: POSITIVE })
    const e = shapeError(() =>
      fromRecord('constrained', spec, { x_auto_loc: tensor([0, 0]), x_auto_scale: tensor([1, 1, 1]) }),
    )
    expect(e.code).toBe('shape')
    expect(e.message).toMatch(/site x: scale \(x_auto_scale\) has shape \[3\] on the constrained scale, expected \[2\]/)
  })

  it('names the site when the scale and the location of a site disagree', () => {
    const e = shapeError(() =>
      guideSpec({ x_auto_loc: tensor([0, 0]), x_auto_scale: tensor([1]) }, { x_auto_scale: POSITIVE }),
    )
    expect(e.code).toBe('shape')
    expect(e.message).toMatch(/site x: scale has shape \[1\], expected \[2\]/)
  })

  it('checks a site against the shape the guide declares for it', () => {
    const declared = {
      name: 'x',
      support: { kind: 'real' } as const,
      shape: [3],
      unconstrainedShape: [3],
      size: 3,
    }
    const e = shapeError(() =>
      guideSpec(
        { x_auto_loc: tensor([0, 0]), x_auto_scale: tensor([1, 1]) },
        { x_auto_scale: POSITIVE },
        { sites: [declared] },
      ),
    )
    expect(e.message).toMatch(/site x: loc has shape \[2\], expected \[3\] \(the unconstrained shape of the site\)/)
  })

  it('checks the factors of a joint guide against the latent dimension', () => {
    const e = shapeError(() =>
      guideSpec({ auto_loc: tensor([0, 0, 0]), auto_scale_tril: zeros([2, 2]) }, { auto_scale_tril: LOWER }),
    )
    expect(e.message).toMatch(/site _auto_latent: scaleTril has shape \[2, 2\], expected \[3, 3\]/)
    const f = shapeError(() =>
      guideSpec(
        { auto_loc: tensor([0, 0, 0]), auto_scale_tril: zeros([3, 3]) },
        { auto_scale_tril: LOWER },
        { sites: [{ name: 'x', support: { kind: 'real' }, shape: [2], unconstrainedShape: [2], size: 2 }] },
      ),
    )
    expect(f.message).toMatch(/site _auto_latent: loc has shape \[3\], expected \[2\]/)
  })

  it('refuses a tensor that is not floating-point', () => {
    const e = shapeError(() => guideSpec({ b: tensor([1, 2], { dtype: 'int32' }) }, {}))
    expect(e.code).toBe('shape')
    expect(e.message).toMatch(/site b: value has dtype int32/)
  })

  it('refuses a missing key and a kind the guide did not declare', () => {
    const spec = guideSpec({ a: tensor(0), b: tensor(1) }, {})
    expect(() => fromRecord('constrained', spec, { a: tensor(0) })).toThrow(/site b: no value for value \(b\)/)
    expect(() =>
      guideSpec({ x_auto_loc: tensor(0), x_auto_scale: tensor(1) }, { x_auto_scale: POSITIVE }, { kind: 'fullRank' }),
    ).toThrow(/declares fullRank parameters but its parameters are meanField/)
  })

  it('treats a parameter that fits no family as free, under its own name', () => {
    const spec = guideSpec({ q_loc: tensor(0.1), q_scale: tensor(0.5) }, { q_scale: POSITIVE })
    expect(spec.sites.map((s) => [s.family, s.site, s.support.kind])).toEqual([
      ['free', 'q_loc', 'real'],
      ['free', 'q_scale', 'positive'],
    ])
  })
})

describe('the loop refuses initial parameters of the wrong shape, naming the site', () => {
  const one: Model = () => {
    const m = sample('m', normal(0, 1))
    observe('y', normal(m, 1), 2)
  }

  it('says site m for a scale of the wrong shape', () => {
    let error: unknown
    try {
      svi(one, undefined, { key: key(0), numSteps: 2, initParams: { m_auto_scale: tensor([1, 2]) } })
    } catch (e) {
      error = e
    }
    expect(error).toBeInstanceOf(OmaiError)
    expect((error as OmaiError).code).toBe('shape')
    expect((error as OmaiError).message).toMatch(/site m: scale \(m_auto_scale\) has shape \[2\]/)
  })
})
