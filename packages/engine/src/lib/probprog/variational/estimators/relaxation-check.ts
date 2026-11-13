/**
 * Whether a program can take a relaxed value at its discrete sites, found by running it. The Concrete relaxation hands the
 * model a point of (0, 1) or of the simplex where it expects a 0 or 1 or a one-hot vector, so it is valid only where the
 * model uses the value through a smooth function. The report runs the program once with each Bernoulli and one-hot site's value
 * replaced by an interior point carrying a tag, follows the tag through every tensor operation (as the dependency analysis
 * of a program does) and records the operations that read a tagged value as an index (`take`, `takeAlongAxis`, a cast to an
 * integer) or through a step (a comparison, a floor, an argmax: anything with a zero derivative), which have no meaning
 * for a relaxed value. It also records the discrete sites of other families, which have no relaxation, and the error the
 * program raises when it is given the relaxed value.
 */

import { key as makeKey } from '../../../random/index.ts'
import { bind, full, isTraced, type Primitive, type Trace, type Traced, type Value } from '../../../tensor/index.ts'
import { isolated } from '../../_stack.ts'
import { handle, isDiscrete, seed, traceOf } from '../../handlers.ts'
import type { Model } from '../../primitives.ts'
import { familyOfSite, RELAXABLE } from './relaxation.ts'

/** How an operation reads a relaxed value: as an index, or through a step (a comparison, a rounding). */
export type RelaxedUseKind = 'index' | 'step'

/** One operation that reads the value of a relaxed site in a way a relaxed value cannot stand for. */
export interface RelaxedUse {
  /** The site whose value is read. */
  readonly site: string
  /** The tensor operation (`take`, `greater`, `cast`, ...). */
  readonly operation: string
  readonly kind: RelaxedUseKind
}

/** What running a program with relaxed values at its discrete sites showed. */
export interface RelaxationReport {
  /** The Bernoulli and one-hot categorical latent sites, which have a relaxation. */
  readonly sites: readonly string[]
  /** The discrete latent sites of another family (a categorical, a binomial, a Poisson), which have none, with their family. */
  readonly unsupported: readonly { readonly site: string; readonly family: string }[]
  /** The operations that read a relaxed site's value as an index or through a step. */
  readonly uses: readonly RelaxedUse[]
  /** The message of the error the program raised given relaxed values, if it raised one. */
  readonly error?: string
}

const INDEXED = new Set(['take', 'takeAlongAxis', 'takeScatter', 'putAlongAxisAdd'])

interface Tagged extends Traced {
  readonly primal: Value
  readonly sources: ReadonlySet<string>
}

const EMPTY: ReadonlySet<string> = new Set()

/** A trace that tags values with the sites they came from and records how each operation reads a tagged value. */
function useTrace(uses: RelaxedUse[]): Trace & { readonly tag: (value: Value, source: string) => Value } {
  const trace: Trace & { readonly tag: (value: Value, source: string) => Value } = {
    level: Number.MAX_SAFE_INTEGER,
    lift: (x) => make(x, EMPTY),
    process: <P>(primitive: Primitive<P>, inputs: readonly Traced[], params: P): readonly Value[] => {
      const ins = inputs as readonly Tagged[]
      let sources = EMPTY
      ins.forEach((x, position) => {
        if (!isOwn(x) || x.sources.size === 0) return
        for (const site of x.sources) {
          const asIndex =
            (INDEXED.has(primitive.name) && position >= 1) ||
            (primitive.name === 'cast' &&
              String((params as { readonly dtype?: string } | null)?.dtype).startsWith('int'))
          if (asIndex || primitive.zeroDerivative === true)
            uses.push({ site, operation: primitive.name, kind: asIndex ? 'index' : 'step' })
        }
        sources = sources.size === 0 ? x.sources : new Set([...sources, ...x.sources])
      })
      const outputs = bind(
        primitive,
        ins.map((x) => (isOwn(x) ? x.primal : (x as unknown as Value))),
        params,
      )
      return outputs.map((o) => make(o, sources))
    },
    tag: (value, source) => make(value, new Set([source])),
  }
  function isOwn(x: unknown): x is Tagged {
    return isTraced(x) && x.trace === trace
  }
  function make(primal: Value, sources: ReadonlySet<string>): Tagged {
    return { kind: 'traced', dtype: primal.dtype, shape: primal.shape, trace, primal, sources }
  }
  return trace
}

/**
 * Run a program with an interior point (a probability of one half, uniform weights) at each of its Bernoulli and one-hot
 * categorical latent sites and report how the program reads them.
 *
 * @param model - A program closed over its data.
 * @returns The relaxable sites, the discrete sites with no relaxation, the operations that read a relaxed value as an index or
 *   through a step, and the error the program raised, if any.
 * @concept variational-inference
 * @example
 * ```ts
 * import { relaxationReport, sample } from 'omai-engine/probprog'
 * import { bernoulli, categorical } from 'omai-engine/dists'
 * import { take, tensor } from 'omai-engine/tensor'
 * const gathers = () => { const z = sample('z', bernoulli({ probs: 0.3 })); sample('x', categorical({ probs: take(tensor([[0.2, 0.8], [0.5, 0.5]]), z) })) }
 * relaxationReport(gathers).uses.filter((u) => u.operation === 'take').map((u) => `${u.site}:${u.kind}`) // => ['z:index']
 * ```
 */
export function relaxationReport(model: Model): RelaxationReport {
  const proto = isolated(() => traceOf(seed(model, makeKey(0)), undefined))
  const sites: string[] = []
  const unsupported: { site: string; family: string }[] = []
  const starts = new Map<string, Value>()
  for (const s of proto.sites.values()) {
    if (s.type !== 'sample' || s.isObserved || s.isFactor || !isDiscrete(s.fn.support)) continue
    const family = familyOfSite(s)
    if (!RELAXABLE.includes(family)) {
      unsupported.push({ site: s.name, family })
      continue
    }
    sites.push(s.name)
    const states = family === 'bernoulli' ? 2 : (s.value.shape[s.value.shape.length - 1] ?? 1)
    starts.set(s.name, full(s.value.shape, 1 / states))
  }
  const uses: RelaxedUse[] = []
  if (sites.length === 0) return { sites, unsupported, uses }
  const trace = useTrace(uses)
  const probed = handle(model, () => ({
    process: (msg) => {
      const start = msg.type === 'sample' && !msg.isObserved ? starts.get(msg.name) : undefined
      if (start !== undefined) msg.value = trace.tag(start, msg.name)
    },
  }))
  try {
    isolated(() => traceOf(seed(probed, makeKey(0)), undefined))
  } catch (e) {
    return { sites, unsupported, uses: dedupe(uses), error: e instanceof Error ? e.message : String(e) }
  }
  return { sites, unsupported, uses: dedupe(uses) }
}

/** The uses without repeats of one site, operation and kind. */
function dedupe(uses: readonly RelaxedUse[]): RelaxedUse[] {
  const seen = new Set<string>()
  return uses.filter((u) => {
    const id = `${u.site}|${u.operation}|${u.kind}`
    if (seen.has(id)) return false
    seen.add(id)
    return true
  })
}
