// The extended-family model a gam/extended golden case describes: its family, the designs and the penalty the oracle
// stacked, and the starting coefficients. Node only; not published. Shared by the tests of `fitExtended` and `gamlssAlgorithm`.
import type { ExtendedFamily } from '../lib/dists/families/index.ts'
import { families } from '../lib/dists/index.ts'
import { type ExtendedModel, etaLikelihood } from '../lib/gam/extended.ts'
import { dsyev } from '../lib/numerics/linalg/index.ts'
import { type Tensor, toFlat } from '../lib/tensor/index.ts'
import { str } from './learn.ts'

const FAMILIES: Record<string, () => ExtendedFamily> = {
  beta: () => families.betaRegression(),
  negativeBinomial: () => families.negativeBinomialTheta(),
  gaussianLocationScale: () => families.gaussianLocationScale(),
  zeroInflatedPoisson: () => families.zeroInflatedPoissonLogit(),
  orderedCategorical: () => families.orderedCategorical(4),
  multinomial: () => families.multinomialLogit(3),
  gamlssGamma: () => families.gamlssExtended('gamma'),
  gamlssStudentT: () => families.gamlssExtended('studentT'),
}

export const flat = (t: Tensor): Float64Array => Float64Array.from(toFlat(t))

/** The structure of one smooth block spanning all the coefficients, the way the oracle stacks them. */
export function structureOf(S: Float64Array, P: number): ExtendedModel['structure'] {
  const { w } = dsyev(S, P)
  const top = Math.max(...Array.from(w))
  const rank = Array.from(w).filter((v) => v > 1e-9 * top).length
  return {
    p: P,
    blocks: [{ offset: 0, size: P, term: 0, matrix: S }],
    terms: [{ offset: 0, size: P, blocks: [0], rank }],
  }
}

/** The same penalty with one block per predictor that has any penalty, so that each predictor's block can be restricted. */
function structureByPredictor(
  S: Float64Array,
  P: number,
  spans: readonly { readonly offset: number; readonly width: number }[],
): ExtendedModel['structure'] {
  const blocks: ExtendedModel['structure']['blocks'][number][] = []
  const terms: ExtendedModel['structure']['terms'][number][] = []
  for (const { offset, width } of spans) {
    const sub = new Float64Array(width * width)
    for (let i = 0; i < width; i++)
      for (let j = 0; j < width; j++) sub[i * width + j] = S[(offset + i) * P + offset + j] ?? 0
    if (!sub.some((v) => v !== 0)) continue
    const { w } = dsyev(sub, width)
    const top = Math.max(...Array.from(w))
    const rank = Array.from(w).filter((v) => v > 1e-9 * top).length
    blocks.push({ offset, size: width, term: terms.length, matrix: sub })
    terms.push({ offset, size: width, blocks: [blocks.length - 1], rank })
  }
  return { p: P, blocks, terms }
}

/**
 * The model of a case of the `gam/extended` fixture. With `blocks`, the model also says where each predictor's
 * coefficients sit and splits the penalty by predictor (the designs themselves are not kept), which the Rigby-Stasinopoulos cycles of `gamlssAlgorithm` need.
 */
export function extendedModelOf(
  inputs: readonly Tensor[],
  params: Readonly<Record<string, unknown>>,
  blocks = false,
): ExtendedModel {
  const family = (FAMILIES[str(params, 'family')] as () => ExtendedFamily)()
  const y = flat(inputs[0] as Tensor)
  const n = y.length
  const designs = inputs.slice(1, -1).map((d) => ({ X: flat(d), p: (d.shape[1] as number) ?? 1 }))
  const S = flat(inputs[inputs.length - 1] as Tensor)
  const P = designs.reduce((a, d) => a + d.p, 0)
  const constants = Array.from(toFlat(params['constants'] as Tensor))
  const start = new Float64Array(P)
  let at = 0
  designs.forEach((d, k) => {
    start[at] = constants[k] ?? 0
    at += d.p
  })
  const spans = designs.map((d, k) => ({ offset: designs.slice(0, k).reduce((a, e) => a + e.p, 0), width: d.p }))
  const w = new Float64Array(n).fill(1)
  const aux0 = Array.from(toFlat(params['aux0'] as Tensor))
  return {
    n,
    likelihood: etaLikelihood(family, y, w, designs),
    structure: blocks ? structureByPredictor(S, P, spans) : structureOf(S, P),
    predictors: blocks
      ? spans.map((span, k) => ({ name: `predictor ${k}`, design: undefined as never, dropIntercept: false, ...span }))
      : [],
    terms: [],
    start,
    aux: family.aux(y, w).map((a, i) => ({ ...a, start: aux0[i] ?? a.start })),
    family,
  }
}
