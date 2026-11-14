/**
 * A hierarchical guide for models with global latents and local latents under plates (eight schools, radon, any varying-effects
 * model), in the manner of hierarchical variational models (Ranganath, Tran and Blei 2016, arXiv:1511.02386) and the conditional
 * guides of Pyro's `AutoHierarchicalNormalMessenger` and Ambrogioni et al.'s ASVI (arXiv:2002.00643): the global latents
 * (the sites outside every plate: a mean, a scale) have a joint full-rank Gaussian on the unconstrained scale, and each local
 * coordinate (a site inside a plate) is a Gaussian given the globals whose mean AND log-scale are learned linear functions of
 * them. `autoStructured` covers the first of those (a linear mean given the blocks it depends on) and not the second: its
 * conditionals have a constant variance, so it cannot follow a funnel, where the spread of the local effects shrinks with the
 * global scale. Here the neck of the funnel is a conditional whose log-scale falls linearly with the log of the global scale.
 */

import { OmaiError } from '../../../base/index.ts'
import { type Distribution, defineDistribution, type Support, unavailable } from '../../../dists/index.ts'
import { solveTriangular } from '../../../numerics/linalg/index.ts'
import { normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  asTensor,
  concat,
  diagonal,
  div,
  exp,
  eye,
  full,
  log,
  matmul,
  mul,
  primalOf,
  reshape,
  sub,
  sum,
  type TensorLike,
  transpose,
  type Value,
  zeros,
} from '../../../tensor/index.ts'
import { type Model, param } from '../../primitives.ts'
import { type AutoGuide, type AutoGuideOptions, cachedGuideSites, type GuideSite, jointGuide } from './guides.ts'

/** The coordinates of the flat latent vector that belong to global sites, as a `[D]` vector of ones and zeros. */
function globalMask(sites: readonly GuideSite[]): Value {
  return concat(sites.map((s) => full([s.size], s.plates.length === 0 ? 1 : 0)))
}

const asValue = (v: TensorLike | undefined, name: string): Value => {
  if (v === undefined) throw new OmaiError('value', `autoHierarchical: no parameter ${name}`)
  return primalOf(asTensor(v))
}

/**
 * The distribution of the flat latent vector of a hierarchical guide, from its parameters: the global coordinates (where
 * `isGlobal` is one) are N(loc, L L^T) with `L` the global block of the lower-triangular `tril`, and each local coordinate is
 * `loc_i + (dep z)_i + exp((scaleDep z)_i) tril_ii e_i` with `z` the global deviations and `e` standard normal. Draws are
 * reparameterised, the log density is exact (the map from standard normal noise is triangular), and the entropy is closed form.
 *
 * @param D - The dimension.
 * @param isGlobal - A `[D]` vector, one for a global coordinate and zero for a local one.
 * @param loc - The location `[D]`.
 * @param tril - The lower-triangular factor `[D, D]`: the globals' block, and the local scales on its diagonal.
 * @param dep - The linear dependence of the local means on the globals `[D, D]` (rows local, columns global).
 * @param scaleDep - The linear dependence of the local log-scales on the globals `[D, D]`.
 * @returns The distribution.
 * @concept variational-inference
 * @example
 * ```ts
 * import { hierarchicalNormal } from 'omai-engine/probprog/variational/guides'
 * import { item } from 'omai-engine/tensor'
 * // One global and one local coordinate, no dependence: independent standard normals.
 * const q = hierarchicalNormal(2, [1, 0], [0, 0], [[1, 0], [0, 1]], [[0, 0], [0, 0]], [[0, 0], [0, 0]])
 * item(q.logProb([0, 0])).toFixed(6) // => '-1.837877'
 * ```
 */
export function hierarchicalNormal(
  D: number,
  isGlobalMask: TensorLike,
  location: TensorLike,
  factor: TensorLike,
  meanDependence: TensorLike,
  scaleDependence: TensorLike,
): Distribution {
  return hierarchical(
    D,
    asTensor(isGlobalMask),
    asTensor(location),
    asTensor(factor),
    asTensor(meanDependence),
    asTensor(scaleDependence),
  )
}

/** The distribution behind {@link hierarchicalNormal}, on tensors. */
function hierarchical(D: number, isGlobal: Value, loc: Value, tril: Value, dep: Value, scaleDep: Value): Distribution {
  const isLocal = sub(1, isGlobal)
  const outer = (a: Value, b: Value): Value => mul(reshape(a, [D, 1]), reshape(b, [1, D]))
  const globalBlock = mul(tril, outer(isGlobal, isGlobal))
  const readsGlobals = outer(isLocal, isGlobal)
  const meanDep = mul(dep, readsGlobals)
  const logScaleDep = mul(scaleDep, readsGlobals)
  const diag = diagonal(tril)
  // The factor of the globals with the identity on the local coordinates, so that it can be solved against.
  const solvable = add(globalBlock, mul(eye(D), isLocal))
  const act = (matrix: Value, x: Value): Value => matmul(x, transpose(matrix))
  /** The mean offset and the log-scale of the local coordinates given the global deviations `z` `[..., D]`. */
  const given = (z: Value): { readonly shift: Value; readonly logScale: Value } => ({
    shift: act(meanDep, z),
    logScale: act(logScaleDep, z),
  })
  const logDensity = (u: Value): Value => {
    const lead = u.shape.slice(0, -1)
    const centred = sub(u, loc)
    const z = mul(centred, isGlobal)
    const flat = reshape(z, [-1, D])
    const epsGlobal = reshape(transpose(solveTriangular(solvable, transpose(flat), { lower: true })), [...lead, D])
    const { shift, logScale } = given(z)
    const epsLocal = mul(div(sub(sub(centred, z), shift), mul(diag, exp(logScale))), isLocal)
    const eps = add(epsGlobal, epsLocal)
    const quad = mul(sum(mul(eps, eps), -1), -0.5)
    return sub(quad, add(sum(log(diag)), add(sum(logScale, -1), 0.5 * D * Math.log(2 * Math.PI))))
  }
  const draw = (key: Parameters<typeof normalDraws>[0], shape: readonly number[]): Value => {
    const eps = normalDraws(key, [...shape, D])
    const z = act(globalBlock, eps)
    const { shift, logScale } = given(z)
    return add(add(loc, z), mul(isLocal, add(shift, mul(mul(diag, exp(logScale)), eps))))
  }
  return defineDistribution({
    name: 'hierarchicalNormal',
    params: { loc },
    support: { kind: 'real' },
    batchShape: [],
    eventShape: [D],
    logProb: logDensity,
    rsample: draw,
    mean: () => loc,
    variance: () => unavailable('hierarchicalNormal', 'variance'),
    mode: () => loc,
    // The log-scales of the locals have mean zero (they are linear in zero-mean deviations), so the entropy is closed form.
    entropy: () => add(sum(log(diag)), 0.5 * D * (1 + Math.log(2 * Math.PI))),
  })
}

/**
 * A hierarchical Gaussian guide: the flat unconstrained latent vector is split into the global coordinates (sites outside every
 * plate) and the local ones (sites inside a plate); the globals are a full-rank Gaussian, and each local coordinate is a
 * Gaussian given them, u_i = loc_i + sum_j B_ij z_j + exp(sum_j C_ij z_j) l_i e_i, with z the globals' deviation from their
 * mean, `B` the learned linear dependence of the mean (as `autoStructured`'s `auto_dep`) and `C` the learned linear dependence
 * of the log-scale (which `autoStructured` lacks), `l_i` a positive scale and e_i standard normal. Where the spread of the
 * local effects depends on a global scale, as in a centred hierarchical model, `C` makes the guide follow the funnel that a
 * Gaussian with a constant conditional variance misses. The density is exact (the transform is triangular), the bound is a lower
 * bound, and the entropy is closed form. Parameters: `auto_loc`, `auto_scale_tril` (the factor of the globals and, on the
 * diagonal, the local scales), `auto_dep` (`B`) and `auto_scale_dep` (`C`).
 *
 * @param model - The model: at least one latent site outside every plate and one inside.
 * @param options - Initialisation and initial scale.
 * @returns The guide.
 * @throws OmaiError with code `value` for a model with no global or no local latent site, or one in a subsampled plate.
 * @concept variational-inference
 * @reference R. Ranganath, D. Tran and D. M. Blei, Hierarchical variational models (ICML 2016), arXiv:1511.02386.
 * @index function Hierarchical Gaussian guide: global latents, then local ones with mean and log-scale linear in them.
 * @example
 * ```ts
 * import { autoHierarchical, observe, plate, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const model = () => {
 *   const mu = sample('mu', normal(0, 2))
 *   plate('j', 3, () => { const th = sample('theta', normal(mu, 1)); observe('y', normal(th, 1), [0.1, 0.4, -0.2]) })
 * }
 * traceOf(seed(autoHierarchical(model), key(0)), undefined).sites.get('auto_scale_dep')?.value.shape // => [4, 4]
 * ```
 */
export function autoHierarchical<D = void>(model: Model<D>, options: AutoGuideOptions = {}): AutoGuide<D> {
  const s0 = options.initScale ?? 0.1
  const sitesOf = cachedGuideSites(model)
  return jointGuide(
    model,
    'autoHierarchical',
    {
      params: 'structured',
      latent: (D, sites, init) => {
        const isGlobal = globalMask(sites)
        const globals = sites.filter((s) => s.plates.length === 0).length
        if (globals === 0 || globals === sites.length)
          throw new OmaiError(
            'value',
            'autoHierarchical: the model needs a latent site outside every plate and one inside a plate',
          )
        return hierarchical(
          D,
          isGlobal,
          param('auto_loc', init),
          param('auto_scale_tril', mul(eye(D), s0), { support: { kind: 'lowerCholesky' } as Support }),
          param('auto_dep', zeros([D, D])),
          param('auto_scale_dep', zeros([D, D])),
        )
      },
      fitted: (params, D, data) => {
        const sites = sitesOf(data as D)
        return hierarchical(
          D,
          globalMask(sites),
          asValue(params['auto_loc'], 'auto_loc'),
          asValue(params['auto_scale_tril'], 'auto_scale_tril'),
          asValue(params['auto_dep'], 'auto_dep'),
          asValue(params['auto_scale_dep'], 'auto_scale_dep'),
        )
      },
      centre: (params) => asValue(params['auto_loc'], 'auto_loc'),
    },
    options,
  )
}
