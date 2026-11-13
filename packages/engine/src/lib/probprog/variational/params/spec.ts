/**
 * The declaration of a guide's parameters. A guide has one family of parameters per site (a normal per site, a point mass, a
 * full-rank or low-rank normal over the flat latent vector, a structured, flow or mixture guide, an encoder, a free parameter),
 * and a family is a typed record of named tensors with the site, its support and its shape. The `GuideSpec` says once, for one
 * guide on one model, which sites there are, under which keys their tensors sit in the string-keyed record that the guide's
 * programs and the tape use, on which support and with which shape. A spec is built from the initial values of a guide's `param`
 * sites (and from the guide's own sites where it has them) and checks them as it is built; every later conversion, bind and
 * constraint reads it.
 */

import { OmaiError } from '../../../base/index.ts'
import { bijectors, type Support } from '../../../dists/index.ts'
import { asTensor, primalOf, type Tensor, type TensorLike } from '../../../tensor/index.ts'

/** The families of parameters a guide produces: one per kind of guide the registry has, and `free` for any other parameter. */
export type GuideParamsKind =
  | 'meanField'
  | 'delta'
  | 'fullRank'
  | 'lowRank'
  | 'laplace'
  | 'structured'
  | 'flow'
  | 'mixture'
  | 'encoder'
  | 'discrete'
  | 'count'
  | 'free'

/** Every kind, in a fixed order (for tables and tests). */
export const guideParamsKinds: readonly GuideParamsKind[] = [
  'meanField',
  'delta',
  'fullRank',
  'lowRank',
  'laplace',
  'structured',
  'flow',
  'mixture',
  'encoder',
  'discrete',
  'count',
  'free',
]

/**
 * Where a set of parameter values stands. `constrained`: the values as the guide's program reads them, each inside its own
 * support (a scale is positive). `unconstrained`: the same values mapped through the inverse of the bijector of their support,
 * which is where an optimiser moves them. `gradient`: a gradient or an update, shaped like the unconstrained values.
 */
export type Phase = 'constrained' | 'unconstrained' | 'gradient'

declare const phaseOf: unique symbol

/**
 * A value tagged with the phase it stands in. The tag exists only in the type (no property is ever set), so it costs nothing at
 * run time: a `Constrained<Tensor>` is not accepted where an `Unconstrained<Tensor>` is wanted, nor the reverse, and a plain
 * tensor is accepted by neither until {@link asConstrained} or {@link asUnconstrained} says which it is.
 */
export type Phased<P extends Phase, T> = T & { readonly [phaseOf]: P }

/** A tensor of a guide parameter on the constrained scale (see {@link Phase}). */
export type Constrained<T = Tensor> = Phased<'constrained', T>

/** A tensor of a guide parameter on the unconstrained scale (see {@link Phase}). */
export type Unconstrained<T = Tensor> = Phased<'unconstrained', T>

/** A tensor that holds a gradient or an update, shaped like the unconstrained parameter. */
export type Gradient<T = Tensor> = Phased<'gradient', T>

/** The tensor type of a phase. */
export type Leaf<P extends Phase> = Phased<P, Tensor>

/**
 * Say that a tensor is constrained: the one place that does, for a value that comes from a guide program or a posterior.
 *
 * @param value - A tensor.
 * @returns The same tensor, typed as constrained.
 * @example
 * ```ts
 * import { asConstrained } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * asConstrained(tensor([1, 2])).shape // => [2]
 * ```
 */
export function asConstrained<T extends Tensor>(value: T): Constrained<T> {
  return value as Constrained<T>
}

/**
 * Say that a tensor is unconstrained: the one place that does, for a value that is what an optimiser holds.
 *
 * @param value - A tensor.
 * @returns The same tensor, typed as unconstrained.
 * @example
 * ```ts
 * import { asUnconstrained } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * asUnconstrained(tensor([1, 2])).shape // => [2]
 * ```
 */
export function asUnconstrained<T extends Tensor>(value: T): Unconstrained<T> {
  return value as Unconstrained<T>
}

/** What every typed site record has: the site, its support and the shape of its location. */
interface SiteBase {
  /** The model site the parameters belong to (`_auto_latent` for the flat latent of a joint guide; a free parameter's own name). */
  readonly site: string
  /**
   * The support of the site, where the guide declares its sites or the parameter is a point mass (what its value lies in);
   * `real` for the flat latent of a joint guide and for a normal whose site the guide does not declare.
   */
  readonly support: Support
  /** The shape of the site's location on the constrained scale, declared once (the flat latent's is `[D]`). */
  readonly shape: readonly number[]
}

/** A normal per site on its unconstrained scale: `loc` and `scale` have the site's unconstrained shape. */
export interface MeanFieldParams<L> extends SiteBase {
  readonly family: 'meanField'
  readonly loc: L
  readonly scale: L
}

/** A point mass at a constrained value of the site. */
export interface DeltaParams<L> extends SiteBase {
  readonly family: 'delta'
  readonly loc: L
}

/** A full-rank normal over the flat unconstrained latent: `loc` `[D]` and the lower-triangular `scaleTril` `[D, D]`. */
export interface FullRankParams<L> extends SiteBase {
  readonly family: 'fullRank'
  readonly loc: L
  readonly scaleTril: L
}

/** A normal with a low-rank plus diagonal covariance: `loc` `[D]`, `covFactor` `[D, rank]` and `scale` `[D]`. */
export interface LowRankParams<L> extends SiteBase {
  readonly family: 'lowRank'
  readonly loc: L
  readonly covFactor: L
  readonly scale: L
}

/** The point of a Laplace guide on the flat unconstrained latent: `loc` `[D]`. */
export interface LaplaceParams<L> extends SiteBase {
  readonly family: 'laplace'
  readonly loc: L
}

/** A structured normal over the flat latent: `loc` `[D]`, the block dependencies `dep` and the factor `scaleTril`, both `[D, D]`. */
export interface StructuredParams<L> extends SiteBase {
  readonly family: 'structured'
  readonly loc: L
  readonly dep: L
  readonly scaleTril: L
}

/**
 * A standard normal pushed through flow layers and an affine map: `loc` and `scale` of the affine map `[D]`, and the layers'
 * tensors by their key in the record (`auto_iaf_0_w1`, `auto_flow_1_u`); there are none for a one-dimensional latent.
 */
export interface FlowParams<L> extends SiteBase {
  readonly family: 'flow'
  readonly loc: L
  readonly scale: L
  readonly layers: Readonly<Record<string, L>>
}

/** A mixture of diagonal normals: the component `logits` `[K]` and the component `locs` and `scales`, `[K, D]`. */
export interface MixtureParams<L> extends SiteBase {
  readonly family: 'mixture'
  readonly logits: L
  readonly locs: L
  readonly scales: L
}

/** The weights of the encoder network of a site, in the order of its parameter tree's leaves. */
export interface EncoderParams<L> extends SiteBase {
  readonly family: 'encoder'
  readonly weights: readonly L[]
}

/** The logits of a discrete site: a Bernoulli's (`[...batch]`) or a categorical's (`[...batch, states]`). */
export interface DiscreteParams<L> extends SiteBase {
  readonly family: 'discrete'
  readonly logits: L
}

/** The rate of a count site (a Poisson), positive. */
export interface CountParams<L> extends SiteBase {
  readonly family: 'count'
  readonly rate: L
}

/** A parameter of a guide written by hand (or of the model) that belongs to no family: one tensor under its own name. */
export interface FreeParams<L> extends SiteBase {
  readonly family: 'free'
  readonly value: L
}

/**
 * The parameters of one site of a guide: a union discriminated by `family`, each member a record of named tensors with the
 * site, its support and its shape. `L` is the tensor type, one of {@link Leaf}.
 *
 * @index structure The typed parameters of one guide site, one record per guide family.
 */
export type SiteParams<L = Tensor> =
  | MeanFieldParams<L>
  | DeltaParams<L>
  | FullRankParams<L>
  | LowRankParams<L>
  | LaplaceParams<L>
  | StructuredParams<L>
  | FlowParams<L>
  | MixtureParams<L>
  | EncoderParams<L>
  | DiscreteParams<L>
  | CountParams<L>
  | FreeParams<L>

/** One parameter tensor of the spec: its key in the string-keyed record, its name in the family's record, its support and shapes. */
export interface FieldSpec {
  /** The name in the string-keyed record (`x_auto_scale`): what the guide's programs and the tape call it. */
  readonly key: string
  /** The name in the family's record: `loc`, `scale`, a flow layer's key, an encoder weight's index. */
  readonly name: string
  /** The support of the parameter, as its `param` site recorded it (`positive` for a scale). */
  readonly support: Support
  /** The bijector of that support. */
  readonly bijector: bijectors.Bijector
  /** The shape on the constrained scale. */
  readonly shape: readonly number[]
  /** The shape on the unconstrained scale (what an optimiser holds). */
  readonly unconstrainedShape: readonly number[]
}

/** The declaration of the parameters of one site: the family, the site, its support and shape, and the fields in record order. */
export interface SiteSpec {
  readonly family: GuideParamsKind
  readonly site: string
  readonly support: Support
  readonly shape: readonly number[]
  readonly fields: readonly FieldSpec[]
}

/**
 * What a guide's parameters are, declared once: the typed sites, and the string-keyed record they correspond to.
 *
 * @index structure The declaration of a guide's parameters: families, sites, supports, shapes and record keys.
 */
export interface GuideSpec {
  readonly sites: readonly SiteSpec[]
  /** The keys of the string-keyed record in the order the guide's programs created them (the order of the tape). */
  readonly keys: readonly string[]
  /** Where each key's tensor is among the fields of the sites taken one after the other. */
  readonly slotOf: ReadonlyMap<string, number>
  /** The bijector of each key's support. */
  readonly bijectorOf: ReadonlyMap<string, bijectors.Bijector>
}

/** What a guide declares of one latent site it covers: a {@link GuideSite} of the guides folder has all of it. */
export interface SiteDeclaration {
  readonly name: string
  /** The support of the site. */
  readonly support: Support
  /** The constrained shape of the site (plates at full size). */
  readonly shape: readonly number[]
  /** The shape on the unconstrained scale. */
  readonly unconstrainedShape: readonly number[]
  /** The number of unconstrained values (the site's part of the flat latent vector of a joint guide). */
  readonly size: number
  /**
   * Whether one of the site's plates is subsampled. The parameters of such a site are the size of the minibatch the run started
   * with, not of the plate, so the shapes the site declares at full size are not checked against them.
   */
  readonly subsampled?: boolean
}

/** What a guide is told of itself when its spec is built: the kind it declares and, for an automatic guide, its sites. */
export interface SpecContext {
  /**
   * The kind the guide declares (the `params` of its registry entry): its parameters may make that family and free parameters
   * beside it, and no other family. A guide of kind `encoder` may have mean-field sites for the latents it does not encode.
   */
  readonly kind?: GuideParamsKind
  /** The guide's sites (`guide.sites(data)`), against which the shapes of its parameters are checked. */
  readonly sites?: readonly SiteDeclaration[]
}

/** The name of the flat latent site of a joint guide. */
export const JOINT_SITE = '_auto_latent'

const REAL: Support = { kind: 'real' }

interface Entry {
  readonly value: Tensor
  readonly support: Support
}

/** The tensors of one site's parameters, by their name in the family's record and their key in the string-keyed record. */
interface Group {
  readonly family: GuideParamsKind
  readonly site: string
  readonly parts: readonly (readonly [name: string, key: string])[]
}

const FLOW_KEY = /^auto_(iaf|flow)_\d+_.+$/

/** Group the keys of the record into sites by the naming convention of the library's guides; what fits none is free. */
function groupKeys(entries: ReadonlyMap<string, Entry>, kind: GuideParamsKind | undefined): Group[] {
  const keys = [...entries.keys()]
  const at = new Map(keys.map((k, i) => [k, i]))
  const used = new Set<string>()
  const found: { readonly first: number; readonly group: Group }[] = []
  const add = (group: Group): void => {
    for (const [, key] of group.parts) used.add(key)
    found.push({ first: Math.min(...group.parts.map(([, key]) => at.get(key) as number)), group })
  }
  const kindOf = (key: string): string | undefined => entries.get(key)?.support.kind
  const free = kind === 'free'
  if (!free) {
    for (const key of keys) {
      const m = /^(.+)_auto_loc$/.exec(key)
      if (m === null || used.has(key)) continue
      const site = m[1] as string
      const scale = `${site}_auto_scale`
      if (!entries.has(scale)) add({ family: 'delta', site, parts: [['loc', key]] })
      else if (kindOf(scale) === 'positive' && kindOf(key) === 'real' && !used.has(scale))
        add({
          family: 'meanField',
          site,
          parts: [
            ['loc', key],
            ['scale', scale],
          ],
        })
    }
    const encoded = new Set<string>()
    for (const key of keys) {
      const m = /^(.+)_enc_(\d+)$/.exec(key)
      if (m === null || encoded.has(m[1] as string)) continue
      const site = m[1] as string
      encoded.add(site)
      const mine = keys
        .flatMap((k) => {
          const e = /^(.+)_enc_(\d+)$/.exec(k)
          return e !== null && e[1] === site ? [{ k, i: Number(e[2]) }] : []
        })
        .sort((a, b) => a.i - b.i)
      add({ family: 'encoder', site, parts: mine.map((e, n) => [String(n), e.k] as const) })
    }
    for (const key of keys) {
      const logits = /^(.+)_auto_logits$/.exec(key)
      if (logits !== null && !used.has(key))
        add({ family: 'discrete', site: logits[1] as string, parts: [['logits', key]] })
      const rate = /^(.+)_auto_rate$/.exec(key)
      if (rate !== null && !used.has(key) && kindOf(key) === 'positive')
        add({ family: 'count', site: rate[1] as string, parts: [['rate', key]] })
    }
    const has = (k: string): boolean => entries.has(k) && !used.has(k)
    const parts = (names: readonly (readonly [string, string])[]): Group['parts'] => names
    if (has('auto_logits') && has('auto_locs') && kindOf('auto_scales') === 'positive')
      add({
        family: 'mixture',
        site: JOINT_SITE,
        parts: parts([
          ['logits', 'auto_logits'],
          ['locs', 'auto_locs'],
          ['scales', 'auto_scales'],
        ]),
      })
    else if (has('auto_loc')) {
      const tril = has('auto_scale_tril') && kindOf('auto_scale_tril') === 'lowerCholesky'
      const scale = has('auto_scale') && kindOf('auto_scale') === 'positive'
      if (tril && has('auto_dep'))
        add({
          family: 'structured',
          site: JOINT_SITE,
          parts: parts([
            ['loc', 'auto_loc'],
            ['dep', 'auto_dep'],
            ['scaleTril', 'auto_scale_tril'],
          ]),
        })
      else if (scale && has('auto_cov_factor'))
        add({
          family: 'lowRank',
          site: JOINT_SITE,
          parts: parts([
            ['loc', 'auto_loc'],
            ['covFactor', 'auto_cov_factor'],
            ['scale', 'auto_scale'],
          ]),
        })
      else if (scale)
        add({
          family: 'flow',
          site: JOINT_SITE,
          parts: [
            ['loc', 'auto_loc'],
            ['scale', 'auto_scale'],
            ...keys.filter((k) => FLOW_KEY.test(k) && !used.has(k)).map((k) => [k, k] as const),
          ],
        })
      else if (tril)
        add({
          family: 'fullRank',
          site: JOINT_SITE,
          parts: parts([
            ['loc', 'auto_loc'],
            ['scaleTril', 'auto_scale_tril'],
          ]),
        })
      else add({ family: 'laplace', site: JOINT_SITE, parts: parts([['loc', 'auto_loc']]) })
    }
  }
  for (const key of keys) if (!used.has(key)) add({ family: 'free', site: key, parts: [['value', key]] })
  return found.sort((a, b) => a.first - b.first).map((f) => f.group)
}

const show = (shape: readonly number[]): string => `[${shape.join(', ')}]`
const same = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((n, i) => n === b[i])

/** The check of one tensor's shape against what its family and site declare, with the site and the field named. */
function expect(site: string, field: string, got: readonly number[], want: readonly number[], why: string): void {
  if (!same(got, want))
    throw new OmaiError(
      'shape',
      `guide parameters: site ${site}: ${field} has shape ${show(got)}, expected ${show(want)} (${why})`,
    )
}

/** Check the shapes of a group against its family (the relations between the tensors) and, where known, the guide's sites. */
function checkGroup(
  g: Group,
  entries: ReadonlyMap<string, Entry>,
  declared: SiteDeclaration | undefined,
  total: number | undefined,
): void {
  const shapeOf = (name: string): readonly number[] =>
    (entries.get(g.parts.find(([n]) => n === name)?.[1] as string) as Entry).value.shape
  const flat = (name: string): number => {
    const s = shapeOf(name)
    if (s.length !== 1)
      throw new OmaiError('shape', `guide parameters: site ${g.site}: ${name} has shape ${show(s)}, expected a vector`)
    return s[0] as number
  }
  const jointSize = (): number => {
    const D = flat('loc')
    if (total !== undefined)
      expect(g.site, 'loc', [D], [total], 'the sites of the guide have that many unconstrained values')
    return D
  }
  switch (g.family) {
    case 'meanField':
      expect(g.site, 'scale', shapeOf('scale'), shapeOf('loc'), 'the shape of loc')
      if (declared !== undefined && declared.subsampled !== true)
        expect(g.site, 'loc', shapeOf('loc'), declared.unconstrainedShape, 'the unconstrained shape of the site')
      break
    case 'delta':
      if (declared !== undefined && declared.subsampled !== true)
        expect(g.site, 'loc', shapeOf('loc'), declared.shape, 'the shape of the site')
      break
    case 'fullRank':
    case 'structured': {
      const D = jointSize()
      for (const [name] of g.parts) if (name !== 'loc') expect(g.site, name, shapeOf(name), [D, D], 'D by D')
      break
    }
    case 'lowRank': {
      const D = jointSize()
      expect(g.site, 'scale', shapeOf('scale'), [D], 'the latent dimension')
      const w = shapeOf('covFactor')
      if (w.length !== 2 || w[0] !== D)
        throw new OmaiError(
          'shape',
          `guide parameters: site ${g.site}: covFactor has shape ${show(w)}, expected [${D}, rank]`,
        )
      break
    }
    case 'laplace':
      jointSize()
      break
    case 'flow': {
      const D = jointSize()
      expect(g.site, 'scale', shapeOf('scale'), [D], 'the latent dimension')
      break
    }
    case 'mixture': {
      const locs = shapeOf('locs')
      const K = shapeOf('logits')
      if (K.length !== 1 || locs.length !== 2 || locs[0] !== K[0])
        throw new OmaiError(
          'shape',
          `guide parameters: site ${g.site}: locs has shape ${show(locs)} and logits ${show(K)}, expected [K, D] and [K]`,
        )
      expect(g.site, 'scales', shapeOf('scales'), locs, 'the shape of locs')
      if (total !== undefined)
        expect(g.site, 'locs', [locs[1] ?? 0], [total], 'the sites of the guide have that many unconstrained values')
      break
    }
    default:
      break
  }
}

/** The support and location shape of a group's site record, declared once. */
function siteOf(
  g: Group,
  entries: ReadonlyMap<string, Entry>,
  declared: SiteDeclaration | undefined,
): { support: Support; shape: readonly number[] } {
  const first = entries.get(g.parts[0]?.[1] as string) as Entry
  switch (g.family) {
    case 'meanField':
      return { support: declared?.support ?? REAL, shape: first.value.shape }
    case 'delta':
      return { support: first.support, shape: first.value.shape }
    case 'encoder':
      return { support: declared?.support ?? REAL, shape: declared?.shape ?? [] }
    case 'free':
      return { support: first.support, shape: first.value.shape }
    case 'mixture': {
      const locs = (entries.get(g.parts.find(([n]) => n === 'locs')?.[1] as string) as Entry).value.shape
      return { support: REAL, shape: locs.slice(1) }
    }
    default:
      return { support: REAL, shape: first.value.shape }
  }
}

/**
 * The spec of a guide's parameters from the initial values of its `param` sites. The keys are grouped into sites by the naming
 * convention of the library's guides (`<site>_auto_loc` with `<site>_auto_scale` is a mean-field site, `auto_loc` with
 * `auto_scale_tril` a full-rank guide, `<site>_enc_<i>` an encoder, and so on), and a key that fits none is a free parameter. Each
 * tensor is checked as it is read: it is floating-point, its shape agrees with the family's (the scale with the location, a
 * Cholesky factor with the latent dimension) and, for an automatic guide, with the site the guide declares. A wrong shape is an
 * `OmaiError` with code `shape` that names the site, not an error inside an operation at the first step.
 *
 * @param values - The initial values by name, on the constrained scale (`initialParams(...).values`).
 * @param supports - The support of each (`initialParams(...).supports`; `real` where missing).
 * @param context - The kind the guide declares and its sites, if it has them.
 * @returns The spec.
 * @throws OmaiError with code `shape` for a tensor that is not floating-point or whose shape disagrees with its family or its
 *   site, and with code `value` when the parameters do not make the kind the guide declares.
 * @concept variational-inference
 * @index function The spec of a guide's parameters, built and checked from the values of its param sites.
 * @example
 * ```ts
 * import { guideSpec } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * const spec = guideSpec({ x_auto_loc: tensor(0), x_auto_scale: tensor(1) }, { x_auto_scale: { kind: 'positive' } })
 * spec.sites.map((s) => [s.family, s.site]) // => [['meanField', 'x']]
 * ```
 */
export function guideSpec(
  values: Readonly<Record<string, TensorLike>>,
  supports: Readonly<Record<string, Support>>,
  context: SpecContext = {},
): GuideSpec {
  const entries = new Map<string, Entry>()
  for (const [key, v] of Object.entries(values))
    entries.set(key, { value: primalOf(asTensor(v)), support: supports[key] ?? REAL })
  const groups = groupKeys(entries, context.kind)
  const declares = context.kind
  if (declares !== undefined && declares !== 'free') {
    const allowed = new Set<GuideParamsKind>(
      declares === 'encoder'
        ? ['encoder', 'meanField', 'free']
        : declares === 'discrete'
          ? ['discrete', 'count', 'meanField', 'free']
          : [declares, 'free'],
    )
    const stray = groups.filter((g) => !allowed.has(g.family))
    if (stray.length > 0)
      throw new OmaiError(
        'value',
        `guide parameters: the guide declares ${declares} parameters but its parameters are ${[...new Set(groups.map((g) => g.family))].join(', ')}`,
      )
  }
  const declared = new Map((context.sites ?? []).map((s) => [s.name, s]))
  const total = context.sites === undefined ? undefined : context.sites.reduce((a, s) => a + s.size, 0)
  const sites: SiteSpec[] = groups.map((g) => {
    const site = declared.get(g.site)
    for (const [name, key] of g.parts) {
      const e = entries.get(key) as Entry
      if (e.value.dtype !== 'float64' && e.value.dtype !== 'float32')
        throw new OmaiError(
          'shape',
          `guide parameters: site ${g.site}: ${name} has dtype ${e.value.dtype}, a parameter is a floating-point tensor`,
        )
    }
    checkGroup(g, entries, site, total)
    const where = siteOf(g, entries, site)
    const fields: FieldSpec[] = g.parts.map(([name, key]) => {
      const e = entries.get(key) as Entry
      const bijector = bijectors.bijectorForSupport(e.support)
      return {
        key,
        name,
        support: e.support,
        bijector,
        shape: [...e.value.shape],
        unconstrainedShape: [...primalOf(bijector.inverse(e.value)).shape],
      }
    })
    return { family: g.family, site: g.site, support: where.support, shape: [...where.shape], fields }
  })
  const slotOf = new Map<string, number>()
  const bijectorOf = new Map<string, bijectors.Bijector>()
  for (const s of sites)
    for (const f of s.fields) {
      slotOf.set(f.key, slotOf.size)
      bijectorOf.set(f.key, f.bijector)
    }
  return { sites, keys: [...entries.keys()], slotOf, bijectorOf }
}
