/**
 * `GuideParams`, the typed value that holds a guide's parameters: per site a record of named tensors (`loc`, `scale`, flow
 * layers, encoder weights) of one family, bound to the `GuideSpec` that declares them. Building one checks every tensor against
 * the spec (floating-point, the shape the spec says for its phase) and names the site and the field that is wrong; the
 * conversions to and from the string-keyed record (`toRecord`, `fromRecord`) keep every public API, tape path and stored state
 * in the form it always had, and `constrain` and `unconstrain` move a whole value between the two scales of its support, so that
 * a constrained set cannot be given where an unconstrained one is wanted.
 */

import { OmaiError } from '../../../base/index.ts'
import { asTensor, isTraced, primalOf, type Tensor, type TensorLike, type Value } from '../../../tensor/index.ts'
import type { FieldSpec, GuideParamsKind, GuideSpec, Leaf, Phase, SiteParams, SiteSpec } from './spec.ts'

/**
 * A guide's parameters on one scale: the spec that declares them, the typed record of each site, and `phase`, which says whether
 * they are `constrained` (as the guide's program reads them), `unconstrained` (where an optimiser moves them) or a `gradient`.
 * Immutable; the leaves are concrete tensors.
 *
 * @index structure A guide's parameters as typed per-site records bound to a spec, constrained or unconstrained.
 */
export interface GuideParams<P extends Phase = Phase> {
  readonly phase: P
  readonly spec: GuideSpec
  /** One typed record per site, in the order of the spec. */
  readonly sites: readonly SiteParams<Leaf<P>>[]
  /** The tensors in the order of the spec's fields (the sites' fields one after the other): the flat view `toRecord` reads. */
  readonly tensors: readonly Leaf<P>[]
  /** The keys in the order of the record this value was built from, which `toRecord` gives them in. */
  readonly keys: readonly string[]
}

const show = (shape: readonly number[]): string => `[${shape.join(', ')}]`
const same = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((n, i) => n === b[i])

/** The shape a field has in a phase. */
const shapeIn = (phase: Phase, f: FieldSpec): readonly number[] =>
  phase === 'constrained' ? f.shape : f.unconstrainedShape

/** The typed record of a site from its tensors, in the order of its spec's fields. */
function recordOf<L>(s: SiteSpec, at: (i: number) => L): SiteParams<L> {
  const base = { site: s.site, support: s.support, shape: s.shape }
  const f = (name: string): L => at(s.fields.findIndex((x) => x.name === name))
  switch (s.family) {
    case 'meanField':
      return { ...base, family: 'meanField', loc: f('loc'), scale: f('scale') }
    case 'delta':
      return { ...base, family: 'delta', loc: f('loc') }
    case 'fullRank':
      return { ...base, family: 'fullRank', loc: f('loc'), scaleTril: f('scaleTril') }
    case 'lowRank':
      return { ...base, family: 'lowRank', loc: f('loc'), covFactor: f('covFactor'), scale: f('scale') }
    case 'laplace':
      return { ...base, family: 'laplace', loc: f('loc') }
    case 'structured':
      return { ...base, family: 'structured', loc: f('loc'), dep: f('dep'), scaleTril: f('scaleTril') }
    case 'flow': {
      const layers: Record<string, L> = {}
      s.fields.forEach((x, i) => {
        if (x.name !== 'loc' && x.name !== 'scale') layers[x.name] = at(i)
      })
      return { ...base, family: 'flow', loc: f('loc'), scale: f('scale'), layers }
    }
    case 'mixture':
      return { ...base, family: 'mixture', logits: f('logits'), locs: f('locs'), scales: f('scales') }
    case 'encoder':
      return { ...base, family: 'encoder', weights: s.fields.map((_, i) => at(i)) }
    case 'discrete':
      return { ...base, family: 'discrete', logits: f('logits') }
    case 'count':
      return { ...base, family: 'count', rate: f('rate') }
    case 'free':
      return { ...base, family: 'free', value: at(0) }
  }
}

/** The tensors of a typed site record in the order of its spec's fields. */
function tensorsOf<L>(site: SiteParams<L>, s: SiteSpec): L[] {
  const out: L[] = []
  for (const x of s.fields) {
    switch (site.family) {
      case 'meanField':
        out.push(x.name === 'loc' ? site.loc : site.scale)
        break
      case 'delta':
      case 'laplace':
        out.push(site.loc)
        break
      case 'fullRank':
        out.push(x.name === 'loc' ? site.loc : site.scaleTril)
        break
      case 'lowRank':
        out.push(x.name === 'loc' ? site.loc : x.name === 'covFactor' ? site.covFactor : site.scale)
        break
      case 'structured':
        out.push(x.name === 'loc' ? site.loc : x.name === 'dep' ? site.dep : site.scaleTril)
        break
      case 'flow':
        out.push(x.name === 'loc' ? site.loc : x.name === 'scale' ? site.scale : (site.layers[x.name] as L))
        break
      case 'mixture':
        out.push(x.name === 'logits' ? site.logits : x.name === 'locs' ? site.locs : site.scales)
        break
      case 'encoder':
        out.push(site.weights[Number(x.name)] as L)
        break
      case 'discrete':
        out.push(site.logits)
        break
      case 'count':
        out.push(site.rate)
        break
      case 'free':
        out.push(site.value)
        break
    }
  }
  return out
}

/** The flat positions of the first field of each site: where a site's tensors start in `tensors`. */
function offsets(spec: GuideSpec): number[] {
  const out: number[] = []
  let at = 0
  for (const s of spec.sites) {
    out.push(at)
    at += s.fields.length
  }
  return out
}

/** Check one tensor against the spec's field in a phase and name the site and field when it does not fit. */
function checkLeaf(phase: Phase, site: SiteSpec, f: FieldSpec, v: Tensor): void {
  if (v.dtype !== 'float64' && v.dtype !== 'float32')
    throw new OmaiError(
      'shape',
      `guide parameters: site ${site.site}: ${f.name} (${f.key}) has dtype ${v.dtype}, a parameter is a floating-point tensor`,
    )
  const want = shapeIn(phase, f)
  if (!same(v.shape, want))
    throw new OmaiError(
      'shape',
      `guide parameters: site ${site.site}: ${f.name} (${f.key}) has shape ${show(v.shape)} on the ${phase} scale, expected ${show(want)}`,
    )
}

/** Assemble a value from flat tensors, already checked. */
function assemble<P extends Phase>(
  phase: P,
  spec: GuideSpec,
  tensors: readonly Leaf<P>[],
  keys: readonly string[],
): GuideParams<P> {
  const start = offsets(spec)
  const sites = spec.sites.map((s, i) => recordOf<Leaf<P>>(s, (k) => tensors[(start[i] as number) + k] as Leaf<P>))
  return { phase, spec, sites, tensors, keys }
}

/**
 * Build a guide's parameters from the string-keyed record, on the scale `phase` says they are on: every key of the spec must be
 * there, and every tensor must be floating-point with the shape the spec declares for that scale. A record may hold more keys
 * than the spec (they are ignored).
 *
 * @param phase - The scale the values are on.
 * @param spec - The guide's spec.
 * @param record - The values by their key (`x_auto_loc`).
 * @returns The typed value.
 * @throws OmaiError with code `value` for a missing key or a traced value, and with code `shape` for a tensor of the wrong dtype
 *   or shape, naming the site and the field.
 * @concept variational-inference
 * @index function Bind a string-keyed record of guide parameters to its spec, checked, as a typed value.
 * @example
 * ```ts
 * import { fromRecord, guideSpec } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * const spec = guideSpec({ x_auto_loc: tensor([0, 0]), x_auto_scale: tensor([1, 1]) }, { x_auto_scale: { kind: 'positive' } })
 * const p = fromRecord('constrained', spec, { x_auto_loc: tensor([1, 2]), x_auto_scale: tensor([1, 1]) })
 * p.sites[0]?.family // => 'meanField'
 * ```
 */
export function fromRecord<P extends Phase>(
  phase: P,
  spec: GuideSpec,
  record: Readonly<Record<string, TensorLike | Value>>,
): GuideParams<P> {
  const tensors: Leaf<P>[] = []
  for (const s of spec.sites) {
    for (const f of s.fields) {
      const raw = record[f.key]
      if (raw === undefined)
        throw new OmaiError('value', `guide parameters: site ${s.site}: no value for ${f.name} (${f.key})`)
      const v = asTensor(raw)
      if (isTraced(v))
        throw new OmaiError(
          'value',
          `guide parameters: site ${s.site}: ${f.name} (${f.key}) is a traced value; a GuideParams holds concrete tensors`,
        )
      checkLeaf(phase, s, f, v)
      tensors.push(v as Leaf<P>)
    }
  }
  return assemble(
    phase,
    spec,
    tensors,
    Object.keys(record).filter((k) => spec.slotOf.has(k)),
  )
}

/**
 * The string-keyed record of a guide's parameters, in the order of the record the value was built from (the guide's programs
 * created them in the spec's order): the form the programs, the tape, the posterior builders and every stored state use.
 *
 * @param params - The typed value.
 * @returns The record.
 * @concept variational-inference
 * @index function The string-keyed record of a typed guide-parameter value, as the tape uses it.
 * @example
 * ```ts
 * import { fromRecord, guideSpec, toRecord } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * const record = { m_auto_loc: tensor(0.5), m_auto_scale: tensor(2) }
 * const spec = guideSpec(record, { m_auto_scale: { kind: 'positive' } })
 * Object.keys(toRecord(fromRecord('constrained', spec, record))) // => ['m_auto_loc', 'm_auto_scale']
 * ```
 */
export function toRecord<P extends Phase>(params: GuideParams<P>): Record<string, Leaf<P>> {
  const out: Record<string, Leaf<P>> = {}
  for (const k of params.keys) out[k] = params.tensors[params.spec.slotOf.get(k) as number] as Leaf<P>
  return out
}

/**
 * Rebuild a value from typed site records of the same families and sites as its spec: what a step that works on `loc` and
 * `scale` by name returns. Every tensor is checked as in {@link fromRecord}.
 *
 * @param phase - The scale of the new values.
 * @param spec - The spec.
 * @param sites - One record per site of the spec, in its order.
 * @returns The typed value.
 * @throws OmaiError with code `value` when a record is not the family or site the spec declares there, and with code `shape` as
 *   {@link fromRecord}.
 */
export function fromSites<P extends Phase>(
  phase: P,
  spec: GuideSpec,
  sites: readonly SiteParams<Leaf<P>>[],
): GuideParams<P> {
  if (sites.length !== spec.sites.length)
    throw new OmaiError(
      'value',
      `guide parameters: ${sites.length} site records for a spec of ${spec.sites.length} sites`,
    )
  const tensors: Leaf<P>[] = []
  spec.sites.forEach((s, i) => {
    const site = sites[i] as SiteParams<Leaf<P>>
    if (site.family !== s.family || site.site !== s.site)
      throw new OmaiError(
        'value',
        `guide parameters: expected the ${s.family} record of ${s.site}, got the ${site.family} record of ${site.site}`,
      )
    for (const [k, v] of tensorsOf(site, s).entries()) {
      if (v === undefined)
        throw new OmaiError(
          'value',
          `guide parameters: site ${s.site}: no value for ${(s.fields[k] as FieldSpec).name}`,
        )
      checkLeaf(phase, s, s.fields[k] as FieldSpec, v)
      tensors.push(v)
    }
  })
  return assemble(phase, spec, tensors, spec.keys)
}

/**
 * The records of one family in a value, typed: the mean-field sites of a guide, say, without reading a key.
 *
 * @param params - The value.
 * @param family - The family.
 * @returns The records of that family, in the spec's order.
 * @example
 * ```ts
 * import { fromRecord, guideSpec, sitesOf } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * const record = { m_auto_loc: tensor(0.5), m_auto_scale: tensor(2), b: tensor(1) }
 * const params = fromRecord('constrained', guideSpec(record, { m_auto_scale: { kind: 'positive' } }), record)
 * sitesOf(params, 'meanField').map((s) => s.site) // => ['m']
 * ```
 */
export function sitesOf<P extends Phase, F extends GuideParamsKind>(
  params: GuideParams<P>,
  family: F,
): Extract<SiteParams<Leaf<P>>, { readonly family: F }>[] {
  return params.sites.filter((s): s is Extract<SiteParams<Leaf<P>>, { readonly family: F }> => s.family === family)
}

/**
 * The key of each of a site's tensors in the string-keyed record, by the name it has in the site's record: where a step that
 * must hand the estimators a record by name finds `loc` and `scaleTril` without writing the names of the guide out.
 *
 * @param spec - The guide's spec.
 * @param site - The site (`_auto_latent` for a joint guide).
 * @returns The keys by field name.
 * @throws OmaiError with code `value` for a site the spec does not have.
 * @example
 * ```ts
 * import { fieldKeys, guideSpec } from 'omai-engine/probprog/variational/params'
 * import { tensor } from 'omai-engine/tensor'
 * const spec = guideSpec({ m_auto_loc: tensor(0), m_auto_scale: tensor(1) }, { m_auto_scale: { kind: 'positive' } })
 * fieldKeys(spec, 'm') // => { loc: 'm_auto_loc', scale: 'm_auto_scale' }
 * ```
 */
export function fieldKeys(spec: GuideSpec, site: string): Readonly<Record<string, string>> {
  const s = spec.sites.find((x) => x.site === site)
  if (s === undefined)
    throw new OmaiError(
      'value',
      `guide parameters: no site ${site} (the spec has ${spec.sites.map((x) => x.site).join(', ')})`,
    )
  return Object.fromEntries(s.fields.map((f) => [f.name, f.key]))
}

/**
 * Apply a function to every tensor of a value, with its field, and bind the results on another scale: the loop's moves
 * (a restart's perturbation, an average, a step) on the typed value.
 *
 * @param params - The value.
 * @param phase - The scale of the result.
 * @param fn - Maps a tensor (and its field) to the new tensor.
 * @returns The new value, checked.
 */
export function mapTensors<P extends Phase, Q extends Phase>(
  params: GuideParams<P>,
  phase: Q,
  fn: (value: Leaf<P>, field: FieldSpec, site: SiteSpec) => Tensor,
): GuideParams<Q> {
  const tensors: Leaf<Q>[] = []
  let i = 0
  for (const s of params.spec.sites)
    for (const f of s.fields) {
      const out = fn(params.tensors[i++] as Leaf<P>, f, s)
      checkLeaf(phase, s, f, out)
      tensors.push(out as Leaf<Q>)
    }
  return assemble(phase, params.spec, tensors, params.keys)
}

/**
 * Move a value from the unconstrained to the constrained scale: each tensor through the bijector of its support.
 *
 * @param params - Unconstrained parameters.
 * @returns The same parameters as the guide's program reads them.
 * @concept variational-inference
 * @index function Map a guide's unconstrained parameters through the bijectors of their supports.
 * @example
 * ```ts
 * import { constrain, fromRecord, guideSpec, toRecord } from 'omai-engine/probprog/variational/params'
 * import { item, tensor } from 'omai-engine/tensor'
 * const record = { s_auto_loc: tensor(0), s_auto_scale: tensor(1) }
 * const spec = guideSpec(record, { s_auto_scale: { kind: 'positive' } })
 * const u = fromRecord('unconstrained', spec, { s_auto_loc: tensor(0), s_auto_scale: tensor(0) })
 * item(toRecord(constrain(u))['s_auto_scale'] as never) // => 1
 * ```
 */
export function constrain(params: GuideParams<'unconstrained'>): GuideParams<'constrained'> {
  return mapTensors(params, 'constrained', (v, f) => primalOf(f.bijector.forward(v)))
}

/**
 * Move a value from the constrained to the unconstrained scale: each tensor through the inverse bijector of its support.
 *
 * @param params - Constrained parameters.
 * @returns The same parameters where an optimiser moves them.
 * @concept variational-inference
 * @index function Map a guide's constrained parameters through the inverse bijectors of their supports.
 * @example
 * ```ts
 * import { fromRecord, guideSpec, toRecord, unconstrain } from 'omai-engine/probprog/variational/params'
 * import { item, tensor } from 'omai-engine/tensor'
 * const record = { s_auto_loc: tensor(0), s_auto_scale: tensor(1) }
 * const spec = guideSpec(record, { s_auto_scale: { kind: 'positive' } })
 * item(toRecord(unconstrain(fromRecord('constrained', spec, record)))['s_auto_scale'] as never) // => 0
 * ```
 */
export function unconstrain(params: GuideParams<'constrained'>): GuideParams<'unconstrained'> {
  return mapTensors(params, 'unconstrained', (v, f) => primalOf(f.bijector.inverse(v)))
}

/**
 * The constrained values of an unconstrained record, still differentiable: what the loop does inside the gradient, where the
 * tensors are traced and a {@link GuideParams} (which holds concrete tensors) cannot be used. Keys the spec does not know pass
 * through unchanged.
 *
 * @param spec - The guide's spec.
 * @param unconstrained - The values by key, on the unconstrained scale.
 * @returns The values by key, each through the bijector of its support.
 */
export function constrainRecord(
  spec: GuideSpec,
  unconstrained: Readonly<Record<string, Value>>,
): Record<string, Value> {
  const out: Record<string, Value> = {}
  for (const [key, v] of Object.entries(unconstrained)) {
    const b = spec.bijectorOf.get(key)
    out[key] = b === undefined ? v : b.forward(v)
  }
  return out
}
