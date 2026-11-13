/**
 * The rank check at the boundary of the ELBO. A guide's draw of a latent site is replayed into the model, where its batch,
 * event and plate dimensions are known: the event dimensions are the last axes of the draw, each plate the axis its `dim` counts
 * from the right of the batch. `checkDraw` validates a draw against that declaration and throws an `OmaiError` that names the
 * site, the axis and the sizes, where a mismatch would otherwise surface as a broadcasting error inside an operation (or not at
 * all: a draw of the wrong plate size broadcasts against the likelihood and gives a wrong number).
 */

import { OmaiError } from '../../../base/index.ts'
import { key as makeKey } from '../../../random/index.ts'
import type { Value } from '../../../tensor/index.ts'
import { isolated } from '../../_stack.ts'
import { enumerate, type ProgramTrace, seed, traceOf } from '../../handlers.ts'
import type { Model, PlateFrame } from '../../primitives.ts'

/** What a model site declares of the values it takes: the shape of one event and the plates it sits in. */
export interface DrawDeclaration {
  /** The event shape of the site's distribution (the last axes of a draw). */
  readonly eventShape: readonly number[]
  /** The plates the site sits in; a plate's `dim` counts its axis from the right of the batch, and its extent is `subsampleSize`. */
  readonly plates: readonly PlateFrame[]
}

const show = (shape: readonly number[]): string => `[${shape.join(', ')}]`

/**
 * Check a guide's draw of a site against the site's declared event shape and plate sizes: the last axes are the event shape,
 * and the axis of each plate the draw has is the plate's subsample size (or 1, which broadcasts). Leading axes beyond the plates
 * (sample and enumeration dimensions) are free.
 *
 * @param site - The site's name, for the message.
 * @param draw - The draw.
 * @param declared - The event shape and the plates of the model's site.
 * @throws OmaiError with code `shape` naming the site, and the event shape or the plate and the sizes that disagree.
 * @concept variational-inference
 * @index function Check a guide draw's event shape and plate sizes against the model site that takes it.
 * @example
 * ```ts
 * import { checkDraw } from 'omai-engine/probprog/variational/params'
 * import { zeros } from 'omai-engine/tensor'
 * const plates = [{ name: 'n', size: 4, subsampleSize: 4, dim: -1 }]
 * checkDraw('x', zeros([4, 3]), { eventShape: [3], plates }) // => undefined
 * ```
 */
export function checkDraw(site: string, draw: Value, declared: DrawDeclaration): void {
  const shape = draw.shape
  const eventRank = declared.eventShape.length
  if (shape.length < eventRank)
    throw new OmaiError(
      'shape',
      `site ${site}: the guide's draw has shape ${show(shape)}, which has fewer axes than the event shape ${show(declared.eventShape)} of the model's site`,
    )
  const eventAt = shape.length - eventRank
  for (let i = 0; i < eventRank; i++)
    if (shape[eventAt + i] !== declared.eventShape[i])
      throw new OmaiError(
        'shape',
        `site ${site}: the guide's draw has shape ${show(shape)}, whose event axes do not match the event shape ${show(declared.eventShape)} of the model's site`,
      )
  for (const frame of declared.plates) {
    const axis = eventAt + frame.dim
    if (axis < 0) continue
    const size = shape[axis] as number
    if (size !== frame.subsampleSize && size !== 1)
      throw new OmaiError(
        'shape',
        `site ${site}: the guide's draw has shape ${show(shape)}, with ${size} along the axis of plate '${frame.name}' (dim ${frame.dim}), which holds ${frame.subsampleSize} elements at a draw`,
      )
  }
}

/**
 * Check every latent draw of a guide trace against the site of the same name in the model's trace (the model replayed on the
 * guide): a particle's draws at the boundary of the ELBO. Observed, auxiliary and enumerated sites, and the sites the model
 * does not have, are left out.
 *
 * @param guideTrace - The trace of the guide.
 * @param modelTrace - The trace of the model replayed on it.
 * @throws OmaiError with code `shape` from {@link checkDraw}.
 * @concept variational-inference
 * @example
 * ```ts
 * import { checkDraws } from 'omai-engine/probprog/variational/params'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { plate, sample, seed, traceOf } from 'omai-engine/probprog'
 * const model = () => { plate('n', 4, () => sample('z', normal(0, 1))) }
 * const run = traceOf(seed(model, key(0)), undefined)
 * checkDraws(run, run) // => undefined
 * ```
 */
export function checkDraws(guideTrace: ProgramTrace, modelTrace: ProgramTrace): void {
  for (const g of guideTrace.sites.values()) {
    if (g.type !== 'sample' || g.isObserved || g.infer.isAuxiliary === true || g.enumDim !== undefined) continue
    const m = modelTrace.sites.get(g.name)
    if (m?.type !== 'sample' || m.isObserved || m.enumDim !== undefined) continue
    checkDraw(g.name, g.value, { eventShape: m.fn.eventShape, plates: m.plates })
  }
}

/**
 * Find the draw a model could not take, after the model failed on a guide's draws: run the model once on its own (as
 * `guideSites` does) to read the event shape and plates of each latent site, and check the guide's draws against them. It
 * throws the precise error of {@link checkDraw} when a draw does not fit, and returns when none is at fault (the caller then
 * reports the model's own error). Costs a model run, so it is for the failure path only.
 *
 * @param guideTrace - The trace of the guide.
 * @param model - The model.
 * @param data - Its data.
 * @throws OmaiError with code `shape` from {@link checkDraw}.
 * @concept variational-inference
 */
export function diagnoseDraws<D>(guideTrace: ProgramTrace, model: Model<D>, data: D): void {
  let proto: ProgramTrace
  try {
    proto = isolated(() => traceOf(seed(enumerate(model), makeKey(0)), data))
  } catch {
    return
  }
  checkDraws(guideTrace, proto)
}
