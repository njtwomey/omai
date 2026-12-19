import { extendedModelOf, flat, structureOf } from '../../testing/extended.ts'
import { learnGolden, num } from '../../testing/learn.ts'
import { coxData, coxProblem } from '../survival/index.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import {
  differencedLikelihood,
  EXTENDED_DEFAULTS,
  type ExtendedModel,
  evaluateExtended,
  fitExtended,
} from './extended.ts'

function coxModelOf(inputs: readonly Tensor[]): ExtendedModel {
  const [time, event, design, penalty] = inputs as [Tensor, Tensor, Tensor, Tensor]
  const p = design.shape[1] as number
  const X = flat(design)
  const problem = coxProblem(coxData(flat(time), flat(event), fromStorage(X, [flat(time).length, p], 'float64')), {
    ties: 'breslow',
  })
  return {
    n: flat(time).length,
    likelihood: differencedLikelihood(p, (beta) => ({
      logLik: problem.logLikelihood(beta),
      gradient: Float64Array.from(problem.score(beta)),
      information: problem.information(beta),
    })),
    structure: structureOf(flat(penalty), p),
    predictors: [],
    terms: [],
    start: new Float64Array(p),
    aux: [],
  }
}

const fixed = (model: ExtendedModel, logLambda: number, aux: readonly number[]) => {
  const ev = evaluateExtended(model, [logLambda], aux, { gradient: false })
  return { coef: Array.from(ev.fit.beta), logLik: [ev.fit.logLik], edf: [ev.edf], criterion: [ev.value] }
}

const selected = (model: ExtendedModel) => {
  const fit = fitExtended(model, { ...EXTENDED_DEFAULTS, maxIterations: 100 })
  if (!fit.converged) throw new Error('the extended outer iteration did not converge')
  const ev = fit.evaluation
  return {
    logLambda: fit.state.logLambda,
    aux: fit.state.aux,
    criterion: [ev.value],
    edf: [ev.edf],
    logLik: [ev.fit.logLik],
  }
}

// The reference (gam/extended) is numpy and scipy: scipy's densities, five-point finite differences for the derivatives
// of the log-likelihood in the predictors, Newton for the penalised coefficients, and a grid then Nelder-Mead for the
// smoothing parameter and the family parameters. The engine uses autodiff derivatives (or hand-written ones) and Newton
// steps on the analytic gradient of the Laplace score.
learnGolden('extended-family additive models against a numpy and scipy reference', 'gam/extended', {
  extendedFixed: (inputs, p) =>
    fixed(extendedModelOf(inputs, p), num(p, 'logLambda'), Array.from(toFlat(p['aux'] as Tensor))),
  extendedSelected: (inputs, p) => selected(extendedModelOf(inputs, p)),
  extendedCoxFixed: (inputs, p) => fixed(coxModelOf(inputs), num(p, 'logLambda'), []),
  extendedCoxSelected: (inputs) => selected(coxModelOf(inputs)),
})
