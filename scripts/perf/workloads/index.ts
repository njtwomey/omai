/**
 * The workloads of the before and after benchmark, by group (`scripts/perf/compare.ts` runs them, `workload-run.ts` times one).
 */
import { autodiffWorkloads } from './autodiff.ts'
import { distanceWorkloads, randomWorkloads } from './distances.ts'
import { dynamicsWorkloads } from './dynamics.ts'
import { fftWorkloads } from './fft.ts'
import { interpolationWorkloads } from './interpolation.ts'
import { learnerWorkloads } from './learners.ts'
import { linalgWorkloads } from './linalg.ts'
import { logicWorkloads } from './logic.ts'
import { measureWorkloads } from './measures.ts'
import { modelWorkloads } from './models.ts'
import { nnWorkloads } from './nn.ts'
import { reductionWorkloads } from './reductions.ts'
import { sessionWorkloads } from './sessions.ts'
import { signalWorkloads } from './signal.ts'
import { specialWorkloads } from './special.ts'
import { splineWorkloads } from './splines.ts'
import { tensorWorkloads } from './tensor.ts'
import type { Workload } from './types.ts'
import { visionWorkloads } from './vision.ts'

/** Every workload, in the order of the report. */
export const workloads: readonly Workload[] = [
  ...tensorWorkloads,
  ...autodiffWorkloads,
  ...linalgWorkloads,
  ...interpolationWorkloads,
  ...fftWorkloads,
  ...specialWorkloads,
  ...distanceWorkloads,
  ...randomWorkloads,
  ...learnerWorkloads,
  ...sessionWorkloads,
  ...splineWorkloads,
  ...reductionWorkloads,
  ...nnWorkloads,
  ...modelWorkloads,
  ...signalWorkloads,
  ...visionWorkloads,
  ...logicWorkloads,
  ...dynamicsWorkloads,
  ...measureWorkloads,
]
