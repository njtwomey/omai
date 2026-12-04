/**
 * The engine domains the workloads load (`use('<domain>')`), typed against the source of the tree this script sits in. The code that
 * runs comes from whichever tree is measured; the types only check the workloads against the newer one.
 */
export interface Libs {
  readonly autodiff: typeof import('../../../packages/engine/src/lib/autodiff/index.ts')
  readonly base: typeof import('../../../packages/engine/src/lib/base/index.ts')
  readonly cluster: typeof import('../../../packages/engine/src/lib/cluster/index.ts')
  readonly datasets: typeof import('../../../packages/engine/src/lib/datasets/index.ts')
  readonly distances: typeof import('../../../packages/engine/src/lib/distances/index.ts')
  readonly dists: typeof import('../../../packages/engine/src/lib/dists/index.ts')
  readonly ensembles: typeof import('../../../packages/engine/src/lib/ensembles/index.ts')
  readonly learn: typeof import('../../../packages/engine/src/lib/learn/index.ts')
  readonly linear: typeof import('../../../packages/engine/src/lib/linear/index.ts')
  readonly 'message-passing': typeof import('../../../packages/engine/src/lib/message-passing/index.ts')
  readonly 'numerics/fourier': typeof import('../../../packages/engine/src/lib/numerics/fourier/index.ts')
  readonly 'numerics/geometry': typeof import('../../../packages/engine/src/lib/numerics/geometry/index.ts')
  readonly 'numerics/interpolate': typeof import('../../../packages/engine/src/lib/numerics/interpolate/index.ts')
  readonly 'numerics/linalg': typeof import('../../../packages/engine/src/lib/numerics/linalg/index.ts')
  readonly 'numerics/quadrature': typeof import('../../../packages/engine/src/lib/numerics/quadrature/index.ts')
  readonly 'numerics/special': typeof import('../../../packages/engine/src/lib/numerics/special/index.ts')
  readonly optim: typeof import('../../../packages/engine/src/lib/optim/index.ts')
  readonly 'probprog/inference': typeof import('../../../packages/engine/src/lib/probprog/inference/index.ts')
  readonly 'probprog/models': typeof import('../../../packages/engine/src/lib/probprog/models/index.ts')
  readonly random: typeof import('../../../packages/engine/src/lib/random/index.ts')
  readonly sampling: typeof import('../../../packages/engine/src/lib/sampling/index.ts')
  readonly signal: typeof import('../../../packages/engine/src/lib/signal/index.ts')
  readonly space: typeof import('../../../packages/engine/src/lib/space/index.ts')
  readonly tensor: typeof import('../../../packages/engine/src/lib/tensor/index.ts')
  readonly trace: typeof import('../../../packages/engine/src/lib/trace/index.ts')
  readonly trees: typeof import('../../../packages/engine/src/lib/trees/index.ts')
}
