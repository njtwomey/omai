/**
 * The workloads that decide whether the arena of small tensors pays (`docs/design/small-tensor-arena.md`): an L-BFGS run on the
 * 20-dimensional Rosenbrock function, a NUTS run on a logistic target (40 points, 6 coefficients), the gradient of that target
 * alone, and the gradient of a small multilayer perceptron, each timed with the arena on and off in one process. The two arms
 * alternate block by block and swap order every round, so drift and load hit both; the figure is the ratio of the arena off to the
 * arena on (above 1 is faster with the arena), as the median over the rounds, with the ratio of the fastest blocks beside it, once on
 * wall time and once on CPU time. A shared machine moves single figures by 10% or more: take a few runs.
 *
 *   nice -n 15 node --conditions=source --experimental-transform-types --no-warnings scripts/perf/arena-workloads.ts [--only <name>[,<name>...]] [--rounds <n>]
 */
import { valueAndGrad } from '../../packages/engine/src/lib/autodiff/index.ts'
import { lbfgs } from '../../packages/engine/src/lib/optim/minimize/quasi-newton.ts'
import { key, normal } from '../../packages/engine/src/lib/random/index.ts'
import { nuts } from '../../packages/engine/src/lib/sampling/hamiltonian/nuts.ts'
import { target } from '../../packages/engine/src/lib/sampling/target.ts'
import {
  add,
  cast,
  configureArena,
  full,
  greater,
  matmul,
  mul,
  reshape,
  slice,
  softplus,
  square,
  sub,
  sum,
  type Value,
} from '../../packages/engine/src/lib/tensor/index.ts'
import { now } from './timing.ts'

const rosenbrock = (x: Value): Value => {
  const next = slice(x, [1], [20])
  const here = slice(x, [0], [19])
  return sum(add(mul(100, square(sub(next, square(here)))), square(sub(1, here))))
}
const start = full([20], -1.2)

const rows = 40
const design = normal(key(1), [rows, 6])
const label = reshape(cast(greater(slice(design, [0, 0], [rows, 1]), 0), 'float64'), [rows])
const logistic = target((theta: Value) => {
  const logits = reshape(matmul(design, reshape(theta, [6, 1])), [rows])
  return sub(sum(sub(mul(label, logits), softplus(logits))), mul(0.5, sum(square(theta))))
}, 6)
const point = new Float64Array(6).fill(0.1)

const inputs = normal(key(2), [16, 8])
const first = normal(key(3), [8, 16])
const second = normal(key(4), [16, 1])
const mlp = valueAndGrad((p: { first: Value; second: Value }) =>
  sum(square(matmul(softplus(matmul(inputs, p.first)), p.second))),
)

interface Workload {
  readonly run: () => unknown
  /** Calls of `run` in one timed block. */
  readonly calls: number
}

const workloads: Record<string, Workload> = {
  lbfgs: { run: () => lbfgs(rosenbrock, start, { maxIterations: 60, gradTol: 1e-14, ftol: 0 }), calls: 40 },
  nuts: { run: () => nuts(logistic, { key: key(5), numChains: 1, numWarmup: 60, numDraws: 60 }), calls: 6 },
  logistic: {
    run: () => {
      for (let i = 0; i < 200; i++) logistic.valueAndGrad(point)
    },
    calls: 10,
  },
  mlp: {
    run: () => {
      for (let i = 0; i < 20; i++) mlp({ first, second })
    },
    calls: 150,
  },
}

const median = (v: readonly number[]): number => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] as number

/** Microseconds a call takes in one block, as wall time and as CPU time. */
function block(w: Workload, arena: boolean): { readonly wall: number; readonly cpu: number } {
  configureArena({ enabled: arena })
  const cpu0 = process.cpuUsage()
  const t0 = now()
  for (let i = 0; i < w.calls; i++) w.run()
  const wall = ((now() - t0) * 1000) / w.calls
  const used = process.cpuUsage(cpu0)
  return { wall, cpu: (used.user + used.system) / w.calls }
}

function main(): void {
  const args = process.argv.slice(2)
  const only = args[args.indexOf('--only') + 1]
  const names = args.includes('--only') && only !== undefined ? only.split(',') : Object.keys(workloads)
  const rounds = args.includes('--rounds') ? Number(args[args.indexOf('--rounds') + 1]) : 15
  console.log('workload    clock  arena off  arena on   median ratio  fastest-blocks ratio')
  for (const name of names) {
    const w = workloads[name]
    if (w === undefined) throw new Error(`unknown workload ${name}: ${Object.keys(workloads).join(', ')}`)
    for (let i = 0; i < 4; i++) {
      block(w, true)
      block(w, false)
    }
    const off: { wall: number; cpu: number }[] = []
    const on: { wall: number; cpu: number }[] = []
    for (let r = 0; r < rounds; r++) {
      if (r % 2 === 0) {
        off.push(block(w, false))
        on.push(block(w, true))
      } else {
        on.push(block(w, true))
        off.push(block(w, false))
      }
    }
    for (const clock of ['wall', 'cpu'] as const) {
      const a = off.map((x) => x[clock])
      const b = on.map((x) => x[clock])
      const ratios = a.map((x, i) => x / (b[i] as number))
      console.log(
        `${name.padEnd(11)} ${clock.padEnd(5)}  ${median(a).toFixed(0).padStart(8)}  ${median(b).toFixed(0).padStart(8)}   ${median(ratios).toFixed(3).padStart(12)}  ${(Math.min(...a) / Math.min(...b)).toFixed(3).padStart(20)}`,
      )
    }
  }
  configureArena({ enabled: true })
}

main()
