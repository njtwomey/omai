/**
 * The step cost of the recurrent cells (review NS-18, `docs/code-review/findings/nn-signal-graph-text-efficiency.md`): the LSTM, GRU and
 * tanh RNN cells run through `recurrent` (the input part of every step computed at once) and through `scan` with the cell functions (the
 * input part computed in each step), forward and forward with the gradient, at B = 8, input 16, hidden 32 and at B = 64, input 64,
 * hidden 128, 200 steps. The figure is microseconds per time step (the call divided by 200), the median of a few timings on the wall clock
 * and on the CPU clock, beside the time of the product of the hidden state with the hidden weights alone (one `matmul` of the cell's
 * shape: the product kernel's rate, and the floor of a step); the rest of a step is dispatch and the small operations.
 *
 * With `--baseline <file>`, a module with the same exports as `nn/functional/recurrent.ts` (a copy of the code before a change) runs as
 * a second arm: the two arms alternate call by call and swap order every round, so drift and load hit both, and the ratio of the
 * medians (above 1 is faster than the baseline) is printed.
 *
 *   nice -n 15 node --conditions=source --experimental-transform-types --no-warnings scripts/perf/recurrent-cells.ts [--baseline <file>] [--only <mode>[,<mode>...]] [--size small|large] [--rounds <n>] [--steps <n>]
 */
import { grad } from '../../packages/engine/src/lib/autodiff/index.ts'
import * as library from '../../packages/engine/src/lib/nn/functional/recurrent.ts'
import { key, normal } from '../../packages/engine/src/lib/random/index.ts'
import { add, matmul, mul, sum, swapaxes, type Value } from '../../packages/engine/src/lib/tensor/index.ts'
import { calibrate, keep, now } from './timing.ts'

type Library = typeof library
type Mode = 'RNN_TANH' | 'GRU' | 'LSTM'

const args = process.argv.slice(2)
const option = (name: string): string | undefined => {
  const i = args.indexOf(name)
  return i < 0 ? undefined : args[i + 1]
}
const modes = (option('--only') ?? 'RNN_TANH,GRU,LSTM').split(',') as Mode[]
const rounds = Number(option('--rounds') ?? 5)
const steps = Number(option('--steps') ?? 200)
const sizeNames = option('--size') === undefined ? ['small', 'large'] : [option('--size') as string]
const baselinePath = option('--baseline')
const baseline = baselinePath === undefined ? undefined : ((await import(baselinePath)) as Library)

const SIZES: Record<string, { b: number; i: number; h: number }> = {
  small: { b: 8, i: 16, h: 32 },
  large: { b: 64, i: 64, h: 128 },
}
const GATES: Record<Mode, number> = { RNN_TANH: 1, GRU: 3, LSTM: 4 }

const n = (seed: number, shape: number[], scale: number): Value => mul(normal(key(seed), shape), scale)
const median = (xs: number[]): number => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] as number

interface Clock {
  readonly wall: number
  readonly cpu: number
}

/** One call timed on the wall clock and on the process's CPU clock, in microseconds. */
function timed(fn: () => unknown): Clock {
  const cpu0 = process.cpuUsage()
  const t0 = now()
  keep(Number(fn() !== undefined))
  const wall = (now() - t0) * 1000
  const cpu = process.cpuUsage(cpu0)
  return { wall, cpu: cpu.user + cpu.system }
}

console.log('calibration (ms of the fixed workload):', median(calibrate(3)).toFixed(1))
console.log(
  `steps ${steps}, ${rounds} rounds; microseconds a step, wall (cpu)${baseline === undefined ? '' : '; ratio = baseline / now'}`,
)
for (const sizeName of sizeNames) {
  const { b, i, h } = SIZES[sizeName] as { b: number; i: number; h: number }
  for (const mode of modes) {
    const g = GATES[mode]
    const params = {
      weightIh: n(1, [g * h, i], 0.3),
      weightHh: n(2, [g * h, h], 0.3),
      biasIh: n(3, [g * h], 0.1),
      biasHh: n(4, [g * h], 0.1),
    }
    const x = n(5, [steps, b, i], 1)
    const hidden0 = n(6, [b, h], 0.5)
    const cell0 = n(7, [b, h], 0.5)
    const arm = (lib: Library): Record<string, () => unknown> => {
      const viaRecurrent = (p: typeof params): Value => {
        const r = lib.recurrent(x, [[p]], { mode })
        return add(sum(r.output), sum(r.h))
      }
      const stepCell =
        (p: typeof params) =>
        (carry: [Value, Value], xt: Value): readonly [[Value, Value], Value] => {
          if (mode === 'LSTM') {
            const [h2, c2] = lib.lstmCell(xt, carry, p)
            return [[h2, c2], h2]
          }
          const h2 = mode === 'GRU' ? lib.gruCell(xt, carry[0], p) : lib.rnnCell(xt, carry[0], p)
          return [[h2, carry[1]], h2]
        }
      const viaScan = (p: typeof params): Value => {
        const r = lib.scan(stepCell(p), [hidden0, cell0] as [Value, Value], x)
        return add(sum(r.ys), sum(r.carry[0]))
      }
      return {
        'recurrent fwd': () => viaRecurrent(params),
        'recurrent fwd+bwd': () => grad(viaRecurrent)(params),
        'scan fwd': () => viaScan(params),
        'scan fwd+bwd': () => grad(viaScan)(params),
      }
    }
    const arms = [
      { name: 'now', fns: arm(library) },
      ...(baseline === undefined ? [] : [{ name: 'old', fns: arm(baseline) }]),
    ]
    const weightT = swapaxes(params.weightHh, 0, 1)
    const product = (): Value => matmul(hidden0, weightT)
    const productUs = median(Array.from({ length: 2000 }, () => timed(product).wall))
    console.log(
      `${sizeName.padEnd(6)} ${mode.padEnd(9)} product kernel ${productUs.toFixed(1)} us (${((2 * b * h * g * h) / 1e6).toFixed(3)} MFLOP a step)`,
    )
    for (const kind of Object.keys((arms[0] as (typeof arms)[number]).fns)) {
      for (const a of arms) keep(Number(a.fns[kind]?.() !== undefined))
      const samples = new Map<string, Clock[]>(arms.map((a) => [a.name, []]))
      for (let r = 0; r < rounds; r++) {
        for (const a of r % 2 === 0 ? arms : [...arms].reverse()) {
          samples.get(a.name)?.push(timed(a.fns[kind] as () => unknown))
        }
      }
      const med = (name: string, field: 'wall' | 'cpu'): number =>
        median((samples.get(name) ?? []).map((s) => s[field])) / steps
      const now_ = `${med('now', 'wall').toFixed(1).padStart(8)} (${med('now', 'cpu').toFixed(1)})`
      const old =
        baseline === undefined
          ? ''
          : `  old ${med('old', 'wall').toFixed(1).padStart(8)} (${med('old', 'cpu').toFixed(1)})  ratio ${(med('old', 'wall') / med('now', 'wall')).toFixed(2)} (cpu ${(med('old', 'cpu') / med('now', 'cpu')).toFixed(2)})`
      console.log(`       ${mode.padEnd(9)} ${kind.padEnd(18)} now ${now_}${old}`)
    }
  }
}
