/**
 * Example "Late entry in a Cox model": survival times seen only for subjects still alive when they
 * entered the study (left truncation), fitted by Cox regression with and without the entry times.
 *
 * The data are drawn here with a known truth: two covariates with log hazard ratios 0.8 and -0.5,
 * a constant baseline hazard of 0.1 (so the baseline cumulative hazard is 0.1 t), entry times
 * uniform on [0, 8] and censoring uniform up to 15 after entry. A subject whose event came before
 * its entry is never seen, which leaves the riskier subjects under-represented early on. The fit
 * that is told the entry times (`entry`, at risk over (entry, time]) is compared with the one that
 * assumes everyone was watched from time 0. Each fit records its Newton steps (the coefficients and
 * the log partial likelihood) and Breslow's baseline hazard, and both are checked against the truth.
 */
import { exponential, foldIn, key, normal, uniform } from 'omai-engine/random'
import { coxRegression } from 'omai-engine/survival'
import {
  add,
  cast,
  div,
  exp,
  greater,
  item,
  less,
  matmul,
  minimum,
  mul,
  nonzero,
  sum,
  take,
  tensor,
  toFlat,
} from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Late entry in a Cox model',
  summary: 'Cox regression on left-truncated data, with and without the entry times: Newton steps and baseline hazard.',
  readme: false,
  alt: 'The coefficients of two Cox fits by Newton step against the true log hazard ratios, and the baseline cumulative hazard of each fit against the true one',
}

const BETA = [0.8, -0.5]
const RATE = 0.1

interface Fit {
  /** The coefficients at each Newton step, one list per covariate. */
  readonly path: number[][]
  readonly time: number[]
  readonly hazard: number[]
}

interface Result {
  readonly entry: Fit
  readonly naive: Fit
}

export function run(): Outcome<Result> {
  const k = key(0)
  const n = 2000
  // the covariates, the event times of a constant baseline hazard, entry and censoring times
  const x = normal(foldIn(k, 0), [n, 2])
  const rate = mul(exp(matmul(x, tensor(BETA))), RATE)
  const event = div(exponential(foldIn(k, 1), [n]), rate)
  const entry = uniform(foldIn(k, 2), [n], { low: 0, high: 8 })
  const censor = add(entry, uniform(foldIn(k, 3), [n], { low: 0, high: 15 }))
  // only the subjects still alive at entry are ever seen
  const [seen] = nonzero(greater(event, entry))
  if (seen === undefined) throw new Error('late-entry: no subject seen')
  const data = {
    x: take(x, seen, 0),
    time: take(minimum(event, censor), seen),
    event: cast(less(take(event, seen), take(censor, seen)), 'float64'),
    names: ['x0', 'x1'],
  }
  const model = coxRegression().withObservables({
    fit: { 'solver/coefficients': true, 'solver/logLikelihood': true },
  })
  // told when each subject entered, and not
  const told = model.fit({ ...data, entry: take(entry, seen) })
  const naive = model.fit(data)

  const fitOf = (f: typeof told): Fit => {
    const steps = f.observed['solver/coefficients'].values.map((v) => toFlat(v))
    const baseline = f.params.baseline[0]
    return {
      path: BETA.map((_, j) => steps.map((s) => s[j] ?? Number.NaN)),
      time: baseline?.time ?? [],
      hazard: baseline?.cumulativeHazard ?? [],
    }
  }
  const fmt = (v: number): string => v.toFixed(3)
  const said = (f: typeof told): string =>
    f.params.coef.map((c, j) => `${fmt(c)} [${fmt(f.params.lower[j] ?? 0)}, ${fmt(f.params.upper[j] ?? 0)}]`).join(', ')
  const covers = (f: typeof told): number =>
    BETA.filter((b, j) => (f.params.lower[j] ?? 0) <= b && b <= (f.params.upper[j] ?? 0)).length
  const at = (f: Fit, t: number): number => f.hazard[f.time.findLastIndex((s) => s <= t)] ?? 0
  const loglik = (f: typeof told): string =>
    toFlat(f.observed['solver/logLikelihood'].values)
      .map((v) => v.toFixed(1))
      .join(', ')
  const notes = [
    `${item(sum(cast(greater(event, entry), 'float64')))} of ${n} subjects seen, ` +
      `${item(sum(data.event))} events; true coefficients ${BETA.join(', ')}`,
    `with entry: ${said(told)}; intervals cover ${covers(told)} of 2; ` +
      `${(fitOf(told).path[0]?.length ?? 1) - 1} Newton steps on the tape ` +
      `(params.iterations says ${told.params.iterations}), converged ${told.params.converged}`,
    `without: ${said(naive)}; intervals cover ${covers(naive)} of 2`,
    `log partial likelihood by step (with entry): ${loglik(told)}`,
    `baseline cumulative hazard at t = 10: true ${fmt(RATE * 10)}, with entry ` +
      `${fmt(at(fitOf(told), 10))}, without ${fmt(at(fitOf(naive), 10))}`,
  ]
  return {
    result: { entry: fitOf(told), naive: fitOf(naive) },
    tapes: { entry: told.run, naive: naive.run },
    notes,
  }
}

/** A panel's figure, 340 high, with room on the left for the tick labels. */
function frame(width: number, mode: Mode) {
  return figure({ width, height: 340, mode, padding: { top: 30, right: 14, bottom: 46, left: 56 } })
}

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const steps = (path: number[]) => path.map((_, t) => t)
  const longest = Math.max(result.entry.path[0]?.length ?? 0, result.naive.path[0]?.length ?? 0) - 1
  const curves = BETA.flatMap((b, j) => [
    {
      x: steps(result.entry.path[j] ?? []),
      y: result.entry.path[j] ?? [],
      name: `x${j}, with entry`,
      colour: 'tab0',
      markers: true,
    },
    {
      x: steps(result.naive.path[j] ?? []),
      y: result.naive.path[j] ?? [],
      name: `x${j}, without`,
      colour: 'tab3',
      markers: true,
    },
    { x: [0, longest], y: [b, b], name: `x${j}, true`, colour: 'fg', dash: 'dashed' as const },
  ])
  const path = cartesian([lines(curves, { mode })], {
    mode,
    figure: frame(400, mode),
    x: { label: 'Newton step' },
    y: { label: 'log hazard ratio' },
    legend: false,
  })
  const end = Math.max(...result.entry.time)
  const hazard = cartesian(
    [
      lines(
        [
          { x: result.entry.time, y: result.entry.hazard, name: 'with entry', colour: 'tab0', step: 'end' },
          { x: result.naive.time, y: result.naive.hazard, name: 'without', colour: 'tab3', step: 'end' },
          { x: [0, end], y: [0, RATE * end], name: 'true (0.1 t)', colour: 'fg', dash: 'dashed' },
        ],
        { mode },
      ),
    ],
    { mode, figure: frame(400, mode), x: { label: 'time' }, y: { label: 'baseline cumulative hazard' }, legend: true },
  )
  return (
    <Figure width={800} height={390} title={meta.alt} mode={mode}>
      <Panel x={0} width={400} height={340} title="coefficients by Newton step (blue: with entry)" still={path} />
      <Panel x={400} width={400} height={340} title="Breslow's baseline hazard" still={hazard} />
      <text x={400} y={384} textAnchor="middle" fontFamily="system-ui, sans-serif" fontSize={12} fill="#444">
        Dashed: the truth. Blue: the fit told when each subject entered. Red: the fit that assumes time 0.
      </text>
    </Figure>
  )
}
