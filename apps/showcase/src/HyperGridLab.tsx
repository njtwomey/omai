import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useColourMode } from 'omai-render/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from './kit/LessonLink.tsx'
import { highlight } from '../../site/src/shell/highlight.ts'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from './components/ui/dialog.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { HyperFrame, HyperResult } from './hyperGrid.worker.ts'
import source from './hyperGrid.worker.ts?raw'

const stages = [
  { title: 'Let the group spread be uncertain', body: 'Four group means share an unknown population centre. Their spread is controlled by a precision with a gamma prior, so it can be learned rather than selected in advance.', formula: String.raw`\mu\sim\mathcal N(0,2^2),\quad\tau\sim\operatorname{Gamma}(2,2),\quad\theta_g\mid\mu,\tau\sim\mathcal N(\mu,1/\tau)`, note: 'The curve shows prior mass on the same evaluated grid used by EP.' },
  { title: 'Fit EP at each candidate precision', body: 'At a grid node the precision is held at one value. EP then estimates the remaining group and population beliefs and the evidence for that value.', formula: String.raw`q_{\rm EP}(\mu,\theta\mid D,\tau_k),\qquad \widehat p(D\mid\tau_k)`, note: 'The curve shows the EP log evidence at each evaluated precision node.' },
  { title: 'Weight nodes by evidence and prior', body: 'A precision that explains the data well receives more posterior weight. The prior prevents the evidence alone from defining the distribution over the candidate values.', formula: String.raw`w_k\propto p(\tau_k)\widehat p(D\mid\tau_k)\,\Delta_k`, note: 'The vertical scale is normalized posterior mass across the evaluated log-precision grid.' },
  { title: 'Average beliefs over the grid', body: 'Each group has a conditional EP belief at every candidate precision. The reported group mean and spread integrate across these alternatives, carrying uncertainty in the shared precision forward.', formula: String.raw`q(\theta_g\mid D)\approx\sum_k w_kq_{\rm EP}(\theta_g\mid D,\tau_k)`, note: 'The figure shows 90% intervals from the grid-mixture group marginals returned by omai.' },
  { title: 'Inspect what remains uncertain', body: 'With all five observations per group, the grid may prefer a range of precisions rather than a single value. The result is an evidence-weighted mixture, not a fit at the posterior mean precision.', formula: String.raw`\mathbb E[\tau\mid D]\approx\sum_kw_k\tau_k`, note: 'The final chart compares prior and posterior mass; individual node convergence is counted below.' },
] as const
const fmt = (v: number | undefined) => v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(2)

function normalized(scores: readonly number[]): number[] {
  const maximum = Math.max(...scores)
  const raw = scores.map(score => Math.exp(score - maximum))
  const total = raw.reduce((a, b) => a + b, 0)
  return raw.map(value => value / total)
}
function weights(frame: HyperFrame): number[] { return normalized(frame.nodes.map(n => n.logEvidence + n.logPrior)) }
function HyperFigure({ result, frame, note, step }: { result: HyperResult | undefined; frame: HyperFrame | undefined; note: string; step: number }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (frame === undefined) return cartesian([], { mode, figure })
    if (step === 3) {
      const x = frame.groupMeans.map((_, i) => i + 1)
      const intervals = x.map((at, i) => ({ x: [at, at], y: [frame.groupMeans[i]! - 1.645 * frame.groupSds[i]!, frame.groupMeans[i]! + 1.645 * frame.groupSds[i]!], ...(i === 0 ? { name: 'EP grid mixture 90% interval' } : {}), colour: 'tab0' as const, width: 3 }))
      return cartesian([lines(intervals, { mode }), points([{ x, y: frame.groupMeans, name: 'EP grid mixture mean', colour: 'tab0', size: 8 }], { mode })], { mode, figure, x: { label: 'group', limits: [.5, 4.5] }, y: { label: 'group mean' }, legend: true, tooltip: false })
    }
    const posterior = weights(frame)
    const prior = normalized(frame.nodes.map(n => n.logPrior))
    const ordered = frame.nodes.map((node, i) => ({ x: node.precision, posterior: posterior[i]!, prior: prior[i]!, evidence: node.logEvidence })).sort((a, b) => a.x - b.x)
    const x = ordered.map(item => item.x)
    const focus = step === 0 ? 'prior' : step === 1 ? 'evidence' : 'posterior'
    const y = ordered.map(item => item[focus])
    const name = step === 0 ? 'precision prior mass' : step === 1 ? 'EP log evidence' : 'EP grid posterior mass'
    return cartesian([lines([{ x, y, name, colour: 'tab0', width: 2.5 }, ...(step === 4 ? [{ x, y: ordered.map(item => item.prior), name: 'precision prior mass', colour: 'tab2' as const, width: 2 }] : [])], { mode }), points([{ x, y, name: 'evaluated precision nodes', colour: 'tab0', size: 5 }], { mode })], { mode, figure, x: { label: 'between-group precision' }, y: { label: step === 1 ? 'EP log evidence (nats)' : 'mass per grid node' }, legend: true, tooltip: false })
  }, [frame, mode, step])
  return <>{frame === undefined ? <div className="journey-chart-empty"><span>EP × precision grid</span><p>Weighing uncertain hyperparameters.</p></div> : <ResponsiveChart aspect={1.45} narrowAspect={1.2} build={build}/>}<p className="foundation-observation">{note}</p>{frame !== undefined && result !== undefined ? <><div className="regression-coefficients">{frame.groupMeans.map((mean, i) => <div key={i}><span>group {i + 1} · EP mixture</span><strong>{fmt(mean)}</strong><small>sd {fmt(frame.groupSds[i])}</small></div>)}</div><div className="evidence-readout"><span>precision mean <strong>{fmt(frame.precisionMean)}</strong></span><span>grid nodes <strong>{frame.nodes.length}</strong></span><span>converged nodes <strong>{frame.nodes.filter(n => n.converged).length}</strong></span><span>grid status <strong>{frame.status}</strong></span></div><div className="conjugate-data control-data"><span>Observed group readings</span><div>{result.observations.flatMap((group, g) => group.map((reading, i) => <span className={i < frame.seen ? 'seen' : ''} key={`${g}-${i}`}>group {g + 1}, reading {i + 1}: {fmt(reading)}</span>))}</div></div></> : null}</>
}
const model = source.slice(source.indexOf('function hyperGridModel'), source.indexOf('function fit(')).trimEnd()
const inference = source.slice(source.indexOf('  const route = epRoute'), source.indexOf('  const scalar =')).trimEnd()

export function HyperGridLab() {
  const run = useStoryRun<HyperResult>(() => new Worker(new URL('./hyperGrid.worker.ts', import.meta.url), { type: 'module' }), 47)
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) setStep(index) }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <HyperFigure result={run.result} frame={frame} note={current.note} step={step}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter V · Hierarchies</p><h1>Uncertain population hyperparameters</h1><p>EP runs at candidate values of the between-group precision. The evidence for each run weights its contribution to the final group beliefs.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP grid ${run.result?.frames.every(f => f.status === 'completed' && f.nodes.every(n => n.converged)) ? 'completed; every node converged' : 'completed with incomplete node convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing the EP grid'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Five evidence-weighted grid fits.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>What if we do not know how similar the groups are?</h2><p>The posterior over their shared precision is itself part of the inference.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Evidence-weighted EP · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Uncertain population hyperparameters</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => setStep(n => Math.max(0, n - 1))} disabled={step === 0}>← Previous</Button><Button onClick={() => setStep(n => Math.min(4, n + 1))} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>Integrate over the shared precision</h2><p>The model gives precision a gamma prior. The inference call explicitly selects it as the EP grid axis; the returned posterior mixes group beliefs according to prior-weighted EP evidence.</p></div><div className="model-code"><div className="model-code-title"><span>hyperGrid.worker.ts · model and inference route</span><strong>EP grid</strong></div><pre><code>{`${model}\n\n${inference}`.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lesson/a-b-testing-across-populations">← A/B across populations</Link><Link to="/lesson/correlated-outcomes">Next: correlated outcomes →</Link></nav></main>
}
