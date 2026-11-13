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
import type { CorrelatedFrame, CorrelatedResult } from './correlatedOutcomes.worker.ts'
import source from './correlatedOutcomes.worker.ts?raw'

const stages = [
  { title: 'Start with two linked outcomes', body: 'The unknown means of outcomes A and B have a joint Gaussian prior. Its positive covariance says that high A tends to make high B more plausible before any reading arrives.', formula: String.raw`(\theta_A,\theta_B)^\mathsf T\sim\mathcal N(0,\begin{bmatrix}1&0.8\\0.8&1\end{bmatrix})`, note: 'The grey ellipse is the joint prior’s 90% probability contour.' },
  { title: 'Observe A and revise B', body: 'One A reading directly constrains the first coordinate. Because the prior retains correlation, the EP belief about the still-unobserved B coordinate moves too.', formula: String.raw`p(\theta_B\mid y_A)\ne p(\theta_B)`, note: 'No B reading has arrived yet; its shifted mean comes through the covariance.' },
  { title: 'Repeat A without pretending B is known', body: 'Two more A readings narrow the A direction. The B direction also contracts, but uncertainty about B remains because A is only an imperfect proxy.', formula: String.raw`\Sigma_{AB}\ne0\quad\Longrightarrow\quad y_A\text{ informs }\theta_B`, note: 'The blue ellipse shows the EP joint covariance after three A readings.' },
  { title: 'Add a direct B reading', body: 'A B observation now constrains its own coordinate. The resulting ellipse changes orientation and size as the joint posterior combines direct and indirect evidence.', formula: String.raw`q_{\rm EP}(\theta_A,\theta_B\mid y_A,y_B)=\mathcal N(\mu,\Sigma)`, note: 'Compare the posterior ellipse with the previous stage; both coordinates can move.' },
  { title: 'Inspect the remaining correlation', body: 'Three readings of each outcome give a concentrated joint posterior. Its off-diagonal covariance is still a real part of the belief and affects any prediction involving both outcomes.', formula: String.raw`\operatorname{Var}(\theta_A+\theta_B)=\Sigma_{AA}+2\Sigma_{AB}+\Sigma_{BB}`, note: 'The covariance readout comes from omai’s joint EP marginal.' },
] as const
const fmt = (v: number | undefined) => v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(3)

function ellipse(mean: readonly [number, number], covariance: readonly [readonly [number, number], readonly [number, number]]) {
  const r = Math.sqrt(-2 * Math.log(.1))
  const rootA = Math.sqrt(covariance[0][0])
  const slope = covariance[1][0] / rootA
  const rootB = Math.sqrt(Math.max(0, covariance[1][1] - slope * slope))
  const angles = Array.from({ length: 121 }, (_, i) => 2 * Math.PI * i / 120)
  return { x: angles.map(t => mean[0] + r * rootA * Math.cos(t)), y: angles.map(t => mean[1] + r * (slope * Math.cos(t) + rootB * Math.sin(t))) }
}
function OutcomeFigure({ result, frame, note }: { result: CorrelatedResult | undefined; frame: CorrelatedFrame | undefined; note: string }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    const prior = ellipse([0, 0], result.priorCovariance)
    const belief = ellipse(frame.mean, frame.covariance)
    return cartesian([lines([{ ...prior, name: 'joint prior 90%', colour: 'tab3', width: 1.5 }, { ...belief, name: 'joint EP 90%', colour: 'tab0', width: 2.5 }], { mode }), points([{ x: [frame.mean[0]], y: [frame.mean[1]], name: 'EP joint mean', colour: 'tab0', size: 8 }], { mode })], { mode, figure, x: { label: 'outcome A mean', limits: [-2.5, 2.5] }, y: { label: 'outcome B mean', limits: [-2.5, 2.5] }, legend: true, tooltip: false })
  }, [result, frame, mode])
  return <>{frame === undefined ? <div className="journey-chart-empty"><span>covariance connects outcomes</span><p>Reading the joint EP belief.</p></div> : <ResponsiveChart aspect={1.25} narrowAspect={1.15} build={build}/>}<p className="foundation-observation">{note}</p>{frame !== undefined && result !== undefined ? <><div className="regression-coefficients"><div><span>A mean</span><strong>{fmt(frame.mean[0])}</strong><small>sd {fmt(Math.sqrt(frame.covariance[0][0]))}</small></div><div><span>B mean</span><strong>{fmt(frame.mean[1])}</strong><small>sd {fmt(Math.sqrt(frame.covariance[1][1]))}</small></div><div><span>A–B covariance</span><strong>{fmt(frame.covariance[0][1])}</strong><small>joint EP marginal</small></div></div><div className="evidence-readout"><span>A readings <strong>{frame.seenA}</strong></span><span>B readings <strong>{frame.seenB}</strong></span><span>EP converged <strong>{frame.converged ? 'yes' : 'no'}</strong></span></div><div className="conjugate-data control-data"><span>Observed readings</span><div>{result.a.map((value, i) => <span className={i < frame.seenA ? 'seen' : ''} key={`a${i}`}>A {i + 1}: {fmt(value)}</span>)}{result.b.map((value, i) => <span className={i < frame.seenB ? 'seen' : ''} key={`b${i}`}>B {i + 1}: {fmt(value)}</span>)}</div></div></> : null}</>
}
const model = source.slice(source.indexOf('function correlatedModel'), source.indexOf('function fit(')).trimEnd()

export function CorrelatedOutcomesLab() {
  const run = useStoryRun<CorrelatedResult>(() => new Worker(new URL('./correlatedOutcomes.worker.ts', import.meta.url), { type: 'module' }), 48)
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) setStep(index) }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <OutcomeFigure result={run.result} frame={frame} note={current.note}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter V · Correlation</p><h1>Correlated outcomes</h1><p>Two uncertain outcomes share a joint belief. A reading of one can change the other even before it is observed directly.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.frames.every(f => f.converged) ? 'converged' : 'stopped without convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing the joint inference'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Five stages from prior to six observations.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>What can A tell us about B before B is measured?</h2><p>The joint covariance is the route by which that information travels.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Joint Gaussian EP · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Correlated outcomes</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => setStep(n => Math.max(0, n - 1))} disabled={step === 0}>← Previous</Button><Button onClick={() => setStep(n => Math.min(4, n + 1))} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>Keep the pair together</h2><p>A two-dimensional Gaussian latent retains off-diagonal covariance. Each observation indexes one coordinate, while EP updates their joint marginal.</p></div><div className="model-code"><div className="model-code-title"><span>correlatedOutcomes.worker.ts · actual model declaration</span><strong>Joint Gaussian outcomes</strong></div><pre><code>{model.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lesson/uncertain-population-hyperparameters">← Uncertain hyperparameters</Link><Link to="/lesson/learning-covariance-matrices">Next: learning covariance →</Link></nav></main>
}
