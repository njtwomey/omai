import { bars, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useColourMode } from 'omai-render/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { highlight } from '../../site/src/shell/highlight.ts'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from './components/ui/dialog.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Link } from './kit/LessonLink.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { ChangeFrame, ChangeResult } from './changePoint.worker.ts'
import source from './changePoint.worker.ts?raw'

const stages = [
  { title: 'A count sequence may change regime', body: 'The same event source can produce many counts before a switch and fewer afterward. The model has one irreversible hidden regime change, but the year of that change is unknown.', formula: String.raw`z_t\in\{\text{before},\text{after}\}`, note: 'All 24 observed counts are listed below the chart from the start.' },
  { title: 'Before the evidence, “not yet” is possible', body: 'Early high counts favour the old rate. The posterior probability of a switch during the visible years is small; most mass remains on the possibility that it has not happened yet.', formula: String.raw`P(\tau>T\mid y_{1:T})=1-P(z_T=\text{after}\mid y_{1:T})`, note: 'The “not yet” probability is displayed explicitly, outside the year-by-year bars.' },
  { title: 'A low count is suggestive, not decisive', body: 'At the first low year, a random fluctuation is still plausible. The EP belief begins to put mass on a switch there while retaining uncertainty about whether a change occurred.', formula: String.raw`y_t\mid z_t,\lambda\sim\operatorname{Poisson}(\lambda_{z_t})`, note: 'The reported switch probabilities are not renormalised to sum to one over observed years.' },
  { title: 'Later counts make the date clearer', body: 'Several low counts in succession distinguish a lasting regime change from one unusual count. Probability concentrates near the first low year and “not yet” collapses.', formula: String.raw`P(\tau=t\mid D)=P(z_t=\text{after}\mid D)-P(z_{t-1}=\text{after}\mid D)`, note: 'The switch-year bars come from differencing EP regime marginals.' },
  { title: 'Learn rates and date together', body: 'The model also infers the event rate in each phase. At the end, the switch date is concentrated but still uncertain, and both rates come from the same EP posterior.', formula: String.raw`\lambda_{\rm before},\lambda_{\rm after}\sim\operatorname{Gamma}(2,1)`, note: 'The simulated change at year 13 is a labelled reference, not an input to inference.' },
] as const
const fmt = (value: number) => value.toFixed(2)
type View = 'counts' | 'switch'

function ChangeFigure({ result, frame, note, view, onView }: { result: ChangeResult | undefined; frame: ChangeFrame | undefined; note: string; view: View; onView: (view: View) => void }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    const labels = result.counts.map((_, i) => String(i + 1))
    if (view === 'counts') {
      return cartesian([bars(labels, [{ name: 'observed yearly count', values: result.counts.map((value, i) => i < frame.seen ? value : 0), colour: 'tab1' }], { mode }), lines([{ x: [result.trueAt, result.trueAt], y: [0, 7], name: 'simulated switch reference', colour: 'tab2', width: 1.5 }], { mode })], { mode, figure, x: { label: 'model time (year)' }, y: { label: 'event count' }, legend: true, tooltip: false })
    }
    return cartesian([
      bars(labels, [{ name: 'EP switch probability in year', values: result.counts.map((_, i) => i < frame.seen ? frame.switchChance[i]! : 0), colour: 'tab0' }], { mode }),
      lines([{ x: Array.from({ length: frame.seen }, (_, i) => i + 1), y: frame.changedBy, name: 'EP probability changed by year', colour: 'tab2', width: 2 }], { mode }),
    ], { mode, figure, x: { label: 'model time (year)' }, y: { label: 'posterior probability', limits: [0, 1] }, legend: true, tooltip: false })
  }, [result, frame, mode, view])
  return <>
    <div className="journey-controls"><Button variant={view === 'counts' ? 'default' : 'outline'} onClick={() => onView('counts')}>Observed counts</Button><Button variant={view === 'switch' ? 'default' : 'outline'} onClick={() => onView('switch')}>Switch belief</Button></div>
    {frame === undefined ? <div className="journey-chart-empty"><span>count sequence → change-point belief</span><p>Running EP over the regime chain.</p></div> : <ResponsiveChart aspect={1.4} narrowAspect={1.15} build={build}/>}
    <p className="foundation-observation">{note}</p>
    {frame !== undefined && result !== undefined ? <><div className="evidence-readout"><span>years included <strong>{frame.seen}/24</strong></span><span>no change yet <strong>{fmt(frame.noChangeYet)}</strong></span><span>old rate <strong>{fmt(frame.beforeRate)}</strong></span><span>new rate <strong>{fmt(frame.afterRate)}</strong></span><span>EP sweeps <strong>{frame.sweeps}</strong></span><span>converged <strong>{frame.converged ? 'yes' : 'no'}</strong></span></div><div className="conjugate-data control-data"><span>Observed events by year · simulated switch at year {result.trueAt}</span><div>{result.counts.map((count, i) => <span key={i} className={i < frame.seen ? 'seen' : ''}>year {i + 1}: {count}</span>)}</div></div></> : null}
  </>
}

const model = source.slice(source.indexOf('function changePointModel'), source.indexOf('function fit(')).trimEnd()
export function ChangePointLab() {
  const run = useStoryRun<ChangeResult>(() => new Worker(new URL('./changePoint.worker.ts', import.meta.url), { type: 'module' }), 72)
  const [step, setStep] = useState(0)
  const [view, setView] = useState<View>('counts')
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) { setStep(index); setView(index === 0 || index === 2 ? 'counts' : 'switch') } }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); setView(next === 0 || next === 2 ? 'counts' : 'switch'); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <ChangeFigure result={run.result} frame={frame} note={current.note} view={view} onView={setView}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter VII · Functions</p><h1>Learning kernel hyperparameters</h1><p>The GP kernel length controls smoothness. Omai runs EP at 25 candidate lengths, weighs their evidence with a log-normal prior, and keeps a distribution over plausible values.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.frames.every(f => f.nodes.every(n => n.converged)) ? 'converged' : 'stopped without convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing GP EP grid'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Five evidence-weighted EP grids as readings arrive.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>How much smoothness do the data actually identify?</h2><p>Compare prior and posterior length-scale mass, then inspect the resulting function belief.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>GP length · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Learning kernel hyperparameters</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>A prior over kernel length</h2><p>A log-normal latent sets the kernel length. Because the covariance matrix depends on it through a custom function, the engine runs EP at each candidate grid value and uses the EP evidence to integrate over length uncertainty.</p></div><div className="model-code"><div className="model-code-title"><span>gpLength.worker.ts · actual model declaration</span><strong>EP-grid GP</strong></div><pre><code>{model.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lesson/gaussian-process-regression">← GP regression</Link><Link to="/lesson/gaussian-process-classification">GP classification →</Link></nav></main>
}
