import { band, cartesian, lines, points } from 'omai-render/charts'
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
import type { GpLengthFrame, GpLengthResult } from './gpLength.worker.ts'
import source from './gpLength.worker.ts?raw'

const stages = [
  { title: 'Smoothness can be uncertain', body: 'A kernel length scale sets how quickly correlations decay with distance. Give it a log-normal prior instead of choosing one value before seeing the data.', formula: String.raw`\ell\sim\operatorname{LogNormal}(\log 0.65,0.55^2)`, note: 'The prior and EP-grid posterior are both visible; the first checkpoint has two readings.' },
  { title: 'Run EP at candidate lengths', body: 'The kernel matrix depends nonlinearly on length. The engine places length on a grid and runs a separate EP problem at each candidate, with the same observed readings.', formula: String.raw`K_{ij}(\ell)=\exp\!\left[-\frac{(x_i-x_j)^2}{2\ell^2}\right]`, note: 'Each node on the curve corresponds to an actual converged EP fit.' },
  { title: 'Let evidence weight the candidates', body: 'A length value receives weight from its prior and the EP evidence of the data under that length. The result is a distribution over smoothness, not a selected tuning value.', formula: String.raw`q(\ell\mid D)\propto p(\ell)\,Z_{\rm EP}(D\mid\ell)`, note: 'The plotted posterior masses normalise the nodes’ prior-plus-evidence scores.' },
  { title: 'Carry length uncertainty into the function', body: 'The function values have a joint EP belief at each length. The grid mixture averages those beliefs, so uncertainty in smoothness remains part of the function marginals.', formula: String.raw`q(f\mid D)=\sum_g w_g\,q_{\rm EP}(f\mid D,\ell_g)`, note: 'Switch to Function values to see mixture means and intervals at the observed inputs.' },
  { title: 'Know what eight readings identify', body: 'The posterior length-scale spread contracts as data arrive, but it remains nonzero. Reporting only its mean would hide plausible alternatives with different smoothness.', formula: String.raw`\operatorname{sd}(\ell\mid D)>0`, note: 'Compare the prior and posterior mass curves after all eight readings.' },
] as const
const fmt = (value: number) => value.toFixed(2)
type View = 'length' | 'function'

function GpFigure({ result, frame, note, view, onView }: { result: GpLengthResult | undefined; frame: GpLengthFrame | undefined; note: string; view: View; onView: (view: View) => void }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    if (view === 'length') {
      const nodes = [...frame.nodes].sort((a, b) => a.length - b.length)
      const mass = (scores: number[]) => { const top = Math.max(...scores); const exp = scores.map(score => Math.exp(score - top)); const total = exp.reduce((sum, value) => sum + value, 0); return exp.map(value => value / total) }
      const prior = mass(nodes.map(node => node.logPrior))
      const posterior = mass(nodes.map(node => node.logPrior + node.logEvidence))
      return cartesian([lines([{ x: nodes.map(node => node.length), y: prior, name: 'prior grid mass', colour: 'tab2', width: 2 }, { x: nodes.map(node => node.length), y: posterior, name: 'EP posterior grid mass', colour: 'tab0', width: 2.5 }], { mode })], { mode, figure, x: { label: 'kernel length scale', limits: [0, 5.1] }, y: { label: 'mass per grid node' }, legend: true, tooltip: false })
    }
    return cartesian([
      band([{ x: result.x.slice(0, frame.seen), lower: frame.functionMean.map((v, i) => v - 1.645 * frame.functionSd[i]!), upper: frame.functionMean.map((v, i) => v + 1.645 * frame.functionSd[i]!), name: 'EP-grid function 90% band', colour: 'tab0', opacity: .22, edges: true }], { mode }),
      lines([{ x: result.x.slice(0, frame.seen), y: frame.functionMean, name: 'EP-grid function mean', colour: 'tab0', width: 2.5 }], { mode }),
      points([{ x: result.x.slice(0, frame.seen), y: result.y.slice(0, frame.seen), name: 'noisy readings', colour: 'tab1', size: 7 }], { mode }),
    ], { mode, figure, x: { label: 'observed input x', limits: [-2, 2] }, y: { label: 'latent function value' }, legend: true, tooltip: false })
  }, [result, frame, mode, view])
  return <>
    <div className="journey-controls"><Button variant={view === 'length' ? 'default' : 'outline'} onClick={() => onView('length')}>Length belief</Button><Button variant={view === 'function' ? 'default' : 'outline'} onClick={() => onView('function')}>Function values</Button></div>
    {frame === undefined ? <div className="journey-chart-empty"><span>candidate lengths → EP evidence</span><p>Running the EP grid.</p></div> : <ResponsiveChart aspect={1.4} narrowAspect={1.15} build={build}/>}
    <p className="foundation-observation">{note}</p>
    {frame !== undefined && result !== undefined ? <><div className="evidence-readout"><span>readings <strong>{frame.seen}/8</strong></span><span>length mean <strong>{fmt(frame.lengthMean)}</strong></span><span>length sd <strong>{fmt(frame.lengthSd)}</strong></span><span>EP nodes <strong>{frame.nodes.length}</strong></span><span>converged nodes <strong>{frame.nodes.filter(n => n.converged).length}</strong></span></div><div className="conjugate-data control-data"><span>Observed input → response</span><div>{result.x.map((x, i) => <span key={i} className={i < frame.seen ? 'seen' : ''}>{fmt(x)} → {fmt(result.y[i]!)}</span>)}</div></div></> : null}
  </>
}

const model = source.slice(source.indexOf('const x ='), source.indexOf('function fit(')).trimEnd()
export function GpLengthLab() {
  const run = useStoryRun<GpLengthResult>(() => new Worker(new URL('./gpLength.worker.ts', import.meta.url), { type: 'module' }), 66)
  const [step, setStep] = useState(0)
  const [view, setView] = useState<View>('length')
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) { setStep(index); setView(index === 3 ? 'function' : 'length') } }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); setView(next === 3 ? 'function' : 'length'); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <GpFigure result={run.result} frame={frame} note={current.note} view={view} onView={setView}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter VII · Functions</p><h1>Learning kernel hyperparameters</h1><p>The GP kernel length controls smoothness. Omai runs EP at 25 candidate lengths, weighs their evidence with a log-normal prior, and keeps a distribution over plausible values.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.frames.every(f => f.nodes.every(n => n.converged)) ? 'converged' : 'stopped without convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing GP EP grid'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Five evidence-weighted EP grids as readings arrive.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>How much smoothness do the data actually identify?</h2><p>Compare prior and posterior length-scale mass, then inspect the resulting function belief.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>GP length · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Learning kernel hyperparameters</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>A prior over kernel length</h2><p>A log-normal latent sets the kernel length. Because the covariance matrix depends on it through a custom function, the engine runs EP at each candidate grid value and uses the EP evidence to integrate over length uncertainty.</p></div><div className="model-code"><div className="model-code-title"><span>gpLength.worker.ts · actual model declaration</span><strong>EP-grid GP</strong></div><pre><code>{model.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lesson/gaussian-process-regression">← GP regression</Link><Link to="/lesson/gaussian-process-classification">GP classification →</Link></nav></main>
}
