import { band, cartesian, heatmap, lines, points } from 'omai-render/charts'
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
import type { GpPriorFrame, GpPriorResult } from './gpPrior.worker.ts'
import source from './gpPrior.worker.ts?raw'

const stages = [
  { title: 'Give function values a joint prior', body: 'A Gaussian process assigns a joint Gaussian distribution to values at a finite set of inputs. Nearby values are correlated before any reading arrives; one uncertain vector now represents values across an entire function.', formula: String.raw`f_{1:21}\sim\mathcal N(0,K)`, note: 'No readings yet: the 21 plotted positions share one Gaussian prior belief.' },
  { title: 'The kernel controls which places move together', body: 'The squared-exponential kernel links nearby positions more strongly than distant ones. Open the covariance view to see this structure: a bright diagonal and fading off-diagonal bands.', formula: String.raw`K_{ij}=\exp\!\left[-\frac{(x_i-x_j)^2}{2(0.65)^2}\right]`, note: 'The covariance image is the actual EP matrix after the current readings.' },
  { title: 'One observation changes a neighbourhood', body: 'A noisy measurement near the left side pulls nearby function values toward it. A second reading extends the constraint. Their influence fades with distance because the kernel covariance fades with distance.', formula: String.raw`y_i\mid f_{j_i}\sim\mathcal N(f_{j_i},0.16^2)`, note: 'Each coloured point is an actual measurement; the band shows EP uncertainty in the latent function.' },
  { title: 'Several observations reshape dependence', body: 'A later reading can change an earlier estimate. The posterior covariance also contracts around measured positions and changes between them, even where there is no point.', formula: String.raw`q_{\rm EP}(f_{1:21})=\mathcal N(\mu,\Sigma)`, note: 'Switch to covariance to inspect the 21-by-21 posterior uncertainty.' },
  { title: 'Read a distribution over functions', body: 'With five readings, the mean is just one summary. The filled band shows many possible function values at every grid position. Uncertainty widens between distant observations and toward the edges.', formula: String.raw`f(x_j)\mid D\approx\mathcal N(\mu_j,\Sigma_{jj})`, note: 'This is a finite GP on a grid; connecting the points does not infer extra off-grid values.' },
] as const
const fmt = (value: number) => value.toFixed(2)
type View = 'function' | 'covariance'

function GpFigure({ result, frame, note, view, onView }: { result: GpPriorResult | undefined; frame: GpPriorFrame | undefined; note: string; view: View; onView: (view: View) => void }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    if (view === 'covariance') {
      return cartesian([heatmap(frame.covariance.map(row => [...row]), { x: [...result.grid], y: [...result.grid], mode, smooth: 'cells', ramp: 'rdbu', centre: 0, label: 'EP function covariance', colourBar: true })], { mode, figure, x: { label: 'input position' }, y: { label: 'input position' }, tooltip: false })
    }
    const sd = frame.covariance.map((row, i) => Math.sqrt(Math.max(0, row[i]!)))
    return cartesian([
      band([{ x: result.grid, lower: frame.mean.map((v, i) => v - 1.645 * sd[i]!), upper: frame.mean.map((v, i) => v + 1.645 * sd[i]!), name: 'EP function 90% band', colour: 'tab0', opacity: .22, edges: true }], { mode }),
      lines([{ x: result.grid, y: frame.mean, name: 'EP function mean', colour: 'tab0', width: 2.5 }], { mode }),
      points([{ x: result.observedX.slice(0, frame.seen), y: result.observedY.slice(0, frame.seen), name: 'noisy readings', colour: 'tab1', size: 7 }], { mode }),
    ], { mode, figure, x: { label: 'input x', limits: [-2.1, 2.1] }, y: { label: 'function value' }, legend: true, tooltip: false })
  }, [result, frame, mode, view])
  return <>
    <div className="journey-controls"><Button variant={view === 'function' ? 'default' : 'outline'} onClick={() => onView('function')}>Function</Button><Button variant={view === 'covariance' ? 'default' : 'outline'} onClick={() => onView('covariance')}>Covariance</Button></div>
    {frame === undefined ? <div className="journey-chart-empty"><span>kernel → joint function belief</span><p>Running EP on the finite Gaussian process.</p></div> : <ResponsiveChart aspect={1.4} narrowAspect={1.15} build={build}/>}
    <p className="foundation-observation">{note}</p>
    {frame !== undefined && result !== undefined ? <><div className="evidence-readout"><span>readings <strong>{frame.seen}/5</strong></span><span>uncertainty at centre <strong>{fmt(Math.sqrt(frame.covariance[10]![10]!))}</strong></span><span>EP sweeps <strong>{frame.sweeps}</strong></span><span>converged <strong>{frame.converged ? 'yes' : 'no'}</strong></span></div><div className="conjugate-data control-data"><span>Observed input → response</span><div>{result.observedX.map((x, i) => <span key={i} className={i < frame.seen ? 'seen' : ''}>{fmt(x)} → {fmt(result.observedY[i]!)}</span>)}</div></div></> : null}
  </>
}

const model = source.slice(source.indexOf('const grid ='), source.indexOf('function fit(')).trimEnd()
export function GpPriorLab() {
  const run = useStoryRun<GpPriorResult>(() => new Worker(new URL('./gpPrior.worker.ts', import.meta.url), { type: 'module' }), 64)
  const [step, setStep] = useState(0)
  const [view, setView] = useState<View>('function')
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) { setStep(index); setView(index === 1 || index === 3 ? 'covariance' : 'function') } }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); setView(next === 1 || next === 3 ? 'covariance' : 'function'); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <GpFigure result={run.result} frame={frame} note={current.note} view={view} onView={setView}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter VII · Functions</p><h1>Functions from a Gaussian process</h1><p>Instead of choosing a fixed collection of basis features, put a correlated Gaussian belief over function values themselves. EP updates all 21 positions together as noisy observations arrive.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.frames.every(f => f.converged) ? 'converged' : 'stopped without convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing GP EP'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Five EP states from no readings through five readings.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>What does it mean to put a probability distribution over a function?</h2><p>Inspect the evolving function and its covariance as evidence arrives.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Finite GP · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Functions from a Gaussian process</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>A dense Gaussian latent function</h2><p>The squared-exponential covariance is fixed at 21 grid points. Each reading looks up one latent value. The EP posterior is a joint Gaussian over the full function vector, and the figure reads its actual mean and covariance.</p></div><div className="model-code"><div className="model-code-title"><span>gpPrior.worker.ts · actual model declaration</span><strong>Finite GP</strong></div><pre><code>{model.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lesson/a-single-nonlinear-neuron">← A single nonlinear neuron</Link><Link to="/lesson/gaussian-process-regression">Gaussian process regression →</Link></nav></main>
}
