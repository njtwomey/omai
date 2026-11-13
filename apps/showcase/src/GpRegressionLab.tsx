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
import type { GpRegressionFrame, GpRegressionResult } from './gpRegression.worker.ts'
import source from './gpRegression.worker.ts?raw'

const stages = [
  { title: 'Start with an unseen input', body: 'The previous lesson inferred function values at a fixed grid. Regression asks for a prediction at an arbitrary new x, including places where no latent variable was explicitly fitted.', formula: String.raw`p(f_*\mid D),\qquad x_*\notin X_{\rm train}`, note: 'The curve is evaluated at 121 new input positions, not just the five latent training positions.' },
  { title: 'Transfer information through the kernel', body: 'The GP prior says how a new value co-varies with the five training positions. The EP posterior over those training values supplies the information to transfer.', formula: String.raw`\mathbb E_q[f_*]=k_*^\mathsf T K^{-1}\mu_q`, note: 'After one reading, the mean moves mostly near that reading.' },
  { title: 'Retain uncertainty at the new position', body: 'Prediction must include uncertainty left after knowing the training values and uncertainty in the EP belief about those values. Both terms matter between observations.', formula: String.raw`\operatorname{Var}_q(f_*)=k_{**}-k_*^\mathsf T K^{-1}k_*+(K^{-1}k_*)^\mathsf T\Sigma_q(K^{-1}k_*)`, note: 'The darker filled band is the latent function interval.' },
  { title: 'A future reading is noisier than the function', body: 'A measured response includes new observation noise even if the underlying function is well known. The wider band adds the known noise variance to the latent predictive variance.', formula: String.raw`\operatorname{Var}(y_*\mid D)=\operatorname{Var}_q(f_*)+0.16^2`, note: 'Compare the two nested 90% bands near a measured input.' },
  { title: 'Predict inside and beyond the data', body: 'After all five readings, uncertainty is narrow near them. Beyond the outer points it grows back toward the prior, because the kernel connects distant inputs only weakly.', formula: String.raw`k(x_*,x_i)\longrightarrow 0\quad\text{as }|x_*-x_i|\longrightarrow\infty`, note: 'The predictions are derived from the actual joint EP belief over the five training values.' },
] as const
const fmt = (value: number) => value.toFixed(2)
function GpFigure({ result, frame, note }: { result: GpRegressionResult | undefined; frame: GpRegressionFrame | undefined; note: string }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    return cartesian([
      band([{ x: result.grid, lower: frame.mean.map((v, i) => v - 1.645 * frame.observedSd[i]!), upper: frame.mean.map((v, i) => v + 1.645 * frame.observedSd[i]!), name: 'future reading 90% band', colour: 'tab1', opacity: .12, edges: false }], { mode }),
      band([{ x: result.grid, lower: frame.mean.map((v, i) => v - 1.645 * frame.latentSd[i]!), upper: frame.mean.map((v, i) => v + 1.645 * frame.latentSd[i]!), name: 'latent function 90% band', colour: 'tab0', opacity: .23, edges: true }], { mode }),
      lines([{ x: result.grid, y: frame.mean, name: 'EP predictive mean', colour: 'tab0', width: 2.5 }], { mode }),
      points([{ x: result.observedX.slice(0, frame.seen), y: result.observedY.slice(0, frame.seen), name: 'noisy readings', colour: 'tab1', size: 7 }], { mode }),
    ], { mode, figure, x: { label: 'new input x', limits: [-2.4, 2.4] }, y: { label: 'predicted response' }, legend: true, tooltip: false })
  }, [result, frame, mode])
  return <>
    {frame === undefined ? <div className="journey-chart-empty"><span>EP training belief → prediction</span><p>Running GP regression with EP.</p></div> : <ResponsiveChart aspect={1.4} narrowAspect={1.15} build={build}/>}
    <p className="foundation-observation">{note}</p>
    {frame !== undefined && result !== undefined ? <><div className="evidence-readout"><span>readings <strong>{frame.seen}/5</strong></span><span>latent sd at x=0 <strong>{fmt(frame.latentSd[60]!)}</strong></span><span>future reading sd <strong>{fmt(frame.observedSd[60]!)}</strong></span><span>EP sweeps <strong>{frame.sweeps}</strong></span><span>converged <strong>{frame.converged ? 'yes' : 'no'}</strong></span></div><div className="conjugate-data control-data"><span>Observed input → response</span><div>{result.observedX.map((x, i) => <span key={i} className={i < frame.seen ? 'seen' : ''}>{fmt(x)} → {fmt(result.observedY[i]!)}</span>)}</div></div></> : null}
  </>
}

const model = source.slice(source.indexOf('const observedX ='), source.indexOf('function fit(')).trimEnd()
export function GpRegressionLab() {
  const run = useStoryRun<GpRegressionResult>(() => new Worker(new URL('./gpRegression.worker.ts', import.meta.url), { type: 'module' }), 65)
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) setStep(index) }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <GpFigure result={run.result} frame={frame} note={current.note}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter VII · Functions</p><h1>Gaussian process regression</h1><p>Infer a joint EP belief over five training function values, then use the GP kernel to predict at 121 new inputs. Compare uncertainty about the latent function with uncertainty about a future noisy reading.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.frames.every(f => f.converged) ? 'converged' : 'stopped without convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing GP predictive EP'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Five EP fits, followed by GP predictive propagation from each returned belief.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>What can the fitted function say at an unobserved input?</h2><p>The kernel carries the EP training belief to new positions, while measurement noise adds uncertainty.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>GP prediction · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Gaussian process regression</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>EP training belief to new-input predictions</h2><p>The latent vector contains five training function values. EP updates its joint Gaussian belief; the displayed predictive mean and both bands are calculated from that belief and the fixed kernel, including the uncertainty that remains between the training positions.</p></div><div className="model-code"><div className="model-code-title"><span>gpRegression.worker.ts · actual model declaration</span><strong>GP regression model</strong></div><pre><code>{model.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lesson/functions-from-a-gaussian-process">← Functions from a GP</Link><Link to="/lesson/learning-kernel-hyperparameters">Learning kernel hyperparameters →</Link></nav></main>
}
