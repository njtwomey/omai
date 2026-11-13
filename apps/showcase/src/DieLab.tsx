import { useEffect, useRef, useState } from 'react'
import { Link } from './kit/LessonLink.tsx'
import { highlight } from '../../site/src/shell/highlight.ts'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from './components/ui/dialog.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { DieFrame, DieResult } from './die.worker.ts'
import source from './die.worker.ts?raw'

const steps = [
  { title: 'Start with three linked chances', body: 'A three-outcome spinner has unknown probabilities for A, B and C. They live on a triangle because each probability is nonnegative and all three sum to one. The uniform Dirichlet prior treats every point in that triangle equally.', formula: String.raw`(p_A,p_B,p_C)\sim\operatorname{Dirichlet}(1,1,1)`, note: 'Each point in the triangle is a possible triplet of probabilities.' },
  { title: 'One A changes all three', body: 'Observing A increases its concentration. Its expected share rises while both other expected shares fall, even though B and C have not been observed. The simplex constraint couples them.', formula: String.raw`p(\mathbf p\mid A)\propto p_A\,p(\mathbf p)`, note: 'The darker area moves towards the A corner.' },
  { title: 'Read four outcomes', body: 'The first four observations are A, C, B and A. Their counts become posterior concentrations. A has been seen twice, so the distribution leans towards A but still covers a broad region.', formula: String.raw`\boldsymbol\alpha_{\mathrm{post}}=(1+n_A,1+n_B,1+n_C)`, note: 'The count sequence is visible below the triangle.' },
  { title: 'See dependence, not three separate coins', body: 'Nine outcomes make the joint distribution more concentrated. A rise in p_A must be balanced by a fall in at least one other share. The negative A–B correlation below is a property of the joint EP Dirichlet belief.', formula: String.raw`\operatorname{Cov}(p_A,p_B\mid y)=-\frac{\alpha_A\alpha_B}{\alpha_0^2(\alpha_0+1)}`, note: 'The triangle shows joint density; separate Beta curves would hide this dependence.' },
  { title: 'Predict the next face', body: 'Fifteen observations produce a posterior over all possible probability vectors. The posterior predictive chance of the next face is the corresponding Dirichlet mean, while the triangle retains uncertainty about the vector itself.', formula: String.raw`P(y_{n+1}=k\mid y_{1:n})=\mathbb E[p_k\mid y]=\frac{\alpha_k}{\alpha_0}`, note: 'The three predictive probabilities sum to one.' },
] as const
const labels = ['A', 'B', 'C'] as const
const fmt = (x: number | undefined) => x === undefined || !Number.isFinite(x) ? '—' : x.toFixed(3)

function Simplex({ frame }: { frame: DieFrame }) {
  const n = 27
  const alpha = frame.alpha
  const cells = Array.from({ length: n - 1 }, (_, a) => Array.from({ length: n - a - 1 }, (_, b) => {
    const pA = (a + .5) / n
    const pB = (b + .5) / n
    const pC = 1 - pA - pB
    return { pA, pB, pC, value: pA ** (alpha[0]! - 1) * pB ** (alpha[1]! - 1) * pC ** (alpha[2]! - 1) }
  })).flat()
  const max = Math.max(...cells.map(cell => cell.value))
  const point = (a: number, b: number, c: number) => ({ x: 42 * a + 318 * b + 180 * c, y: 280 * a + 280 * b + 40 * c })
  const mean = point(frame.means[0]!, frame.means[1]!, frame.means[2]!)
  return <svg className="die-simplex" viewBox="0 0 360 320" role="img" aria-label={`Joint Dirichlet posterior after ${frame.seen} observations; predictive probabilities A ${fmt(frame.means[0])}, B ${fmt(frame.means[1])}, C ${fmt(frame.means[2])}`}><path d="M42 280 L318 280 L180 40 Z" fill="none" stroke="var(--showcase-line)" strokeWidth="2"/>{cells.map((cell, i) => { const p = point(cell.pA, cell.pB, cell.pC); const opacity = .08 + .83 * Math.sqrt(cell.value / max); return <circle key={i} cx={p.x} cy={p.y} r="4.8" fill="var(--showcase-teal)" opacity={opacity}/> })}<circle cx={mean.x} cy={mean.y} r="7" fill="var(--showcase-ink)" stroke="var(--wb-bg)" strokeWidth="2"/><text x="24" y="303">A</text><text x="320" y="303">B</text><text x="174" y="27">C</text></svg>
}

function DieVisual({ result, step }: { result: DieResult | undefined; step: number }) {
  const frame = result?.frames[step]
  return <>{frame === undefined ? <div className="journey-chart-empty"><span>△</span><p>Calculating the joint posterior.</p></div> : <Simplex frame={frame}/>}<p className="foundation-observation">{steps[step]?.note}</p>{frame !== undefined ? <><div className="die-predictions">{labels.map((label, i) => <div key={label}><span>next {label}</span><strong>{fmt(frame.means[i])}</strong><div style={{ width: `${(frame.means[i] ?? 0) * 100}%` }}/></div>)}</div><div className="evidence-readout"><span>observed <strong>{frame.seen} / 15</strong></span><span>corr(A, B) <strong>{fmt(frame.correlationAB)}</strong></span><span>max EP gap <strong>{fmt(result?.maxError)}</strong></span></div><div className="conjugate-data control-data"><span>Observed outcome sequence</span><div>{result?.values.map((value, i) => <span className={i < frame.seen ? 'seen' : ''} key={i}>{labels[value]}</span>)}</div></div></> : null}</>
}

const modelSource = source.slice(source.indexOf('const model = defineModel'), source.indexOf('function exact')).trimEnd()
function ModelSource() { return <div className="model-code"><div className="model-code-title"><span>die.worker.ts · actual model declaration</span><strong>One Dirichlet vector and categorical observations</strong></div><pre><code>{modelSource.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div> }

export function DieLab() {
  const run = useStoryRun<DieResult>(() => new Worker(new URL('./die.worker.ts', import.meta.url), { type: 'module' }), 24)
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) setStep(index) }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const current = steps[step] ?? steps[0]
  const visual = <DieVisual result={run.result} step={step}/>
  const progressMatch = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : progressMatch === null ? 4 : Math.round(5 + 90 * (Number(progressMatch[1]) - 1) / Number(progressMatch[2]))
  return <main className="lab-page die-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter III · Lesson 24 of 100</p><h1>Learning the probabilities of a die</h1><p>Move from a one-dimensional probability to a distribution over three probabilities constrained to sum to one. The triangle shows the joint posterior, while the readouts give predictive probabilities.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.converged ? 'converged' : 'stopped'}` : run.phase === 'error' ? run.error : run.status || 'Preparing the model'}</span><Progress value={progress} aria-label="Computation preparation"/><small>{run.phase === 'done' ? 'The joint posterior and predictive means are ready.' : 'Updating after observed outcomes.'}</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>What does one face teach us about the others?</h2><p>Three outcomes, one shared probability vector.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{steps.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Joint probability space · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Learning the probabilities of a die</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step + 1} · joint probabilities</p><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => setStep(n => Math.max(0, n - 1))} disabled={step === 0}>← Previous</Button><Button onClick={() => setStep(n => Math.min(4, n + 1))} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>One vector, not three unrelated scalars</h2><p>The model declares a Dirichlet latent vector. Every categorical observation refers to that vector, so the three probabilities remain coupled throughout inference.</p></div><ModelSource/></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lab/evidence/23">← Which alternative is better?</Link><Link to="/lab/measurement/25">Next: measuring a quantity →</Link></nav></main>
}
