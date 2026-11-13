import { ModelRunReplay } from 'omai-render/react'
import { useEffect, useRef, useState } from 'react'
import { Link } from './kit/LessonLink.tsx'
import { highlight } from '../../site/src/shell/highlight.ts'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from './components/ui/dialog.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { Result } from './stories/how-expectation-propagation-works/compute.ts'
import engineSource from '../../../packages/engine/src/lib/message-passing/algorithms/clutter.ts?raw'

const modelSource = engineSource.slice(engineSource.indexOf('const density ='), engineSource.indexOf('/** The factor graph')).trimEnd() + '\n\n' + engineSource.slice(engineSource.indexOf('export function clutterGraph'), engineSource.indexOf('/** The exact posterior')).trimEnd()
const codeLines = modelSource.split('\n')
const stages = [
  { title: 'Name the unknown', body: 'The model has one latent location x. A broad Gaussian prior describes what we know before reading the six measurements. Every later factor connects back to this same unknown.', formula: String.raw`p(x)=\mathcal N(x;0,\sigma_0^2)`, focus: 'variables:', data: 'The prior is one factor in the graph, not an answer selected in advance.' },
  { title: 'Define one ambiguous observation', body: 'Each observed value can be signal near x or unrelated clutter. The likelihood is a mixture. Its log density is evaluated numerically because one Gaussian site cannot represent it exactly.', formula: String.raw`f_i(x)=(1-w)\mathcal N(y_i;x,1)+w\mathcal N(y_i;0,a)`, focus: 'const logLikelihood', data: 'The readings are visible below. Their hidden signal/clutter labels are withheld from inference.' },
  { title: 'Connect the factors', body: 'The compiler receives a prior factor and one clutter factor for each observed reading. They all share x. That shared variable is why a message from any reading can affect the belief seen by every other factor.', formula: String.raw`p(x,y_{1:6})=p(x)\prod_{i=1}^{6}f_i(x)`, focus: '...problem.ys.map', data: 'One central variable and seven surrounding factors make the dependency concrete.' },
  { title: 'Follow a sweep', body: 'A sweep visits the factors in a schedule. Each update removes an old site, applies the real factor to a cavity, matches moments, and sends a replacement message. Use the graph scrubber to inspect the recorded messages and belief after each update.', formula: String.raw`q_{\setminus i}\to\hat p_i\to q_{\mathrm{new}}\to t_i^{\mathrm{new}}`, focus: 'numericOperator({', data: 'The replay uses the recorded engine run. Its numbers are never interpolated between invented inference states.' },
  { title: 'Read the whole model', body: 'The approximation at x is the product of the active sites. A site is local; the belief is global. Once one site changes, the next factor receives a different cavity. This repeated exchange is the engine of EP.', formula: String.raw`q(x)\propto t_0(x)\prod_{i=1}^{6}t_i(x)`, focus: 'return compileGraph(', data: 'The run status and sweep count below describe what happened for this seed.' },
] as const

const fmt = (n: number) => n.toFixed(3)

function ModelCode({ step, expanded = false }: { step: number; expanded?: boolean }) {
  const focus = stages[step]?.focus ?? stages[0].focus
  const pre = useRef<HTMLPreElement>(null)
  useEffect(() => {
    const active = pre.current?.querySelector<HTMLElement>('.model-code-line.highlight')
    if (active !== undefined && active !== null && pre.current !== null) pre.current.scrollTop = Math.max(0, active.offsetTop - pre.current.offsetTop - 48)
  }, [focus])
  return <div className={`model-code ${expanded ? 'expanded' : ''}`}><div className="model-code-title"><span>omai-engine · message-passing/algorithms/clutter.ts</span><strong>Actual model definition · {stages[step]?.title}</strong></div><pre ref={pre}><code>{codeLines.map((line,i)=><span key={i} className={`model-code-line ${line.includes(focus) ? 'highlight' : ''}`}><span className="model-code-number">{String(i+1).padStart(2,'0')}</span>{highlight(line).map((token,j)=><span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div>
}

function ModelGraphic({ result, expanded = false, step }: { result: Result | undefined; expanded?: boolean; step: number }) {
  const startAt = step <= 3 ? 'first' : 'last'
  return <div className="model-composition-visual"><Card className="model-graph-card"><div className="model-graph-heading"><span>Factor graph · recorded EP messages</span><strong>{result?.points.length ?? 6} observations → one location</strong></div>{result === undefined ? <div className="journey-chart-empty"><span>f → x</span><p>Preparing the factor graph and its recorded states.</p></div> : <ModelRunReplay key={`${expanded}-${startAt}`} record={result.record} startAt={startAt} tex width={expanded?1050:780} rankSep={expanded?90:65}/>}<div className="model-factor-data"><span>prior → x</span>{result?.points.map((p,i)=><span key={i}>reading {i+1}: {fmt(p)}</span>)}</div></Card><ModelCode step={step} expanded={expanded}/></div>
}

export function EpLab() {
  const run = useStoryRun<Result>(() => new Worker(new URL('./stories/how-expectation-propagation-works/worker.ts', import.meta.url), { type: 'module' }), 37)
  const [step,setStep] = useState(0)
  const [expanded,setExpanded] = useState(false)
  useEffect(() => { run.start() }, [run.start])
  const progress = run.phase === 'done' ? 100 : run.phase === 'running' ? ({ 'Making the measurements': 12, 'Passing messages, one factor at a time': 40, 'Reading one update in detail': 68, 'Reading the beliefs sweep by sweep': 88 } as Record<string,number>)[run.status] ?? 5 : 0
  const current = stages[step] ?? stages[0]
  const previous = () => setStep(n=>Math.max(0,n-1))
  const next = () => setStep(n=>Math.min(stages.length-1,n+1))
  return <main className="lab-page ep-model-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter I · Lesson 07 of 10</p><h1>One complete EP update</h1><p>The earlier lessons took a message apart. Here is the model that gives those messages somewhere to go: one hidden location, a prior, and six ambiguous observations. The graph shows how each factor contributes to a shared belief.</p><div className="lab-preparation"><div><span role="status">{run.phase === 'done' ? `Ready · ${run.result?.settled?'converged':'stopped'} after ${run.result?.sweeps ?? 0} sweeps` : run.phase === 'error' ? run.error : run.status || 'Starting the inference worker'}</span></div><Progress value={progress} aria-label="Computation preparation"/><small>{run.phase === 'done' ? 'Graph and source are ready to inspect.' : 'Running the model and recording each factor update.'}</small></div></div>
    <div className="model-context"><p className="eyebrow">The data that enter the model</p><div>{run.result?.points.map((p,i)=><span key={i}>{fmt(p)}</span>) ?? <span>Six readings will appear when the worker finishes.</span>}</div><p>The generator retains the hidden labels for explanation; the EP model receives only these readings.</p></div>
    <section className="model-composition"><div className="model-composition-copy"><p className="eyebrow">Model → factors → messages → belief</p><h2>Where do the messages come from?</h2><p>The same x appears in every factor. Follow the steps below to connect the model definition with the graph and the recorded sweep. All explanatory text is available now; selecting a step changes only the graphic and highlighted source.</p><div className="model-composition-steps">{stages.map((item,i)=><Button key={item.title} type="button" variant="ghost" className={step===i?'active':''} onClick={()=>setStep(i)}><span>0{i+1}</span><strong>{item.title}</strong><small>{item.body}</small></Button>)}</div><div className="model-selected-explanation"><h3>{current.title}</h3><p>{current.data}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div></div><div className="journey-controls"><Button variant="outline" onClick={previous} disabled={step===0}>← Previous</Button><Button variant="outline" onClick={next} disabled={step===stages.length-1}>Next →</Button></div></div><div><div className="model-expand-row"><Button variant="outline" onClick={()=>setExpanded(true)}>⛶ Expand graph and source</Button></div><ModelGraphic result={run.result} step={step}/></div></section>
    <Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="model-dialog"><div className="model-dialog-head"><div><DialogTitle>One complete EP update</DialogTitle><DialogDescription>Step {step+1} of {stages.length} · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step+1} · model walkthrough</p><h2>{current.title}</h2><p>{current.body}</p><p>{current.data}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={previous} disabled={step===0}>← Previous</Button><Button onClick={next} disabled={step===stages.length-1}>Next →</Button></div></div><ModelGraphic result={run.result} expanded step={step}/></div></DialogContent></Dialog>
    <nav className="journey-next" aria-label="Continue learning"><Link to="/lab/ep/6" className="back-link">← The outgoing message</Link><Link to="/lab/conjugate/8">Next: a coin observation →</Link></nav>
  </main>
}
