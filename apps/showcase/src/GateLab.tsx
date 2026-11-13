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
import type { GateResult } from './gate.worker.ts'
import source from './gate.worker.ts?raw'

const steps=[
  {title:'Name the hidden cause',body:'A switch chooses one of two sources for a reading. Before seeing the value, source B has probability 0.4 and source A has probability 0.6. The switch itself is not observed.',formula:String.raw`z\sim\operatorname{Bernoulli}(0.4)`,note:'The two prior probabilities belong to the hidden choice, not to the reading axis.'},
  {title:'Give each choice a consequence',body:'If source A is active, readings cluster near −1.5. If B is active, they cluster near 1.5. The gate connects the same observed reading to a different likelihood under each possible hidden state.',formula:String.raw`y\mid z=0\sim\mathcal N(-1.5,1)\qquad y\mid z=1\sim\mathcal N(1.5,1)`,note:'The two curves are conditional models for a possible reading.'},
  {title:'Observe one reading',body:'The actual reading is 1.2. It lies near B’s centre and far from A’s centre, but it is possible under either distribution. The vertical marker locates the observed datum.',formula:String.raw`y=1.2`,note:'The observation is evidence about the source; it does not reveal the source directly.'},
  {title:'Weight the explanations',body:'Bayes’ rule multiplies each source’s prior probability by the likelihood of the observed value under that source. Their relative heights determine the posterior odds.',formula:String.raw`P(z=k\mid y)\propto P(z=k)\,p(y\mid z=k)`,note:'The displayed weighted curves show each branch’s contribution to the marginal reading model.'},
  {title:'Read the hidden-state posterior',body:'Normalising the two weights gives a probability for each possible source. Omai’s EP gate returns a discrete belief; compare it with the two-state exact calculation.',formula:String.raw`P(z=1\mid y)=\frac{0.4\,p(y\mid z=1)}{0.6\,p(y\mid z=0)+0.4\,p(y\mid z=1)}`,note:'The switch is a hidden explanation, not another continuous parameter to fit.'},
] as const
const modelSource=source.slice(source.indexOf("const model=defineModel"),source.indexOf("say('Running EP"))
const fmt=(n:number|undefined)=>n===undefined?'—':n.toFixed(3)

function GateFigure({result,step}:{result:GateResult;step:number}) {
  const mode=useColourMode()
  const build=useCallback((figure:Figure)=>{
    const x=[...result.grid]
    const weighted=step>=3
    const curves=[{x,y:result.left.map(v=>v*(weighted?1-result.priorRight:1)),name:weighted?'source A × prior':'source A',colour:'tab0',width:2.7},{x,y:result.right.map(v=>v*(weighted?result.priorRight:1)),name:weighted?'source B × prior':'source B',colour:'tab1',width:2.7}]
    const top=Math.max(...curves.flatMap(c=>c.y))
    return cartesian([lines(curves,{mode}),...(step>=2?[points([{x:[result.observed],y:[top*.04],name:'observed reading',colour:'fg',size:15}],{mode})]:[])],{mode,figure,x:{label:'possible reading y',limits:[x[0]??-5,x.at(-1)??5]},y:{show:false,limits:[0,top*1.12]},legend:true,tooltip:false})
  },[result,step,mode])
  return <ResponsiveChart aspect={1.6} narrowAspect={1.1} build={build}/>
}

function GateVisual({result,step}:{result:GateResult|undefined;step:number}) {
  return <>{result===undefined?<div className="journey-chart-empty"><span>z → y</span><p>Preparing the gate calculation.</p></div>:<GateFigure result={result} step={step}/>}<p className="foundation-observation">{steps[step]?.note}</p>{result!==undefined?<div className="gate-probabilities"><div><span>Before reading · A {fmt(1-result.priorRight)} · B {fmt(result.priorRight)}</span><div className="gate-probability" aria-hidden="true"><span style={{width:`${(1-result.priorRight)*100}%`}}/><span style={{width:`${result.priorRight*100}%`}}/></div></div><div><span>After reading · EP · A {fmt(1-result.epRight)} · B {fmt(result.epRight)}</span><div className="gate-probability" aria-hidden="true"><span style={{width:`${(1-result.epRight)*100}%`}}/><span style={{width:`${result.epRight*100}%`}}/></div></div><small>Exact P(B | y) = {fmt(result.exactRight)} · EP difference = {fmt(Math.abs(result.exactRight-result.epRight))}</small></div>:null}</>
}

export function GateLab(){
  const run=useStoryRun<GateResult>(()=>new Worker(new URL('./gate.worker.ts',import.meta.url),{type:'module'}),15)
  const [step,setStep]=useState(0)
  const [expanded,setExpanded]=useState(false)
  const sections=useRef<(HTMLElement|null)[]>([])
  useEffect(()=>{run.start()},[run.start])
  useEffect(()=>{const observer=new IntersectionObserver(entries=>{const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>Math.abs(a.boundingClientRect.top-innerHeight*.38)-Math.abs(b.boundingClientRect.top-innerHeight*.38))[0];const i=visible===undefined?-1:sections.current.indexOf(visible.target as HTMLElement);if(i>=0)setStep(i)},{rootMargin:'-22% 0px -55% 0px'});sections.current.forEach(s=>{if(s!==null)observer.observe(s)});return()=>observer.disconnect()},[])
  const go=(i:number)=>{const n=Math.max(0,Math.min(4,i));setStep(n);sections.current[n]?.scrollIntoView({behavior:'smooth',block:'start'})}
  const current=steps[step]??steps[0]
  const progress=run.phase==='done'?100:run.phase==='running'?run.status==='Defining a hidden switch and its branches'?20:run.status==='Running EP on the discrete gate'?60:run.status==='Checking the two possible explanations'?85:5:0
  return <main className="lab-page gate-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter II · Lesson 15 of 100</p><h1>Discrete gates and switches</h1><p>One hidden choice decides which observation model applies. Follow how a single reading changes the probabilities of two competing causes.</p><div className="lab-preparation"><div><span role="status">{run.phase==='done'?`Ready · EP ${run.result?.converged?'converged':'stopped'}`:run.phase==='error'?run.error:run.status||'Preparing the gate model'}</span></div><Progress value={progress} aria-label="Computation preparation"/><small>{run.phase==='done'?`EP P(B | y) ${fmt(run.result?.epRight)} · exact ${fmt(run.result?.exactRight)}`:'Running the hidden-switch model'}</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>Which source produced the reading?</h2><p>Observed y = 1.2. Source A predicts readings near −1.5; source B predicts readings near 1.5.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{steps.map((item,i)=><section key={item.title} ref={el=>{sections.current[i]=el}} className={`journey-step ${step===i?'active':''}`} role="button" tabIndex={0} aria-current={step===i?'step':undefined} onClick={()=>go(i)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(i)}}}><div className="journey-step-number">{String(i+1).padStart(2,'0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Hidden source · step {step+1} of 5</span><strong>{current.title}</strong></div><GateVisual result={run.result} step={step}/><div className="journey-controls"><Button variant="outline" onClick={()=>go(step-1)} disabled={step===0}>← Previous</Button><Button variant="outline" onClick={()=>go(step+1)} disabled={step===4}>Next →</Button><Button onClick={()=>setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Discrete gates and switches</DialogTitle><DialogDescription>Step {step+1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step+1} · hidden choice</p><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={()=>setStep(n=>Math.max(0,n-1))} disabled={step===0}>← Previous</Button><Button onClick={()=>setStep(n=>Math.min(4,n+1))} disabled={step===4}>Next →</Button></div></div><Card className="foundation-dialog-figure"><GateVisual result={run.result} step={step}/></Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>A gate in code</h2><p>The hidden Bernoulli variable chooses one of two normal observation models. The worker binds the reading and runs EP on the model.</p></div><div className="model-code"><div className="model-code-title"><span>gate.worker.ts · actual model declaration</span><strong>Two possible sources</strong></div><pre><code>{modelSource.split('\n').map((line,i)=><span className="model-code-line" key={i}><span className="model-code-number">{String(i+1).padStart(2,'0')}</span>{highlight(line).map((token,j)=><span key={j} className={token.kind===undefined?undefined:`tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lab/factor/14">← Ordinal observations</Link><Link to="/lab/joint/16">Next: joint messages →</Link></nav></main>
}
