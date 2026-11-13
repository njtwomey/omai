import { runEp } from 'omai-engine/probprog/ep'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { serveStory } from './kit/protocol.ts'

export interface GateResult {
  readonly grid: readonly number[]
  readonly left: readonly number[]
  readonly right: readonly number[]
  readonly observed: number
  readonly priorRight: number
  readonly exactRight: number
  readonly epRight: number
  readonly converged: boolean
  readonly leftEvidence: number
  readonly rightEvidence: number
}

const bell = (x:number,mean:number,sd:number) => Math.exp(-.5*((x-mean)/sd)**2)/(sd*Math.sqrt(2*Math.PI))

function compute(_seed:number,say:(status:string)=>void):GateResult {
  const observed=1.2
  const priorRight=.4
  say('Defining a hidden switch and its branches')
  const model=defineModel('two possible sources',m=>{
    const source=m.latent('source',d.bernoulli({probs:priorRight}))
    m.observe('reading',d.gate(source,[d.normal(-1.5,1),d.normal(1.5,1)]),m.data('reading',{role:'response'}))
  })
  say('Running EP on the discrete gate')
  const fit=runEp(model.bind({reading:observed}),{light:true,quantities:[{name:'source',label:'source B',support:'unit'}]})
  if(fit.status!=='ran') throw new Error(`EP did not run: ${fit.reason}`)
  const epRight=fit.beliefs['source']?.mean
  if(epRight===undefined) throw new Error('No belief returned for the hidden switch')
  say('Checking the two possible explanations')
  const leftEvidence=bell(observed,-1.5,1)
  const rightEvidence=bell(observed,1.5,1)
  const exactRight=priorRight*rightEvidence/((1-priorRight)*leftEvidence+priorRight*rightEvidence)
  const grid=Array.from({length:301},(_,i)=>-5+i*.035)
  return {grid,left:grid.map(x=>bell(x,-1.5,1)),right:grid.map(x=>bell(x,1.5,1)),observed,priorRight,exactRight,epRight,converged:fit.converged,leftEvidence,rightEvidence}
}

serveStory(self,compute)
