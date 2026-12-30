// Crossing pedestrian test, with independently moving actors in vehicle coordinates.
import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--enable-gpu']});
try {
  const page=await browser.newPage();
  page.on('pageerror',e=>console.error(e.message));
  page.on('console',m=>{if(m.type()==='error')console.error(m.text().slice(0,500))});
  await page.goto('http://127.0.0.1:'+(process.env.RV_PORT||5189)+'/capture.html');
  console.log(await page.evaluate(async()=>{
    const {DriveScene}=await import('/src/scene.js');
    const {Simulation}=await import('/src/simulation.js');
    const {captureClips}=await import('/src/capture-reality.js');
    const render=DriveScene.prototype.render,step=Simulation.prototype.step;
    const pending=new WeakMap();
    Simulation.prototype.step=function(...args){
      for(const [actor,old] of pending.get(this)??[])Object.assign(actor,old);
      pending.delete(this);
      return step.apply(this,args);
    };
    DriveScene.prototype.render=function(...args){
      const sim=this.sim,v=sim.player,c=Math.cos(v.heading),s=Math.sin(v.heading),t=sim.time;
      if(!pending.has(sim)){
        const base=[];
        const targets=[[5.1-.68*t,9.5-.2*t],[3.5,-6+.76*t],[-2.2,9-1.14*t],[-3.6,-10+1.25*t]];
        targets.forEach(([r,f],i)=>{
          const p=sim.pedestrians[i];
          if(!p)throw Error('Missing pedestrian');
          base.push([p,{x:p.x,z:p.z,speed:p.speed,walking:p.walking,heading:p.heading}]);
          Object.assign(p,{x:v.x+r*c+f*s,z:v.z+r*s-f*c,heading:v.heading+(i%2?0:Math.PI),speed:0,walking:false});
        });
        pending.set(sim,base);
      }
      return render.apply(this,args);
    };
    const opts={out:'aligned',types:['city'],clipSec:16,hz:5,audit:true,coverage:true,
       controlledTraffic:true,recv:'http://127.0.0.1:8798',
       coverageTargets:['Sedan','Motorcycle','Compact','Scooter'].map(model=>({kind:'vehicle',model,missing_bins:[]}))};
    return captureClips({...opts,seeds:[482319,482321]});
  }));
}finally{await browser.close()}



