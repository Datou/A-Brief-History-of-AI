// Dedicated simulation fixture. Capture original RGB and raycast range together.
// No changes to the simulator on disk. Training never reads this folder.
import { chromium } from '../../../_audit/jev/node_modules/playwright/index.mjs';
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--enable-gpu']});
try {
  const page=await browser.newPage();
  await page.goto('http://127.0.0.1:'+(process.env.RV_PORT||5189)+'/capture.html');
  console.log(await page.evaluate(async()=>{
    const {DriveScene}=await import('/src/scene.js');
    const {Simulation}=await import('/src/simulation.js');
    const {captureClips}=await import('/src/capture-reality.js');
    const render=DriveScene.prototype.render,step=Simulation.prototype.step;
    let restore=[];
    Simulation.prototype.step=function(...args) {
      for(const [p,base] of restore)Object.assign(p,base);
      restore=[];
      return step.apply(this,args);
    };
    DriveScene.prototype.render=function(...args) {
      const sim=this.sim,v=sim.player,c=Math.cos(v.heading),s=Math.sin(v.heading);
      const offsets=this.rvOffsets?.(sim.time)??[[2.6,-2],[2.3,1.8],[-2.7,-1.5],[-2.4,2.4]];
      if(sim.pedestrians.length<offsets.length)throw Error('Pedestrians unavailable');
      if(!restore.length) offsets.forEach(([right,forward],i)=>{
        const p=sim.pedestrians[i];
        restore.push([p,{x:p.x,z:p.z,speed:p.speed,walking:p.walking,heading:p.heading}]);
        Object.assign(p,{x:v.x+right*c+forward*s,z:v.z+right*s-forward*c,
            heading:v.heading,speed:0,walking:false});
      });
      return render.apply(this,args);
    };
    const opts={out:'stress',seeds:[436702,446804],types:['city'],clipSec:16,hz:5,
      audit:true,coverage:true,controlledTraffic:true,recv:'http://127.0.0.1:8798',
      coverageTargets:['SUV','Scooter','Hatchback','Scooter'].map(model=>({kind:'vehicle',model,missing_bins:[]}))};
    const regression=await captureClips(opts);
    // Separate route and changing pedestrian positions. Each actor has a
    // standing pose at the sampled instant, with no synthetic gait animation.
    DriveScene.prototype.rvOffsets=t=>[[2.9,3*Math.sin(t*.45)],[3.1,5.5-.53*t],
      [-2.1,-3.5+.52*t],[-3.4,3.7*Math.cos(t*.48)]];
    const holdout=await captureClips({...opts,seeds:[457905]});
    return {regression,holdout};
  }));
} finally {await browser.close()}
