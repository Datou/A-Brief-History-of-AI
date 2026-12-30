// Post-freeze diagnostic only. Keep all road users, sky and roads, hide
// buildings for a second offscreen pass while retaining their shadow map.
import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {join,resolve} from 'node:path';
const root=resolve(process.argv[2]);
const lock=JSON.parse(readFileSync(join(root,'layers/lock.json'),'utf8'));
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--enable-gpu']});
try {
  for(const name of new Set(lock.rows.map(r=>r.name))){
    const page=await browser.newPage();
    await page.goto('http://127.0.0.1:'+(process.env.RV_PORT||5189)+'/capture.html');
    const rows=lock.rows.filter(r=>r.name===name);
    const plans=rows.map(r=>JSON.parse(readFileSync(join(root,name,String(r.yaw),'plan-'+r.t+'.json'),'utf8')));
    const files=await page.evaluate(async plans=>{
      const plan=plans[0];
      if(!plans.every(p=>p.evaluation_only&&p.seed===plan.seed&&p.lighting==='day'&&p.frames.length===1))throw Error('Bad evaluation plan');
      const path=(await (await fetch('/src/scene.js')).text()).match(/import \* as THREE from ["']([^"']+)/)[1];
      const THREE=await import(path);
      const {Simulation}=await import('/src/simulation.js');
      const {DriveScene}=await import('/src/scene.js');
      const {linearToDisplay}=await import('/src/sensors.js');
      const {configureCoverageTraffic}=await import('/src/capture-coverage.js');
      const sim=new Simulation(plan.seed,plan.type);
      const targets=plan.policy.models.map((model,i)=>({kind:'vehicle',model,
        missing_bins:plan.policy.roles[i].mode==='follow'?[plan.policy.roles[i].az]:[]}));
      const policy=configureCoverageTraffic(sim,targets,plan.clipSec,plan.policy.direction);
      if(Math.abs(policy.startS-plan.policy.startS)>1e-5)throw Error('Route mismatch');
      const scene=new DriveScene(document.createElement('canvas'),sim,document.createElement('div'));
      scene.resizeObserver.disconnect();scene.viewport={width:480,height:288};
      scene.renderer.setPixelRatio(1);scene.mode='hood';await scene.prepare();
      const {width:w,height:h}=plan;
      const rt=new THREE.WebGLRenderTarget(w,h),buf=new Uint8Array(w*h*4);
      const canvas=Object.assign(document.createElement('canvas'),{width:w,height:h});
      const ctx=canvas.getContext('2d'),pix=ctx.createImageData(w,h),r=scene.renderer;
      const camera=new THREE.PerspectiveCamera(2*Math.atan(h/(2*plan.K[1][1]))*180/Math.PI,w/h,.1,400);
      const base=plan.initial_ego,c=Math.cos(base.heading),s=Math.sin(base.heading);
      const e0=new THREE.Matrix4().set(c,s,0,base.x,0,0,1,0,s,-c,0,base.z,0,0,0,1);
      const names=new Set(sim.world.objects.filter(o=>o.type==='building'&&o.asset).map(o=>'kenney-'+o.asset));
      const buildings=[];
      scene.scene.traverse(m=>{if(m.isMesh&&names.has(m.name))buildings.push(m)});
      if(!buildings.length)throw Error('No building meshes');
      const codes=new Map();
      for(const v of sim.traffic)scene.vehicles.get(v.id)?.traverse(m=>{if(m.isMesh)codes.set(m,v.type==='motorcycle'?3:2)});
      for(const p of sim.pedestrians)scene.people.get(p.id)?.traverse(m=>{if(m.isMesh)codes.set(m,4)});
      scene.player.traverse(m=>{if(m.isMesh)codes.set(m,5)});
      const mats=Array.from({length:6},(_,i)=>new THREE.MeshBasicMaterial({
        color:new THREE.Color().setRGB(i/255,0,0,THREE.LinearSRGBColorSpace),toneMapped:false}));
      async function shoot(rgb){
        r.setRenderTarget(rt);r.render(scene.scene,camera);r.setRenderTarget(null);
        await r.readRenderTargetPixelsAsync(rt,0,0,w,h,buf);
        if(rgb)linearToDisplay(buf,r.toneMappingExposure??.95);
        for(let y=0;y<h;y++)pix.data.set(buf.subarray((h-1-y)*w*4,(h-y)*w*4),y*w*4);
        ctx.putImageData(pix,0,0);
        return canvas.toDataURL().split(',')[1];
      }
      const files=[];
      for(const p of plans){
        const f=p.frames[0],audit=f.audit;
        sim.time=f.t;Object.assign(sim.player,audit.ego,{speed:0});
        const traffic=new Map(audit.traffic.map(v=>[v.id,v])),people=new Map(audit.pedestrians.map(v=>[v.id,v]));
        for(const v of sim.traffic)if(traffic.has(v.id))Object.assign(v,traffic.get(v.id));
        for(const v of sim.pedestrians)if(people.has(v.id))Object.assign(v,people.get(v.id),{speed:0,walking:false});
        scene.mode='chase';scene.render(0,false);
        scene.player.visible=true;
        for(const [id,m] of scene.vehicles)m.visible=traffic.has(id);
        for(const [id,m] of scene.people)m.visible=people.has(id);
        const transform=e0.clone().multiply(new THREE.Matrix4().set(...f.c2world0.flat()));
        camera.position.setFromMatrixPosition(transform);
        camera.up.setFromMatrixColumn(transform,1).negate();
        camera.lookAt(camera.position.clone().add(new THREE.Vector3().setFromMatrixColumn(transform,2)));
        camera.updateMatrixWorld(true);
        r.shadowMap.needsUpdate=true;
        r.setRenderTarget(rt);r.render(scene.scene,camera);r.setRenderTarget(null);
        const vis=buildings.map(m=>m.visible);
        buildings.forEach(m=>m.visible=false);
        const rgb=await shoot(true);
        const old=[],fog=scene.scene.fog,bg=scene.scene.background,space=r.outputColorSpace,tone=r.toneMapping;
        scene.scene.traverse(m=>{if(m.isMesh){old.push([m,m.material]);m.material=mats[codes.get(m)??0]}});
        scene.scene.fog=null;scene.scene.background=new THREE.Color(0);
        r.outputColorSpace=THREE.LinearSRGBColorSpace;r.toneMapping=THREE.NoToneMapping;
        const label=await shoot(false);
        buildings.forEach((m,i)=>m.visible=vis[i]);
        const check=await shoot(false);
        files.push({rgb,label,check});
        old.forEach(([m,material])=>m.material=material);
        scene.scene.fog=fog;scene.scene.background=bg;r.outputColorSpace=space;r.toneMapping=tone;
      }
      scene.dispose();return files;
    },plans);
    await page.close();
    if(files.length!==rows.length)throw Error('Incomplete replay');
    const dir=join(root,'layers/reveal');mkdirSync(dir,{recursive:true});
    files.forEach((obj,i)=>{
      const {t,yaw}=rows[i];
      for(const [kind,data] of Object.entries(obj))writeFileSync(join(dir,[name,t,yaw,kind].join('-')+'.png'),Buffer.from(data,'base64'));
    });
    console.log(name,files.length);
  }
} finally {await browser.close()}
