// Simulation boundary. Only RGB, range, calibration and CAN leave via the sensor port.
import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {createInterface} from 'node:readline';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const [dir,seed,world,task]=process.argv.slice(2);
mkdirSync(join(dir,'images'),{recursive:true});
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
 args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--enable-gpu']});
try{
 const page=await browser.newPage();
 page.on('pageerror',err=>console.error(err));
 page.on('console',msg=>{if(msg.type()==='error')console.error(msg.text().slice(0,500))});
 await page.goto('http://127.0.0.1:'+(process.env.RV_PORT||5189)+'/capture.html');
 const meta=await page.evaluate(async({seed,world,task})=>{
  const path=(await (await fetch('/src/scene.js')).text()).match(/import \* as THREE from ["']([^"']+)/)[1];
  const T=await import(path);
  const {Simulation}=await import('/src/simulation.js');
  const {DriveScene}=await import('/src/scene.js');
  const {configureCoverageTraffic}=await import('/src/capture-coverage.js');
  const {GpuLidar}=await import('/src/gpu-lidar.js');
  const {linearToDisplay,LIDAR_REALITY_CFG:cfg}=await import('/src/sensors.js');
  const sim=new Simulation(seed,world);
  const models=task==='yield'?['SUV','Hatchback','Compact']:['Hatchback','Sedan','Pickup'];
  configureCoverageTraffic(sim,models.map(model=>({model,kind:'vehicle',missing_bins:[]})),12,-1);
  sim.autopilot=false;
  const v=sim.player;
  v.speed=0;v.target=0;
  const {x,z,heading:h,s}=v,c=Math.cos(h),sn=Math.sin(h);
  const at=(r,d)=>({x:x+r*c+d*sn,z:z+r*sn-d*c});
  // All traffic follows world-fixed trajectories independent of future ego motion.
  const lead=task==='yield'?43:24;
  const motion=[
    t=>[0,lead+(task==='restart'?2.6*Math.max(0,t-6.6):0),0,task==='restart'&&t>6.6?2.6:0],
    t=>[-6,19-2.8*t,Math.PI,2.8],t=>[-6,35-2.8*t,Math.PI,2.8]];
  sim.traffic.forEach((o,i)=>{
    o.captureMotion=t=>{const [r,d,a,speed]=motion[i](t);return {...at(r,d),s:s+d,heading:h+a,speed}};
    Object.assign(o,o.captureMotion(0));
  });
  sim.pedestrians=task==='yield'?sim.pedestrians.slice(0,1):[];
  if(task==='yield'){
    const p=sim.pedestrians[0],start=at(3.8,17);
    Object.assign(p,start,{crossing:false,walking:true,progress:0,direction:1,speed:.9,heading:h-Math.PI/2,
      walkPath:{start,heading:h-Math.PI/2,length:14}});
  }
  const scene=new DriveScene(document.createElement('canvas'),sim,document.createElement('div'));
  scene.resizeObserver.disconnect();scene.viewport={width:480,height:288};scene.renderer.setPixelRatio(1);scene.mode='hood';
  await scene.prepare();
  const gl=new GpuLidar(scene.renderer,{faceSize:512,samples:1,bandCfgs:[cfg],range:cfg.range});
  const fovY=360/Math.PI*Math.atan(.6*Math.tan(35*Math.PI/180));
  const calib=[0,60,120,180,-120,-60].map((yaw,id)=>{
   const a=yaw*Math.PI/180,cs=Math.cos(a),ss=Math.sin(a);
   return {id,yaw,w:480,h:288,fovY,c2e:[[cs,0,ss,0],[-ss,0,cs,cfg.mountAhead],[0,-1,0,cfg.mountHeight]]};
  });
  const r=scene.renderer;
  function make(w,h){
    const rt=new T.WebGLRenderTarget(w,h),buf=new Uint8Array(w*h*4);
    const canvas=Object.assign(document.createElement('canvas'),{width:w,height:h});
    const ctx=canvas.getContext('2d'),data=ctx.createImageData(w,h);
    return async(cam,kind='image/png',label=false)=>{
     r.setRenderTarget(rt);r.render(scene.scene,cam);r.setRenderTarget(null);
     await r.readRenderTargetPixelsAsync(rt,0,0,w,h,buf);
     if(!label)linearToDisplay(buf,r.toneMappingExposure??.95);
     for(let j=0;j<h;j++)data.data.set(buf.subarray((h-1-j)*w*4,(h-j)*w*4),j*w*4);
     ctx.putImageData(data,0,0);
     return canvas.toDataURL(kind,.88).split(',')[1];
    };
  }
  const sensor=make(480,288),truth=make(640,360);
  const cam=new T.PerspectiveCamera(fovY,480/288,.1,320);
  let minGap=Infinity,lat=0,progress=0,previous=v.heading;
  const audit=[];
  window.tick=async cmd=>{
    if(cmd){
     if(![cmd.throttle,cmd.brake,cmd.steer].every(Number.isFinite))throw Error('Missing control');
     sim.pedals={throttle:cmd.throttle,brake:cmd.brake};sim.steeringInput=cmd.steer;
     for(let i=0;i<4&&!sim.crash;i++){
      sim.step(.05);
      progress=(v.x-x)*sn-(v.z-z)*c;
      lat=Math.max(lat,Math.abs((v.x-x)*c+(v.z-z)*sn));
      const car=sim.traffic[0];
      minGap=Math.min(minGap,(car.x-v.x)*sn-(car.z-v.z)*c-(v.depth+car.depth)/2);
     }
    }
    if(sim.autopilot||sim.complete)throw Error('Unexpected simulator intervention');
    audit.push({t:sim.time,x:v.x,z:v.z,h:v.heading,speed:v.speed,cmd});
    if(sim.crash)return {crash:true};
    scene.render(0,false);r.shadowMap.needsUpdate=true;
    const scan=await gl.sampleAsync(scene.scene,v,[scene.player]);
    if(scan.length!==128*1024||scan.reduce((n,d)=>n+(d>0),0)<2000)throw Error('Bad scan');
    const b=new Uint8Array(scan.buffer,scan.byteOffset,scan.byteLength);
    let bin='';
    for(let i=0;i<b.length;i+=16384)bin+=String.fromCharCode(...b.subarray(i,i+16384));
    const photos=[];
    scene.player.visible=false;
    cam.position.set(v.x+cfg.mountAhead*Math.sin(v.heading),cfg.mountHeight,v.z-cfg.mountAhead*Math.cos(v.heading));
    for(const k of calib){
     const a=v.heading+k.yaw*Math.PI/180;
     cam.lookAt(cam.position.x+Math.sin(a),cam.position.y,cam.position.z-Math.cos(a));
     cam.updateMatrixWorld(true);
     photos.push(await sensor(cam,'image/jpeg'));
    }
    const yawRate=-Math.atan2(Math.sin(v.heading-previous),Math.cos(v.heading-previous))/.2;
    previous=v.heading;
    return {t:sim.time,can:{speed:v.speed,yawRate},photos,ranges:btoa(bin)};
  };
  window.reference=async ({pose,f})=>{
    const view=new T.PerspectiveCamera(360/Math.PI*Math.atan(180/f),640/360,.1,400);
    const C=Math.cos(v.heading),S=Math.sin(v.heading);
    const m=new T.Matrix4().set(C,S,0,v.x,0,0,1,0,S,-C,0,v.z,0,0,0,1).multiply(new T.Matrix4().set(...pose.flat()));
    view.position.setFromMatrixPosition(m);view.up.setFromMatrixColumn(m,1).negate();
    view.lookAt(view.position.clone().add(new T.Vector3().setFromMatrixColumn(m,2)));view.updateMatrixWorld(true);
    const rgb=await truth(view);
    const old=[],map=new Map(),fog=scene.scene.fog,bg=scene.scene.background;
    const mats=[0,1,2].map(i=>new T.MeshBasicMaterial({color:new T.Color().setRGB(i/255,0,0,T.LinearSRGBColorSpace),toneMapped:false}));
    for(const [,o] of scene.vehicles)o.traverse(n=>map.set(n,1));
    for(const [,o] of scene.people)o.traverse(n=>map.set(n,2));
    scene.scene.traverse(n=>{if(n.isMesh){old.push([n,n.material]);n.material=mats[map.get(n)??0]}});
    scene.scene.fog=null;scene.scene.background=new T.Color(0);
    const mask=await truth(view,'image/png',true);
    for(const [n,mat] of old)n.material=mat;
    scene.scene.fog=fog;scene.scene.background=bg;
    mats.forEach(m=>m.dispose());
    return {rgb,mask};
  };
  window.finish=()=>({audit,crash:sim.crash,progress,minGap,lat,routeLength:v.route.length});
  return {calib,lidar:{channels:128,azimuths:1024,core:128,wide:0,range:cfg.range,mountAhead:cfg.mountAhead,
    mountHeight:cfg.mountHeight,verticalFovDeg:cfg.verticalFovDeg},hz:5};
 },{seed:Number(seed),world,task});
 console.log(JSON.stringify(meta));
 let t=0;
 for await(const line of createInterface({input:process.stdin})){
  const msg=JSON.parse(line);
  if(msg.end){
   writeFileSync(join(dir,'audit.json'),JSON.stringify(await page.evaluate(()=>window.finish())));
   console.log('{}');break;
  }
  if(msg.pose){
   const pair=await page.evaluate(m=>window.reference(m),msg);
   for(const [k,data] of Object.entries(pair))writeFileSync(join(dir,msg.stem+'-'+k+'.png'),Buffer.from(data,'base64'));
   console.log('{}');continue;
  }
  const f=await page.evaluate(c=>window.tick(c),msg.controls);
  if(f.crash){console.log(JSON.stringify(f));continue}
  const imgs=f.photos.map((data,k)=>{
   const file='images/'+t+'-'+k+'.jpg';
   writeFileSync(join(dir,file),Buffer.from(data,'base64'));return file;
  });
  writeFileSync(join(dir,t+'.bin'),Buffer.from(f.ranges,'base64'));
  console.log(JSON.stringify({t:f.t,can:f.can,imgs}));t++;
 }
}finally{await browser.close()}
