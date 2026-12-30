// Evaluation only: restore original audited poses, never fit/alter predictions.
import { chromium } from '../../../_audit/jev/node_modules/playwright/index.mjs';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { resolve,dirname } from 'node:path';

const args=Object.fromEntries(process.argv.slice(2).map(a=>a.replace(/^--/,'').split('=')));
const plan=JSON.parse(readFileSync(args.plan,'utf8')),out=resolve(args.out);
if (!plan.evaluation_only) throw Error('Expected evaluation-only plan');
mkdirSync(out,{recursive:true});
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
  args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--enable-gpu']});
try {
  const page=await browser.newPage();
  page.on('pageerror',e=>console.error(String(e)));
  const port=Number(args.port??5173);
  await page.goto(`http://127.0.0.1:${port}/capture.html`);
  const result=await page.evaluate(async plan=>{
    // Match DriveScene's Three instance (light uniform caches use numeric IDs).
    const modulePath=(await (await fetch('/src/scene.js')).text()).match(/import \* as THREE from ["']([^"']+)/);
    const THREE=await import(modulePath[1]);
    const {Simulation}=await import('/src/simulation.js');
    const {DriveScene}=await import('/src/scene.js');
    const {linearToDisplay}=await import('/src/sensors.js');
    const sim=new Simulation(plan.seed,plan.type);
    if(plan.policy?.mode==='controlled-pass') {
      const {configureCoverageTraffic}=await import('/src/capture-coverage.js');
      const targets=plan.policy.models.map((model,i)=>{
        const role=plan.policy.roles[i];
        return {kind:'vehicle',model,missing_bins:role.mode==='follow'?[role.az]:[]};
      });
      const policy=configureCoverageTraffic(sim,targets,plan.clipSec,plan.policy.direction);
      if(Math.abs(policy.startS-plan.policy.startS)>1e-5)throw Error('Coverage route mismatch');
    }
    if(plan.policy?.mode==='red-light-queue') {
      const {configureQueue}=await import('/src/capture-scenarios.js');configureQueue(sim);
      // The current scenario's roster may have changed since collection.
      // Restore the original catalog BEFORE meshes load, not only actor poses.
      for(const v of sim.traffic) {
        const index=Number(v.id.split('-').at(-1)),model=plan.policy.models[index];
        if(!model)throw Error(`Missing original queue model for ${v.id}`);
        v.model=model;
      }
    }
    const scene=new DriveScene(document.createElement('canvas'),sim,document.createElement('div'));
    scene.resizeObserver.disconnect();scene.viewport={width:480,height:288};scene.renderer.setPixelRatio(1);scene.mode='hood';
    await scene.prepare();
    // Relight in 3D before either sensor capture or reference rendering.
    if(plan.lighting==='night'){
      scene.scene.background=new THREE.Color('#12203b');
      scene.scene.fog=new THREE.Fog('#152339',40,160);
      scene.scene.environment=null;
      scene.scene.traverse(o=>{
        if(o.isHemisphereLight){o.intensity=.22;o.color.set('#8eacff');o.groundColor.set('#574b72');}
        if(o.isDirectionalLight){o.intensity=.13;o.color.set('#97adf5');}
      });
      const base=plan.initial_ego, c=Math.cos(base.heading), s=Math.sin(base.heading);
      for(const side of [-1,1])for(const y of [-22,5,32]){
        const lamp=new THREE.PointLight('#ffbe76',54,19,1.65);
        lamp.position.set(base.x+c*side*6+s*y,6,base.z+s*side*6-c*y);
        scene.scene.add(lamp);
      }
      const beam=new THREE.SpotLight('#ffe6ba',75,37,.55,.6,1.1);
      scene.scene.add(beam,beam.target);
      scene.rvBeam=beam;
    }
    for(let k=0;k<Math.round((plan.first_t-1/(plan.hz??10))/.05);k++)sim.step(.05);
    const renderer=scene.renderer;
    const target=(w,h)=>({w,h,rt:new THREE.WebGLRenderTarget(w,h),buf:new Uint8Array(w*h*4),canvas:Object.assign(document.createElement('canvas'),{width:w,height:h})});
    const sourceScale=plan.capture_rgb_scale??1;
    const src=target(480*sourceScale,288*sourceScale),dst=target(plan.width,plan.height),files=[],checks=[];
    async function shoot(camera,target,name,{semantic=false,jpeg=false}={}) {
      renderer.setRenderTarget(target.rt);renderer.render(scene.scene,camera);renderer.setRenderTarget(null);
      await renderer.readRenderTargetPixelsAsync(target.rt,0,0,target.w,target.h,target.buf);
      if(!semantic)linearToDisplay(target.buf,renderer.toneMappingExposure??.95);
      const ctx=target.canvas.getContext('2d'),pixels=new Uint8ClampedArray(target.buf.length);
      for(let y=0;y<target.h;y++)pixels.set(target.buf.subarray((target.h-1-y)*target.w*4,(target.h-y)*target.w*4),y*target.w*4);
      ctx.putImageData(new ImageData(pixels,target.w,target.h),0,0);
      const url=target.canvas.toDataURL(jpeg?'image/jpeg':'image/png',.88);
      files.push({name,data:url.slice(url.indexOf(',')+1)});
    }
    const base=plan.initial_ego,c=Math.cos(base.heading),s=Math.sin(base.heading);
    const e0=new THREE.Matrix4().set(c,s,0,base.x,0,0,1,0,s,-c,0,base.z,0,0,0,1);
    function setCamera(C,K,w,h) {
      const camera=new THREE.PerspectiveCamera(2*Math.atan(h/(2*K[1][1]))*180/Math.PI,(w/h)*(K[1][1]/K[0][0]),.1,400);
      if(Math.abs(K[0][2]-w/2)>1e-4||Math.abs(K[1][2]-h/2)>1e-4)throw Error('Off-axis camera requires explicit projection');
      const pose=e0.clone().multiply(new THREE.Matrix4().set(...C.flat()));
      const x=new THREE.Vector3(),down=new THREE.Vector3(),forward=new THREE.Vector3(),position=new THREE.Vector3();
      x.setFromMatrixColumn(pose,0);down.setFromMatrixColumn(pose,1);forward.setFromMatrixColumn(pose,2);position.setFromMatrixPosition(pose);
      camera.position.copy(position);camera.up.copy(down).negate();camera.lookAt(position.clone().add(forward));camera.updateMatrixWorld(true);camera.updateProjectionMatrix();
      return camera;
    }
    for(const f of plan.frames) {
      const audit=f.audit,dt=f.t-f.previous_audit.t;
      if(!(dt>0))throw Error(`Frame ${f.frame}: previous audit must precede current time`);
      if(plan.policy)while(sim.time<f.t-.025) {
        const before=sim.time;
        if(plan.policy.mode==='controlled-pass') {
          // Follow the logged straight drive during intermediate pedestrian updates.
          const tick=(sim.time+.05)*plan.hz, k=Math.max(1,Math.round(tick+0.499999));
          const a=plan.ego_samples[k-2]??plan.ego_samples[0],b=plan.ego_samples[k-1];
          const w=tick-(k-1),x=a.x+w*(b.x-a.x),z=a.z+w*(b.z-a.z);
          const s=plan.policy.startS+Math.hypot(x-base.x,z-base.z);
          Object.assign(sim.player,{x,z,s,heading:b.heading,speed:plan.policy.egoSpeed,steering:0});
        }
        sim.step(.05);
        if(sim.time<=before)throw Error(`Stopped simulation at ${before} before ${f.t}`);
      }
      sim.time=f.t;
      Object.assign(sim.player,audit.ego,{speed:0});
      if(scene.rvBeam){
        const {x,z,heading:h}=audit.ego;
        scene.rvBeam.position.set(x+2*Math.sin(h),.86,z-2*Math.cos(h));
        scene.rvBeam.target.position.set(x+14*Math.sin(h),0,z-14*Math.cos(h));
      }
      const truth=new Map(audit.traffic.map(x=>[x.id,x])),people=audit.pedestrians===null?null:new Map(audit.pedestrians.map(x=>[x.id,x]));
      for(const v of sim.traffic)if(truth.has(v.id))Object.assign(v,truth.get(v.id));
      for(const p of sim.pedestrians)if(people?.has(p.id)) {
        const old=f.previous_audit.pedestrians.find(x=>x.id===p.id),now=people.get(p.id);
        const speed=old?Math.hypot(now.x-old.x,now.z-old.z)/dt:0;
        Object.assign(p,now,{speed,walking:speed>.05});
      }
      scene.mode='hood';scene.render(0,false);
      for(const [id,m] of scene.vehicles)m.visible=truth.has(id);
      for(const [id,m] of scene.people)m.visible=people===null||people.has(id);
      renderer.shadowMap.needsUpdate=true;scene.player.visible=false;
      // Re-render all six recorded cameras. Their agreement checks the scene,
      // asset appearance, timing, poses and colour pipeline before scoring chase.
      const sourceCameras=[];
      for(const cal of plan.calib) {
        const h=audit.ego.heading,cs=Math.cos(h),sn=Math.sin(h),E=new THREE.Matrix4().set(cs,sn,0,audit.ego.x,0,0,1,0,sn,-cs,0,audit.ego.z,0,0,0,1);
        const C=E.multiply(new THREE.Matrix4().set(...[...cal.c2e,[0,0,0,1]].flat()));
        const local=e0.clone().invert().multiply(C),focal=cal.h/2/Math.tan(cal.fovY*Math.PI/360);
        const rows=Array.from({length:4},(_,r)=>Array.from({length:4},(_,k)=>local.elements[k*4+r]));
        const camera=setCamera(rows,[[focal*sourceScale,0,cal.w*sourceScale/2],[0,focal*sourceScale,cal.h*sourceScale/2],[0,0,1]],cal.w*sourceScale,cal.h*sourceScale);
        const name=plan.sensor_capture_only?`images/${String(f.frame).padStart(5,'0')}_c${cal.id}.jpg`:`source-${String(f.frame).padStart(5,'0')}-c${cal.id}.jpg`;
        await shoot(camera,src,name,{jpeg:true});
        sourceCameras.push({id:cal.id,camera});
      }
      if(plan.sensor_capture_only)continue;
      scene.mode='chase';scene.render(0,false);scene.player.visible=false;renderer.shadowMap.needsUpdate=true;
      const camera=setCamera(f.c2world0,plan.K,plan.width,plan.height),stem=String(f.frame).padStart(5,'0');
      const recovered=e0.clone().invert().multiply(camera.matrixWorld).multiply(new THREE.Matrix4().makeScale(1,-1,-1));
      let poseError=0;
      for(let r=0;r<4;r++)for(let k=0;k<4;k++)poseError=Math.max(poseError,Math.abs(recovered.elements[k*4+r]-f.c2world0[r][k]));
      const fx=camera.projectionMatrix.elements[0]*plan.width/2,fy=camera.projectionMatrix.elements[5]*plan.height/2;
      const intrinsicError=Math.max(Math.abs(fx-plan.K[0][0]),Math.abs(fy-plan.K[1][1]));
      if(poseError>1e-5||intrinsicError>1e-5)throw Error('Reference camera does not match model query');
      await shoot(camera,dst,`truth-${stem}.png`);
      scene.player.visible=true;await shoot(camera,dst,`truth-with-ego-${stem}.png`);
      scene.player.visible=false;
      // Full-scene depth ordering is retained for class masks. No projected
      // bounding-box fill: occluding buildings/trees stay class zero.
      const codes=new Map(),instances=new Map();
      if(plan.trace_instances) {
        // Keep the red class channel intact. Green/blue identify rigid roots.
        const roots=[...scene.vehicles,...scene.people];
        const objects=[null];
        for(const [id,root] of roots) {
          if(!root.visible)continue;
          root.updateWorldMatrix(true,false);
          const transform=e0.clone().invert().multiply(root.matrixWorld);
          const index=objects.push({id,world0:transform.toArray()})-1;
          if(index>65535)throw Error('Instance ID overflow');
          root.traverse(m=>{if(m.isMesh)instances.set(m,index);});
        }
        const cameras=sourceCameras.map(({camera})=>e0.clone().invert().multiply(camera.matrixWorld)
          .multiply(new THREE.Matrix4().makeScale(1,-1,-1)).toArray());
        files.push({name:`roots-${stem}.json`,data:btoa(JSON.stringify({objects,cameras}))});
      }
      const buildingAssets=new Set(sim.world.objects.filter(o=>o.type==='building'&&o.asset).map(o=>`kenney-${o.asset}`));
      if(plan.trace_source_labels) {
        if(!buildingAssets.size)throw Error('Building asset masks unavailable for this scene');
        scene.scene.traverse(m=>{if(m.isMesh&&buildingAssets.has(m.name))codes.set(m,7);});
      }
      for(const v of sim.traffic)scene.vehicles.get(v.id)?.traverse(m=>{if(m.isMesh)codes.set(m,v.type==='motorcycle'?3:2);});
      for(const p of sim.pedestrians)scene.people.get(p.id)?.traverse(m=>{if(m.isMesh)codes.set(m,people===null?6:4);});
      scene.player.traverse(m=>{if(m.isMesh)codes.set(m,5);});
      const oldMaterials=[],materials=[];
      const ground=new THREE.ShaderMaterial({vertexShader:`varying float wy;void main(){vec4 p=vec4(position,1.);\n#ifdef USE_INSTANCING\np=instanceMatrix*p;\n#endif\nvec4 w=modelMatrix*p;wy=w.y;gl_Position=projectionMatrix*viewMatrix*w;}`,
        fragmentShader:'varying float wy;void main(){gl_FragColor=vec4(abs(wy)<.06?1./255.:0.,0.,0.,1.);}',toneMapped:false});materials.push(ground);
      scene.scene.traverse(m=>{if(!m.isMesh)return;oldMaterials.push([m,m.material]);
        const code=codes.get(m);
        if(code){const i=instances.get(m)??0;
          const material=new THREE.MeshBasicMaterial({color:new THREE.Color().setRGB(code/255,(i&255)/255,(i>>8)/255,THREE.LinearSRGBColorSpace),toneMapped:false});materials.push(material);m.material=material;}
        else m.material=ground;
      });
      const saved={tone:renderer.toneMapping,space:renderer.outputColorSpace,background:scene.scene.background,fog:scene.scene.fog};
      try {
        renderer.toneMapping=THREE.NoToneMapping;renderer.outputColorSpace=THREE.LinearSRGBColorSpace;scene.scene.background=new THREE.Color().setRGB(plan.trace_source_labels?8/255:0,0,0,THREE.LinearSRGBColorSpace);scene.scene.fog=null;
        scene.player.visible=true;await shoot(camera,dst,`classes-${stem}.png`,{semantic:true});
        {
          // Additional visibility probe: render ONLY the ego (player) meshes
          // with no occluders, to obtain the full expected ego silhouette.
          const beforeBg=scene.scene.background;
          const visibility=[];
          scene.scene.traverse(m=>{if(m.isMesh){visibility.push([m,m.visible]); m.visible=false;}});
          scene.player.visible=true; scene.player.traverse(m=>{m.visible=true;});
          scene.scene.background=new THREE.Color(0,0,0);
          await shoot(camera,dst,`ego-full-${stem}.png`,{semantic:true});
          for(const [m,v] of visibility) m.visible=v;
          scene.scene.background=beforeBg;
        }
        if(plan.trace_source_labels) {
          scene.player.visible=false;
          if(plan.trace_instances)await shoot(camera,dst,`visible-${stem}.png`,{semantic:true});
          for(const s of sourceCameras)await shoot(s.camera,src,`source-classes-${stem}-c${s.id}.png`,{semantic:true});
          const depth=new THREE.ShaderMaterial({vertexShader:`varying float depth;void main(){vec4 p=vec4(position,1.);\n#ifdef USE_INSTANCING\np=instanceMatrix*p;\n#endif\nvec4 v=modelViewMatrix*p;depth=-v.z;gl_Position=projectionMatrix*v;}`,
            fragmentShader:'varying float depth;void main(){float q=clamp(floor(depth*100.+.5),0.,65534.);gl_FragColor=vec4(floor(q/256.)/255.,mod(q,256.)/255.,0.,1.);}',toneMapped:false});materials.push(depth);
          scene.scene.traverse(m=>{if(m.isMesh)m.material=depth;});
          scene.scene.background=new THREE.Color().setRGB(1,1,0,THREE.LinearSRGBColorSpace);
          for(const s of sourceCameras)await shoot(s.camera,src,`source-depth-${stem}-c${s.id}.png`,{semantic:true});
          await shoot(camera,dst,`depth-${stem}.png`,{semantic:true});
        }
      } finally {
        for(const [m,material]of oldMaterials)m.material=material;
        for(const m of materials)m.dispose();renderer.toneMapping=saved.tone;renderer.outputColorSpace=saved.space;scene.scene.background=saved.background;scene.scene.fog=saved.fog;scene.player.visible=false;
      }
      checks.push({frame:f.frame,time:f.t,known_vehicles:truth.size,known_pedestrians:people?.size??null,pose_max_error:poseError,intrinsic_max_error:intrinsicError});
    }
    scene.dispose();return {files,checks};
  },plan);
  for(const file of result.files){const path=resolve(out,file.name);mkdirSync(dirname(path),{recursive:true});writeFileSync(path,Buffer.from(file.data,'base64'));}
  writeFileSync(resolve(out,'render-checks.json'),JSON.stringify({checks:result.checks,evaluation_only:true},null,2));
  console.log(JSON.stringify({files:result.files.length,checks:result.checks}));
} finally {await browser.close();}
