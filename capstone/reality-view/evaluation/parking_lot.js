// Simulator fixture only. Positions and paint are never sent to the policy.
export function setupLot(sim,seed,task,configureCoverageTraffic){
 const reverse=task==='reverse';
 const blocked=task==='blocked';
 const sign=reverse?-1:1;
 const width=3.15+(seed%4)*.08,depth=6.2;
 const start=6.6+(seed%5)*.29;
 const offset=(seed%2?1:-1)*(.74+(seed%3)*.12);
 const models=['Sedan','SUV','Compact','Hatchback'];
 configureCoverageTraffic(sim,models.map((_,i)=>({model:models[(i+seed)%4],kind:'vehicle',missing_bins:[]})),14,-1);
 sim.autopilot=false;sim.freeExplore=true;
 sim.pedestrians=[];
 sim.world.objects=sim.world.objects.filter(o=>o.type!=='building');
 const v=sim.player;
 v.speed=0;v.target=0;
 const {x,z,heading:h,s}=v,c=Math.cos(h),sn=Math.sin(h);
 const at=(r,d)=>({x:x+r*c+d*sn,z:z+r*sn-d*c});
 const center=sign*(start+depth/2);
 const slots=blocked?[0,-1,1,2]:[-1,1,-2,2];
 sim.traffic.forEach((o,i)=>{
   const p=at(offset+slots[i]*width,center);
   o.captureMotion=()=>({...p,s:s+center,heading:h+(i%2)*Math.PI,speed:0});
   Object.assign(o,o.captureMotion());
 });
 if(task==='crossing'){
   // A vehicle crosses the aisle AFTER initial slot selection.
   const o=sim.traffic[3];
   o.captureMotion=t=>({...at(-8.5+2.75*t,5.35),s:s+5.35,heading:h+Math.PI/2,speed:2.75});
   Object.assign(o,o.captureMotion(0));
 }
 function create(scene,T){
   const retain=new Set([scene.player,...scene.vehicles.values()]);
   for(const child of [...scene.scene.children]){
     if(!child.isLight&&!retain.has(child))scene.scene.remove(child);
   }
   const lot=new T.Group();lot.name='RV parking test';lot.position.set(x,0,z);lot.rotation.y=-h;
   scene.scene.add(lot);
   function box(r,d,w,l,height,y,color){
      const o=new T.Mesh(new T.BoxGeometry(w,height,l),new T.MeshStandardMaterial({color,roughness:.92}));
      o.position.set(r,y-height/2,-d);o.receiveShadow=true;o.castShadow=height>.1;lot.add(o);
   }
   box(0,0,60,54,.1,0,0x555a64);
   for(const sense of [-1,1]){
     const mid=sense*(start+depth/2);
     for(let k=-5;k<=4;k++){
       const px=offset+(k+.5)*width;
       box(px,mid,.135,depth,.012,.012,0xfafafa);
     }
     box(offset,sense*(start+depth),9*width,.14,.01,.014,0xffffff);
     box(offset,sense*(start+depth+.5),9*width+.6,.38,.17,.17,0xb3b7b4);
     for(let k=-4;k<=4;k++){
       box(offset+k*width,sense*(start+depth+.5),1.4,.39,.18,.18,0xeeb548);
     }
   }
   for(const x of [-17,17])box(x,0,.25,29,.35,.35,0xb6b8bb);
 }
 function score(){
   const lateral=(v.x-x)*c+(v.z-z)*sn-offset,along=(v.x-x)*sn-(v.z-z)*c-center;
   const theta=Math.atan2(Math.sin(v.heading-h),Math.cos(v.heading-h));
   const a=Math.abs(Math.cos(theta)),b=Math.abs(Math.sin(theta));
   const clearance=Math.min(width/2-Math.abs(lateral)-(v.width*a+v.depth*b)/2,depth/2-Math.abs(along)-(v.depth*a+v.width*b)/2);
   return {lateral,along,angle:theta*180/Math.PI,clearance,width,depth,blocked,offset,center,
     stopped:Math.abs(v.speed)<.01,travel:Math.hypot(v.x-x,v.z-z)};
 }
 return {create,score};
}
