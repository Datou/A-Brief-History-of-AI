// JEV test fixture. The controller only sees the sensor port of parking_sim.
export function setupLot(sim,seed,task,configureCoverageTraffic){
 const width=3.08+(seed%5)*.07, depth=5.95+(seed%3)*.16;
 const entry=4.85+(seed%4)*.24, first=12.9+seed%3*.3;
 const vacant=1+(seed%2), sign=task==='left'?1:-1, full=task==='full';
 const models=['Sedan','SUV','Compact','Hatchback'];
 configureCoverageTraffic(sim,models.map((_,i)=>({model:models[(seed+i)%4],kind:'vehicle',missing_bins:[]})),14,-1);
 sim.autopilot=false;sim.freeExplore=true;sim.pedestrians=[];
 sim.world.objects=sim.world.objects.filter(o=>o.type!=='building');
 const v=sim.player, {x,z,heading:h,s}=v,c=Math.cos(h),sn=Math.sin(h);
 const at=(r,d)=>({x:x+r*c+d*sn,z:z+r*sn-d*c});
 v.heading=h+Math.PI/2;v.speed=v.target=0;
 const models4=sim.traffic;
 sim.traffic=[];
 for(const side of [-1,1])for(let i=0;i<4;i++){
   if(!full&&side===sign&&i===vacant)continue;
   const p=at(first+i*width,side*(entry+depth/2));
   const captureMotion=()=>({...p,s,heading:h+((i+(side===1))%2)*Math.PI,speed:0});
   sim.traffic.push({...models4[(i+(side===1))%4],id:'aisle-'+side+'-'+i,captureMotion,...captureMotion()});
 }
 function create(scene,T){
   const retain=new Set([scene.player,...scene.vehicles.values()]);
   for(const child of [...scene.scene.children])if(!child.isLight&&!retain.has(child))scene.scene.remove(child);
   const lot=new T.Group();lot.position.set(x,0,z);lot.rotation.y=-h;scene.scene.add(lot);
   function box(r,d,w,l,height,color){
     const o=new T.Mesh(new T.BoxGeometry(w,height,l),new T.MeshStandardMaterial({color,roughness:.92}));
     o.position.set(r,height/2,-d);o.receiveShadow=true;o.castShadow=height>.1;lot.add(o);
   }
   box(0,0,78,64,.001,0x555a64);
   // Separate the approach road from the lot with two raised islands.
   for(const side of [-1,1]){
     box(1,side*13,18,18,.12,0xababaa);
     box(1,side*13,17.6,17.6,.14,0x72a279);
     box(1,side*3.65,18,.14,.012,0xf4f4f0);
     box(9.5,side*4.5,.32,.32,1.12,0xe2a21a);
     box(9.5,side*4.5,.34,.34,.83,0xeeeeee);
     box(9.5,side*4.5,.36,.36,.55,0x525459);
   }
   for(let i=0;i<4;i++)box(8+i*.48,0,.21,7,.012,0xfafafa);
   for(const side of [-1,1]){
     for(let i=0;i<=4;i++)box(first+(i-.5)*width,side*(entry+depth/2),.135,depth,.012,0xfafafa);
     box(first+1.5*width,side*(entry+depth),4*width,.14,.014,0xffffff);
     box(first+1.5*width,side*(entry+depth+.5),4*width+.6,.38,.17,0xb3b7b4);
     for(let i=0;i<4;i++)box(first+i*width,side*(entry+depth+.5),1.4,.39,.18,0xeeb548);
   }
   window.landscape?.(T,lot,box,seed,first,width,entry,depth);
 }
 function score(){
   const offset=first+vacant*width,center=sign*(entry+depth/2);
   const lateral=(v.x-x)*c+(v.z-z)*sn-offset,along=(v.x-x)*sn-(v.z-z)*c-center;
   const delta=v.heading-h-(sign>0?Math.PI:0);
   const theta=Math.atan2(Math.sin(delta),Math.cos(delta));
   const a=Math.abs(Math.cos(theta)),b=Math.abs(Math.sin(theta));
   const clearance=Math.min(width/2-Math.abs(lateral)-(v.width*a+v.depth*b)/2,depth/2-Math.abs(along)-(v.depth*a+v.width*b)/2);
   const stats={stopped:Math.abs(v.speed)<.01,travel:Math.hypot(v.x-x,v.z-z),blocked:full,width,depth};
   return full?stats:{...stats,lateral,along,angle:theta*180/Math.PI,clearance,offset,center};
 }
 return {create,score};
}

