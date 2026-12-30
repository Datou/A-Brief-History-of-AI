// Fixture geometry only. No map or material identifiers leave this process.
window.landscape = function(T,lot,box,seed,first,width,entry,depth){
  let state=seed>>>0;
  const rand=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296);
  const cream=0xe4e0cc, stone=0xbebcb4, amber=0xf5b641, charcoal=0x374454;
  const end=entry+depth, mid=first+1.5*width;
  function shape(g,r,d,y,color){
    const mesh=new T.Mesh(g,new T.MeshStandardMaterial({color,flatShading:true}));
    mesh.position.set(r,y,-d);
    mesh.receiveShadow=true;mesh.castShadow=y>.23;
    lot.add(mesh);return mesh;
  }
  function block(r,d,w,l,y,h,color){
    return shape(new T.BoxGeometry(w,h,l),r,d,y+h/2,color);
  }
  function stripe(r,d,w,l,a,color){
    const mesh=block(r,d,w,l,.006,.006,color);
    mesh.rotation.y=a;return mesh;
  }
  function tree(r,d,h){
    shape(new T.CylinderGeometry(.125,.21,h*.62,9),r,d,h*.31,0x775444);
    const green=[0x397759,0x548456,0x427b48,0x628e51];
    const k=Math.floor(rand()*green.length);
    for(let j=0;j<4;j++){
      const a=j*2.1+rand()*.44,rad=j===3?0:.68;
      const canopy=shape(new T.IcosahedronGeometry(1,1),r+rad*Math.cos(a),d+rad*Math.sin(a),h*(j===3?.84:.61),green[(j+k)%4]);
      canopy.scale.set(1.18+rand()*.28,1.32+rand()*.4,1.09+rand()*.23);
      canopy.rotation.y=a;
    }
  }
  function light(r,d,side){
    block(r,d,.38,.38,0,.48,stone);
    shape(new T.CylinderGeometry(.055,.085,5.1,8),r,d,2.98,charcoal);
    block(r,d-side*.65,.09,1.45,5.45,.09,charcoal);
    block(r,d-side*1.42,.36,.7,5.41,.14,0xd1c9af);
  }
  function arrow(r,d,sign){
    stripe(r-sign*.36,d,2.36,.22,0,cream);
    for(const k of [-1,1])stripe(r+sign*.46,d+k*.28,1.15,.2,-k*sign*.57,cream);
  }
  function facade(r,d,n,side){
    const w=n*3.2,h=6.9+(seed%3)*.7;
    block(r,d+side*4,w,8,0,h,0xbfa993);
    block(r,d+side*4,w+.4,8.5,h,.3,0x536473);
    for(const level of [0,1]){
      for(let i=0;i<n;i++){
        const x=r+(i-(n-1)/2)*3.2;
        block(x,d-side*.08,2.74,.18,.44+level*3.4,2.23,level?0x385166:0x31475b);
        block(x,d-side*.2,.09,.12,.45+level*3.4,2.26,stone);
      }
    }
    block(r,d-side*.47,w+.18,1.24,2.86,.3,0x387c78);
    block(r,d-side*.14,w,.24,h-.5,.45,cream);
  }
  // Fine aggregate and irregular seams remain on the physical pavement.
  const canvas=document.createElement('canvas');canvas.width=canvas.height=768;
  const ctx=canvas.getContext('2d');
  const image=ctx.createImageData(768,768);
  for(let i=0;i<768*768;i++){
    const v=Math.round(83+rand()*12-6+2*Math.sin((i%768)/54));
    image.data.set([v,v+5,v+15,255],i*4);
  }
  ctx.putImageData(image,0,0);
  ctx.strokeStyle='rgba(26,32,42,.47)';ctx.lineWidth=2.2;
  for(let k=0;k<18;k++){
    ctx.beginPath();let x=rand()*768,y=rand()*768;
    ctx.moveTo(x,y);
    for(let j=0;j<13;j++){x+=rand()*14-4;y+=rand()*10-3;ctx.lineTo(x,y)}
    ctx.stroke();
  }
  const tex=new T.CanvasTexture(canvas);tex.colorSpace=T.SRGBColorSpace;
  tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.repeat.set(5,4);tex.anisotropy=4;
  const ground=lot.children[0];ground.material.map=tex;ground.material.color.set(0xffffff);
  for(let r=-4;r<38;r+=3.2)stripe(r,0,1.62,.12,0,amber);
  for(const side of [-1,1]){
    for(const r of [3.6,mid-3,mid+6,mid+15])arrow(r,side*2,-side);
    stripe(mid+5,side*(entry-.48),25,.09,0,amber);
    const out=side*(end+2.02);
    // Continuous landscaped verge, pedestrian paving, and a retail frontage.
    block(mid+2,out,35,2.65,0,.14,stone);
    block(mid+2,out,34.55,2.27,.14,.045,0x7c9e5b);
    block(mid+2,side*(end+4.46),36,2.3,0,.135,0xb2ac9f);
    for(let i=0;i<5;i++){
      const r=mid-11+i*6.45+rand()*.35;
      tree(r,out,4.4+rand()*1.45);
      block(r+2.8,out,2.8,1.04,.165,.48,0x507848);
    }
    light(mid+1,out,side);light(mid+14,out,side);
    facade(mid-5.6,side*(end+5.65),5,side);
    facade(mid+12.8,side*(end+6.2),5,side);
    // Keep the original stalls. A second row starts across a planted island.
    const island=first+3.5*width+1.53;
    block(island,side*(entry+depth*.5),2.8,depth+.12,0,.15,stone);
    block(island,side*(entry+depth*.5),2.5,depth-.29,.15,.04,0x739a59);
    tree(island,side*(entry+depth*.55),4.65);
    for(let i=0;i<4;i++)box(island+1.52+i*width,side*(entry+depth*.5),.13,depth,.012,cream);
    box(island+1.52+1.5*width,side*end,width*3,.13,.012,cream);
    for(const r of [2.6,7.55])tree(r,side*6.9,4.4+rand());
    for(let i=0;i<6;i++)stripe(island,side*(.5+i*.78),2.45,.37,0,cream);
  }
  for(let i=0;i<7;i++)tree(37.2,-16+i*5.3,5+rand());
  block(37.2,0,3.1,40,0,.14,0x739a59);
};
