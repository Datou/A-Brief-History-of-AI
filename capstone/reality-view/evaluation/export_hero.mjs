// Display asset only. No recording, simulator state or reference camera.
import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {writeFileSync} from 'node:fs';
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
try{
 const page=await browser.newPage();
 await page.goto('http://127.0.0.1:'+(process.env.RV_PORT||5189)+'/capture.html');
 const vertices=await page.evaluate(async()=>{
   const {loadKenneyHeroCar}=await import('/src/kenney-assets.js');
   const {linearToDisplay}=await import('/src/sensors.js');
   const car=await loadKenneyHeroCar();
   car.updateMatrixWorld(true);
   const out=[];
   car.traverse(o=>{
     if(!o.isMesh)return;
     const g=(o.geometry.index?o.geometry.toNonIndexed():o.geometry.clone()).applyMatrix4(o.matrixWorld);
     const {position:p,color:c,normal:n}=g.attributes;
     for(let i=0;i<p.count;i++){
       const sun=Math.max(0,(-60*n.getX(i)+110*n.getY(i)+40*n.getZ(i))/Math.hypot(60,110,40));
       const light=(.72+.48*n.getY(i)+2.4*sun)/Math.PI;
       const rgb=linearToDisplay(new Uint8ClampedArray([c.getX(i)*light*255,c.getY(i)*light*255,c.getZ(i)*light*255,255]));
       out.push(p.getX(i),-p.getZ(i),p.getY(i),rgb[0],rgb[1],rgb[2]);
     }
   });
   return out;
 });
 if(!vertices.length||vertices.length%18)throw Error('Invalid SUV mesh');
 writeFileSync(process.argv[2],Buffer.from(new Float32Array(vertices).buffer));
 console.log('Hero triangles',vertices.length/18);
}finally{await browser.close()}
