import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {strict as assert} from 'node:assert';
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
try{
 const page=await browser.newPage();
 const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(resolve(process.argv[2],'index.html')).href);
 const count=await page.evaluate(async()=>{
  const by=s=>document.getElementById(s);
  const viewed=new Set();
  for(let i=0;i<45;i++){
   const stem=by('job').value+'/'+by('t').value+'-'+by('angle').value;
   for(const key of ['before','rv','rgb','hud']){
    const img=by(key);
    await img.decode();
    if(img.naturalWidth!==640||img.naturalHeight!==360||!img.src.endsWith('/'+stem+'-'+key+'.png'))throw Error(img.src);
   }
   viewed.add(stem);by('next').click();
  }
  by('back').click();
  if(by('job').value!=='yield' && by('job').value!=='stop')throw Error('Bad navigation');
  return viewed.size;
 });
 assert.equal(count,45);
 assert.deepEqual(errors,[]);
 console.log('Verified 45 cases, 180 images at 640 x 360');
}finally{await browser.close()}
