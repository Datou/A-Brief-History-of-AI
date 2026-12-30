import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {strict as assert} from 'node:assert';

const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try {
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(resolve(process.argv[2],'stream/walls/index.html')).href);
  const count=await page.evaluate(async()=>{
    const by=id=>document.getElementById(id);
    async function check(mode,base){
      by(mode).click();
      for(const [id,m] of [['before','local'],['after',mode]]){
        const img=by(id);
        await img.decode();
        if(!img.src.endsWith('/'+base+'/wall-'+m+'.png') || img.naturalWidth!==640 || img.naturalHeight!==360)throw Error(img.src);
      }
    }
    async function refs(){
      for(const id of ['truth','reveal']){
        const img=new Image();
        img.src=by(id).href;
        await img.decode();
        if(img.naturalWidth!==640 || img.naturalHeight!==360) throw Error(img.src);
      }
    }
    await check('road',49);
    await refs();
    for(let a=9;a<=99;a++){
      by('yaw').value=a;
      by('yaw').dispatchEvent(new Event('input'));
      for(const m of ['road','all']) await check(m,a);
    }
    by('reset').click();
    await check('road',49);
    const clip=by('clip');
    for(let k=1;k<clip.length;k++){
      clip.selectedIndex=k;
      clip.dispatchEvent(new Event('change'));
      for(const m of ['road','all']) await check(m,clip.value);
      await refs();
    }
    return clip.length-1;
  });
  assert.equal(count,32);
  assert.deepEqual(errors,[]);
  console.log('Verified 91 angles, 32 regression views and 33 pairs of references');
} finally {await browser.close()}
