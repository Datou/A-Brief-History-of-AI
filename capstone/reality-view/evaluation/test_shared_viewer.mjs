import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {strict as assert} from 'node:assert';
const file=resolve(process.argv[2],'layers/index.html');
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try{
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',error=>errors.push(String(error)));
  await page.goto(pathToFileURL(file).href);
  const result=await page.evaluate(async()=>{
    const el=id=>document.getElementById(id);
    async function check(...ids){
      await Promise.all(ids.map(async id=>{
        const img=el(id);
        await img.decode();
        if(img.naturalWidth!==640||img.naturalHeight!==360)throw Error(img.src);
      }));
    }
    const select=(id,i)=>{el(id).selectedIndex=i;el(id).onchange()};
    let views=0;
    for(let light=0;light<2;light++){
      select('light',light);
      for(let deg=8;deg<=68;deg++){
        el('yaw').value=deg;el('yaw').oninput();
        await check('on','off');views++;
      }
    }
    for(let i=0;i<3;i++)for(let j=0;j<4;j++)for(let k=0;k<8;k++)for(let m=0;m<3;m++){
      select('scene',i);select('time',j);select('pose',k);select('mode',m);
      await check('subject','compare');views++;
    }
    el('next').click();if(el('pose').selectedIndex!==0)throw Error('Next failed');
    el('prev').click();if(el('pose').selectedIndex!==7)throw Error('Previous failed');
    return views;
  });
  assert.equal(result,410);
  assert.deepEqual(errors,[]);
  console.log(result,'viewer states at 640x360');
} finally {await browser.close()}
