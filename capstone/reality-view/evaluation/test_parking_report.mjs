import {chromium} from '../../../_audit/jev/node_modules/playwright/index.mjs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {readFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';

const folder=process.argv[2];
const {views,changes}=JSON.parse(readFileSync(resolve(folder,'summary.json')));
const keys=changes?['before','rv','hud','rgb']:['rv','hud','rgb'];
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
try {
 const page=await browser.newPage();
 const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(resolve(folder,'index.html')).href);
 let total=0;
 for(const [task,rows] of Object.entries(views)){
   await page.selectOption('#task',task);
   const count=await page.evaluate(async ({task,rows,keys})=>{
     const by=id=>document.getElementById(id);
     if(by('frame').options.length!==rows.length)throw Error('Missing views');
     by('frame').selectedIndex=rows.length-1;
     for(const row of rows){
       by('next').click();
       const stem=task+'/'+String(row.t).padStart(3,'0');
       for(const k of keys){
         const img=by(k);
         await img.decode();
         if(img.naturalWidth!==640||img.naturalHeight!==360||!img.src.endsWith('/'+stem+'-'+k+'.png'))throw Error(img.src);
       }
     }
     by('prev').click();
     if(by('frame').selectedIndex!==rows.length-2)throw Error('Navigation');
     return rows.length;
   },{task,rows,keys});
   total+=count;
 }
 assert.deepEqual(errors,[]);
 console.log('Verified',total*keys.length,'images at 640 x 360');
}finally{await browser.close()}
