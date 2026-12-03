import { chromium } from 'playwright-core'
const exe = process.env.CHROME_PATH || '/usr/bin/chromium';
const b=await chromium.launch({executablePath:exe,args:['--no-sandbox','--font-render-hinting=none']});
const p=await b.newPage();
const here = new URL('.', import.meta.url).pathname;
await p.goto('file://' + here + 'paper.html', {waitUntil:'load'});
await p.evaluate(()=>document.fonts.ready);
await p.waitForTimeout(500);
await p.pdf({path: here + '长明_v3.2_送审稿.pdf', format:'A4', printBackground:true,
  displayHeaderFooter:true,
  margin:{top:'20mm',bottom:'18mm',left:'22mm',right:'22mm'},
  footerTemplate:'<div style="width:100%;font-size:8.5px;color:#666;text-align:center;font-family:sans-serif;">第 <span class="pageNumber"></span> 页 / 共 <span class="totalPages"></span> 页</div>',
  headerTemplate:'<div></div>'});
await b.close();
console.log('done');
