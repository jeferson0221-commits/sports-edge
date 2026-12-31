/* Newest from the internet first. If that fails, the copy saved on this phone, marked so the app can say so. */
const C='sports-edge-1',SHELL=['./','index.html','manifest.webmanifest','icons/icon-180.png','icons/icon-192.png','fonts/barlow-500.woff2','fonts/barlow-600.woff2','fonts/barlow-700.woff2','fonts/barlow-condensed-700.woff2'];
const DATA=['status','board','why','brief','record','players_nba','players_nfl','rotations_nba','facts','factors_context','factors_nba','factors_cbb','factors_nfl','factors_cfb','backtest_nba','backtest_cbb','backtest_nfl','backtest_cfb'].map(n=>'data/'+n+'.json');
addEventListener('install',e=>{skipWaiting();e.waitUntil(caches.open(C).then(async c=>{await c.addAll(SHELL);await Promise.allSettled(DATA.map(u=>c.add(u)))}))});
addEventListener('activate',e=>e.waitUntil((async()=>{for(const k of await caches.keys())if(k!==C)await caches.delete(k);await clients.claim()})()));
const saved=async(c,key)=>{const r=await c.match(key,{ignoreSearch:true});if(!r)return;const h=new Headers(r.headers);h.set('x-saved-copy','1');return new Response(r.body,{status:200,headers:h})};
addEventListener('fetch',e=>{const u=new URL(e.request.url),base=new URL('./',location).pathname;
 if(e.request.method!=='GET'||u.origin!==location.origin||/install|\.mobileconfig$/.test(u.pathname))return;
 const page=e.request.mode==='navigate',key=page?base+'index.html':u.pathname,still=/\/(fonts|icons)\//.test(u.pathname);
 e.respondWith((async()=>{const c=await caches.open(C);if(still){const r=await c.match(key);if(r)return r}
  const stop=new AbortController(),t=setTimeout(()=>stop.abort(),page?5000:12000);
  try{const r=await fetch(page?u.href:e.request,{signal:stop.signal,...(page?{cache:'no-cache'}:{})});if(r.ok){e.waitUntil(c.put(key,r.clone()));return r}return r.status>=500&&await saved(c,key)||r}
  catch(x){const r=await saved(c,key);if(r)return r;throw x}finally{clearTimeout(t)}})())});
