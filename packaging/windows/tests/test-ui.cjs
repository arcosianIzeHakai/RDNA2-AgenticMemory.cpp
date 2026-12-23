// SPDX-License-Identifier: MIT
// CPU-only DOM/network mocks. No server, model, external network or GPU calls.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync(path.join(__dirname,'../webui/app.js'),'utf8');let checks=0;
function check(value){checks++;assert.ok(value);}
class Element{constructor(){this.children=[];this.events={};this.value='';this.files=[];this.hidden=false;this.disabled=false;}append(...nodes){this.children.push(...nodes);}insertBefore(node){this.children.unshift(node);}replaceChildren(){this.children=[];}addEventListener(name,fn){this.events[name]=fn;}}
async function run(vision,image,cache={}){
 const elements=new Map(),posts=[];const get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
 const config={model:'example.gguf',label:'Example preset',vision,temperature:.1,systemRamCapGB:10,freeRamFloorGB:2.15,automaticSSD:cache.enabled,automaticSSDReason:cache.reason};
 const packets=[{choices:[{delta:{reasoning_content:'reason'}}]},{choices:[{delta:{content:'Hello <script>safe text</script>'}}]}];
 if(cache.source)packets.push({choices:[],timings:{cache_source:cache.source,cache_n:cache.tokens}});
 const text=packets.map(x=>'data: '+JSON.stringify(x)+'\r\n\r\n').join('')+'data: [DONE]\r\n\r\n';
 const encoded=new TextEncoder().encode(text);const chunks=[];for(let i=0;i<encoded.length;i+=7)chunks.push(encoded.slice(i,i+7));
 const fetch=async(url,options)=>{if(url==='launcher-config.json')return{ok:true,json:async()=>config};check(url==='/v1/chat/completions');posts.push(JSON.parse(options.body));let index=0;return{ok:true,body:{getReader:()=>({read:async()=>index<chunks.length?{value:chunks[index++],done:false}:{done:true}})}};};
 class Reader{readAsDataURL(){this.result='data:image/png;base64,dGVzdA==';this.onload();}}
 vm.runInNewContext(source,{document:{getElementById:get,createElement:()=>new Element()},fetch,TextDecoder,AbortController,FileReader:Reader,Error,JSON});
 await new Promise(resolve=>setImmediate(resolve));check(get('model').textContent==='Example preset');check(get('image-label').hidden===!vision);
 check(get('cache-mode').textContent.includes(cache.enabled===true?'ENABLED':cache.enabled===false?'OFF':'unavailable'));
 if(cache.enabled===true)check(get('cache-note').textContent.includes('admission checks'));
 if(cache.reason)check(get('cache-note').textContent.includes(cache.reason));
 get('system').value='Test system';get('prompt').value='Test prompt';if(image)get('image').files=[{size:10}];
 await get('chat').events.submit({preventDefault(){}});
 check(posts.length===1);const post=posts[0];check(post.max_tokens===32768);check(post.model==='example.gguf');check(post.parallel_tool_calls===false);check(post.cache_prompt===true);check(!Object.keys(post).some(key=>key.startsWith('_msty')));check(post.temperature===.1&&post.top_p===.95&&post.top_k===20);check(post.messages[0].role==='system');check(post.messages[0].content==='Test system');check(get('status').textContent==='Finished');check(get('send').disabled===false);check(get('stop').disabled===true);
 if(cache.source==='ssd'&&cache.tokens>0)check(get('cache-status').textContent.includes('from SSD'));
 else if(cache.source==='live'&&cache.tokens>0)check(get('cache-status').textContent.includes("model's memory"));
 else if(cache.source==='none'||cache.tokens===0)check(get('cache-status').textContent.includes('No reusable prefix'));
 else check(get('cache-status').textContent.includes('did not report'));
 const assistant=get('messages').children[1];check(assistant.children.at(-1).textContent==='Hello <script>safe text</script>');check(assistant.children[0].children[1].textContent==='reason');
 if(image)check(post.messages[1].content[1].image_url.url.startsWith('data:image/png;'));
 get('clear').events.click();check(get('messages').children.length===0);check(get('status').textContent==='New conversation');check(get('cache-status').textContent==='No request in this conversation yet.');
}
// Updated source cases below have NOT been executed in this change: user
// instructed that no further checks/tests be run after implementation edits.
(async()=>{await run(false,false,{enabled:false,source:'live',tokens:42,reason:'No valid policy'});await run(true,true,{enabled:true,source:'ssd',tokens:28704});await run(false,false,{enabled:true,source:'none',tokens:0});await run(false,false,{});console.log(JSON.stringify({pass:true,assertions:checks,server_model_or_GPU_calls:false,network:'mocked'}));})().catch(error=>{console.error(error);process.exitCode=1;});
