'use strict';
// The input archive is opened read-only. All patch output stays in the supplied D: fixture.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const http = require('node:http');
const tools = require('./patch-chat-id.cjs');
const patcher = require('./patch-model-selection-autoload.cjs');
const [input, dir] = process.argv.slice(2);
if (!input || !dir || !path.resolve(dir).toLowerCase().startsWith('d:\\')) throw Error('Supply archive and D: fixture directory');
fs.mkdirSync(dir, {recursive:true});
const copy = path.join(dir,'input.asar'), output = path.join(dir,'patched.asar');
fs.copyFileSync(input, copy, fs.constants.COPYFILE_EXCL);
const receipt = patcher.prepare(copy, output);
assert.equal(receipt.alreadyPatched,false);
const archive=tools.archive(output), fd=fs.openSync(output,'r');
const entry=tools.entries(archive.header).find(([n])=>n==='dist-electron/main/index.js')[1];
const bytes=Buffer.alloc(entry.size);
assert.equal(fs.readSync(fd,bytes,0,bytes.length,archive.base+Number(entry.offset)),bytes.length);
fs.closeSync(fd);
const main=bytes.toString('utf8');
const begin=main.indexOf('async (_event, args) => {',main.indexOf(patcher.MSTY_301_CHANNEL));
const end=main.indexOf('\n  });',begin);
assert.ok(begin>=0&&end>begin);
const handlerText=main.slice(begin,end)+'}';
const requests=[];let state='unloaded',loads=0;
const server=http.createServer((req,res)=>{
 let body='';req.on('data',chunk=>body+=chunk);req.on('end',()=>{
  requests.push([req.method,req.url]);
  res.setHeader('content-type','application/json');
  if(req.url==='/rdna2/status')return res.end(JSON.stringify({implementation:'rdna2-managed-runtime',schema:1,features:['model-selection']}));
  if(req.url==='/models')return res.end(JSON.stringify({data:[{id:'fixture.gguf',status:{value:state,preset:'ctx-size = 262144\nbatch-size = 512\nspec-type = sssd'}}]}));
  if(req.url==='/models/load'){
   assert.deepEqual(JSON.parse(body),{model:'fixture.gguf'});loads++;state='loaded';return res.end('{"success":true}');
  }
  res.statusCode=404;res.end('{}');
 });
});
(async()=>{
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 try{
  const handler=vm.runInNewContext('('+handlerText+')',{URL,AbortController,fetch,Date,Promise,JSON,Error,
    setTimeout:(fn,ms)=>setTimeout(fn,ms===1000?10:ms),clearTimeout,_rdna2SelectionFlights:new Map()});
  const args={endpoint:'http://127.0.0.1:'+server.address().port+'/v1',modelId:'fixture.gguf'};
  const results=await Promise.all([handler({},args),handler({},args)]);
  assert.equal(loads,1);assert.ok(results.every(r=>r.ready&&r.managed));
  await handler({},args);assert.equal(loads,1);
  await assert.rejects(()=>handler({},{...args,modelId:'missing.gguf'}),/not present/);
  assert.equal((await handler({},{endpoint:'https://example.com/v1',modelId:'fixture.gguf'})).managed,false);
  assert.equal(patcher.patchSource(main).alreadyPatched,true);
  console.log(JSON.stringify({passed:true,receipt,loads,requests,installedAppModified:false},null,2));
 }finally{server.close()}
})().catch(e=>{server.close();console.error(e);process.exitCode=1});