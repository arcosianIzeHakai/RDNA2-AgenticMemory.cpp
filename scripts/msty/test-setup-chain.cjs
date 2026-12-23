'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),vm=require('node:vm'),cp=require('node:child_process');
const guard=require('./patch-tool-guard.cjs'),chat=require('./patch-chat-id.cjs'),auto=require('./patch-model-selection-autoload.cjs');
const [input,dir]=process.argv.slice(2);
if(!input||!dir||!path.resolve(dir).toLowerCase().startsWith('d:\\')||fs.existsSync(dir))throw Error('Supply a new D: fixture directory');
fs.mkdirSync(dir,{recursive:true});
const copy=path.join(dir,'input.asar');fs.copyFileSync(input,copy,fs.constants.COPYFILE_EXCL);
const bridge=path.resolve(__dirname,'tool-guard-bridge.cjs');
const a=path.join(dir,'guard.asar'),b=path.join(dir,'chat.asar'),c=path.join(dir,'auto.asar');
const results=[guard.prepare(copy,a,bridge),chat.prepare(a,b),auto.prepare(b,c)];
assert.ok(results.every(r=>!r.alreadyPatched));
const checked=cp.spawnSync(process.execPath,[path.join(__dirname,'test-model-selection-autoload-v3.cjs'),c,'--expect-patched'],{encoding:'utf8'});
assert.equal(checked.status,0,checked.stderr);
const tools=chat,archive=tools.archive(c),fd=fs.openSync(c,'r');
try{
 const entry=tools.entries(archive.header).find(([n])=>n==='dist-electron/main/index.js')[1];
 const buf=Buffer.alloc(entry.size);assert.equal(fs.readSync(fd,buf,0,buf.length,archive.base+Number(entry.offset)),buf.length);
 const main=buf.toString('utf8');new vm.Script(main);
 assert.ok(main.includes(guard.MARKER)&&main.includes(auto.MSTY_301_MAIN_MARKER));
}finally{fs.closeSync(fd)}
console.log(JSON.stringify({passed:true,steps:['guard','chat','autoload'],results,installedAppModified:false},null,2));