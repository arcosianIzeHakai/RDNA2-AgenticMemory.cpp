/* Own integration code only. No Msty source or app archive is distributed. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const cp = require('node:child_process');
const CHUNK = 1024 * 1024, MAX_HEADER = 64 * CHUNK, MAX_SCRIPT = 16 * CHUNK;
const ANCHOR = 'te={model:oe,...q,messages:ee,abortSignal:C,';
const CALL = 'headers:_mstyDurableChatHeaders(B.metadata.providerId,{..._.modelUsageSourceMetadata,inferenceEndpoint:B.metadata.extras?.inferenceEndpoint},q.headers),';
const CALL_LEGACY = 'headers:_mstyDurableChatHeaders(B.metadata.providerId,_.modelUsageSourceMetadata,q.headers),';
const FUNCTION = 'function nF(e=dn())';

function entries(header, prefix = '', out = []) {
  for (const [name, value] of Object.entries(header.files || {})) {
    const key = prefix ? prefix + '/' + name : name;
    if (value.files) entries(value, key, out); else out.push([key, value]);
  }
  return out;
}
function exactRead(fd, size, at) {
  const out = Buffer.alloc(size); let done = 0;
  while (done < size) { const n = fs.readSync(fd, out, done, size - done, at + done); if (!n) throw Error('Truncated ASAR'); done += n; }
  return out;
}
function archive(file) {
  const fd = fs.openSync(file, 'r');
  try {
    const b = exactRead(fd, 16, 0), size = fs.fstatSync(fd).size;
    const outer = b.readUInt32LE(0), headerSize = b.readUInt32LE(4), payload = b.readUInt32LE(8), jsonSize = b.readUInt32LE(12);
    if (outer !== 4 || headerSize !== payload + 4 || headerSize > MAX_HEADER || jsonSize > payload - 4) throw Error('Unsupported ASAR framing');
    const header = JSON.parse(exactRead(fd, jsonSize, 16).toString('utf8')), base = headerSize + 8;
    for (const [, e] of entries(header)) if (e.offset !== undefined && !e.unpacked) {
      const at = Number(e.offset); if (!Number.isSafeInteger(at) || at < 0 || !Number.isSafeInteger(e.size) || e.size < 0 || base + at + e.size > size) throw Error('Invalid ASAR entry bounds');
    }
    return {header, base, size};
  } finally { fs.closeSync(fd); }
}
function encode(header) {
  const json = Buffer.from(JSON.stringify(header)), padding = (4 - json.length % 4) % 4, payload = json.length + padding + 4;
  const lead = Buffer.alloc(16); lead.writeUInt32LE(4, 0); lead.writeUInt32LE(payload + 4, 4); lead.writeUInt32LE(payload, 8); lead.writeUInt32LE(json.length, 12);
  return Buffer.concat([lead, json, Buffer.alloc(padding)]);
}
function digest(fd, at, size, blockSize = 0) {
  if (blockSize && (!Number.isSafeInteger(blockSize) || blockSize < 1 || blockSize > MAX_HEADER)) throw Error('Unsupported integrity block size');
  const whole = crypto.createHash('sha256'), blocks = [], buffer = Buffer.alloc(CHUNK); let block = crypto.createHash('sha256'), used = 0;
  while (size) {
    const take = Math.min(buffer.length, size, blockSize ? blockSize - used : size), n = fs.readSync(fd, buffer, 0, take, at);
    if (n !== take) throw Error('Truncated ASAR payload');
    const part = buffer.subarray(0, n); whole.update(part); if (blockSize) { block.update(part); used += n; }
    size -= n; at += n;
    if (blockSize && used === blockSize) { blocks.push(block.digest('hex')); block = crypto.createHash('sha256'); used = 0; }
  }
  if (blockSize && (used || !blocks.length)) blocks.push(block.digest('hex'));
  return {hash:whole.digest('hex'), blocks};
}
function sha(file) { const fd=fs.openSync(file,'r'); try{return digest(fd,0,fs.fstatSync(fd).size).hash;}finally{fs.closeSync(fd);} }
function copy(fd, out, at, size) {
  const buffer = Buffer.alloc(CHUNK);
  while (size) { const n=fs.readSync(fd,buffer,0,Math.min(size,buffer.length),at); if(!n)throw Error('Truncated source'); fs.writeSync(out,buffer,0,n); at+=n;size-=n; }
}
function count(source, needle) { return source.split(needle).length - 1; }
function prepare(source, output) {
  if (path.resolve(source) === path.resolve(output)) throw Error('Candidate output must differ from source');
  const old=archive(source), fd=fs.openSync(source,'r'); let candidates=[], installed=[];
  try {
    for (const [name,e] of entries(old.header)) {
      if (!/^\.output\/public\/_nuxt\/[^/]+\.js$/.test(name) || e.unpacked || e.offset===undefined || e.size>MAX_SCRIPT) continue;
      const text=exactRead(fd,e.size,old.base+Number(e.offset)).toString('utf8');
      if (text.includes('_mstyDurableChatHeaders')) {
        if (count(text,'function _mstyDurableChatHeaders(')!==1) throw Error('Unrecognized existing chat identity patch');
        if (count(text,CALL)===1) installed.push(name);
        else if (count(text,CALL_LEGACY)===1) candidates.push({name,e,text,upgrade:true});
        else throw Error('Unrecognized existing chat identity call; app unchanged');
      } else if (text.includes(ANCHOR)) candidates.push({name,e,text,upgrade:false});
    }
    if (installed.length===1 && candidates.length===0) return {alreadyPatched:true,entry:installed[0],sourceSha256:sha(source)};
    if(installed.length || candidates.length!==1)throw Error('Unsupported Msty build: a unique supported request builder was not found; app unchanged');
    const target=candidates[0];
    const helper=fs.readFileSync(path.join(__dirname,'durable-chat-headers.js'),'utf8');
    let patchedText;
    if (target.upgrade) {
      const helperStart=target.text.indexOf('function _mstyDurableChatHeaders(');
      const helperEnd=target.text.indexOf('\n}',helperStart);
      if (helperStart<0 || helperEnd<0) throw Error('Existing identity hook boundary is unsupported; app unchanged');
      patchedText=target.text.slice(0,helperStart)+helper.trimEnd()+target.text.slice(helperEnd+2);
      patchedText=patchedText.replace(CALL_LEGACY,CALL);
    } else {
      if(count(target.text,ANCHOR)!==1 || count(target.text,FUNCTION)!==1)throw Error('Unsupported or ambiguous request builder; app unchanged');
      patchedText=target.text.replace(FUNCTION,helper+'\n'+FUNCTION).replace(ANCHOR,'te={model:oe,...q,'+CALL+'messages:ee,abortSignal:C,');
    }
    const body=Buffer.from(patchedText);
    const header=structuredClone(old.header), list=entries(header), changed=list.find(([n])=>n===target.name)[1];
    const boundary=Number(target.e.offset)+target.e.size, delta=body.length-target.e.size, blockSize=target.e.integrity?.blockSize || 4*CHUNK;
    if(!Number.isSafeInteger(blockSize) || blockSize<1 || blockSize>MAX_HEADER)throw Error('Unsupported integrity block size');
    changed.size=body.length;
    const blocks=[];for(let i=0;i<body.length;i+=blockSize)blocks.push(crypto.createHash('sha256').update(body.subarray(i,i+blockSize)).digest('hex'));
    changed.integrity={algorithm:'SHA256',hash:crypto.createHash('sha256').update(body).digest('hex'),blockSize,blocks};
    for(const [name,e] of list)if(name!==target.name && e.offset!==undefined && !e.unpacked && Number(e.offset)>=boundary)e.offset=String(Number(e.offset)+delta);
    const out=fs.openSync(output,'wx');try{fs.writeSync(out,encode(header));copy(fd,out,old.base,Number(target.e.offset));fs.writeSync(out,body);copy(fd,out,old.base+boundary,old.size-old.base-boundary);fs.fsyncSync(out);}finally{fs.closeSync(out);}
    const newer=archive(output), newEntries=new Map(entries(newer.header)), checkFd=fs.openSync(output,'r');let unchanged=0;
    try{
      for(const [name,e] of entries(old.header)) {
        const other=newEntries.get(name);if(!other)throw Error('Archive inventory changed');
        if(e.offset===undefined || e.unpacked){if(JSON.stringify(e)!==JSON.stringify(other))throw Error('Unpacked metadata changed');continue;}
        const got=digest(checkFd,newer.base+Number(other.offset),other.size,other.integrity?.blockSize || 0);
        if(name===target.name){if(got.hash!==changed.integrity.hash || JSON.stringify(got.blocks)!==JSON.stringify(changed.integrity.blocks))throw Error('Patched integrity mismatch');}
        else {
          const original=digest(fd,old.base+Number(e.offset),e.size,e.integrity?.blockSize || 0);
          if(got.hash!==original.hash)throw Error('Unrelated app file changed');
          if(e.integrity && (e.integrity.algorithm!=='SHA256' || e.integrity.hash!==original.hash || JSON.stringify(e.integrity.blocks)!==JSON.stringify(original.blocks) || JSON.stringify(other.integrity)!==JSON.stringify(e.integrity)))throw Error('Unrelated archive integrity mismatch');
          unchanged++;
        }
      }
      if(newEntries.size!==entries(old.header).length)throw Error('Archive inventory changed');
    } finally{fs.closeSync(checkFd);}
    return {alreadyPatched:false,entry:target.name,sourceSha256:sha(source),outputSha256:sha(output),unchangedPackedFiles:unchanged,chunkBytes:CHUNK,headerLimitBytes:MAX_HEADER,scriptLimitBytes:MAX_SCRIPT};
  } finally{fs.closeSync(fd);}
}
function assertClosed(appExe) {
  if(process.platform!=='win32')throw Error('This launcher supports Windows only');
  const literal=appExe.replace(/'/g,"''");
  const script="$ErrorActionPreference='Stop'; $x=@(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -eq '"+literal+"' -and $_.ProcessId -ne "+process.pid+" }); if($x.Count){ exit 9 }";
  try{cp.execFileSync('powershell.exe',['-NoProfile','-NonInteractive','-Command',script],{windowsHide:true,stdio:'pipe'});}catch(e){throw Error(e.status===9?'Close Msty Studio completely, then run this launcher again. No process was stopped.':'Could not verify that Msty is closed; app unchanged');}
}
function install(appExe, verifyClosed=assertClosed) {
  const asar=path.join(path.dirname(appExe),'resources','app.asar');verifyClosed(appExe);
  const stamp=new Date().toISOString().replace(/[^0-9]/g,''), temp=asar+'.rdna2-chat-id-'+stamp+'.tmp';
  let result;
  try{
    result=prepare(asar,temp);if(result.alreadyPatched)return result;
    verifyClosed(appExe);if(sha(asar)!==result.sourceSha256)throw Error('App changed during preparation; installation cancelled');
    const backup=asar+'.before-rdna2-chat-id-'+stamp;
    fs.copyFileSync(asar,backup,fs.constants.COPYFILE_EXCL);
    if(sha(backup)!==result.sourceSha256)throw Error('Backup verification failed; app unchanged');
    if(sha(asar)!==result.sourceSha256)throw Error('App changed before replacement; installation cancelled');
    fs.renameSync(temp,asar);
    if(sha(asar)!==result.outputSha256)throw Error('Installed archive hash differs; restore the verified backup');
    return {...result,installed:true,backup,scope:'durable local chat identity header only; not full persona/skills/runtime setup'};
  } finally{if(fs.existsSync(temp))fs.unlinkSync(temp);}
}
if(require.main===module){try{const at=process.argv.indexOf('--app-exe'),app=at>=0?process.argv[at+1]:process.execPath;if(!app || !fs.existsSync(app))throw Error('Supply --app-exe with the installed MstyStudio.exe path');console.log(JSON.stringify(install(path.resolve(app)),null,2));}catch(e){console.error(e.message);process.exitCode=1;}}
module.exports={archive,encode,entries,prepare,install,sha,ANCHOR,FUNCTION,CALL,CALL_LEGACY};
