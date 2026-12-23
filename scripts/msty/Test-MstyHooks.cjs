// Read-only self-test for the installed RDNA2 Msty hooks.
// Validates the patched app.asar entries, the runtime-policy locator and the
// per-model preset/policy documents. Never starts Msty or the runtime.
// Usage: node Test-MstyHooks.cjs [--asar PATH] [--locator PATH] [--guard-dir PATH] [--endpoint URL]
// --endpoint adds read-only live checks of the managed runtime's manifest,
// feature registry and /v1/runtime op table.
'use strict';
const fs = require('fs');
const path = require('path');
const os = require('os');

const failures = [];
const checks = [];
function check(name, condition, detail) {
  const ok = !!condition;
  checks.push({ name, ok, ...(detail === undefined ? {} : { detail }) });
  if (!ok) failures.push(name + (detail === undefined ? '' : ': ' + detail));
  return ok;
}

function readAsar(file) {
  const fd = fs.openSync(file, 'r');
  let baseOffset;
  const entries = [];
  try {
    const sizeBuf = Buffer.alloc(16);
    fs.readSync(fd, sizeBuf, 0, 16, null);
    const jsonSize = sizeBuf.readUInt32LE(12);
    const headerBuf = Buffer.alloc(jsonSize);
    fs.readSync(fd, headerBuf, 0, jsonSize, 16);
    const header = JSON.parse(headerBuf.toString('utf8'));
    baseOffset = (16 + jsonSize + 3) & ~3;
    const walk = (node, prefix) => {
      for (const [name, entry] of Object.entries(node.files || {})) {
        const full = prefix ? prefix + '/' + name : name;
        if (entry.files) walk(entry, full);
        else entries.push({ path: full, size: entry.size, offset: Number(entry.offset), unpacked: !!entry.unpacked });
      }
    };
    walk(header, '');
  } finally {
    fs.closeSync(fd);
  }
  const read = (name) => {
    const entry = entries.find((e) => e.path === name);
    if (!entry || entry.unpacked || !Number.isFinite(entry.offset)) throw new Error('missing packed asar entry: ' + name);
    const buf = Buffer.alloc(entry.size);
    const handle = fs.openSync(file, 'r');
    try { fs.readSync(handle, buf, 0, entry.size, baseOffset + entry.offset); } finally { fs.closeSync(handle); }
    return buf;
  };
  return { entries, read };
}

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) {
    if (!argv[i].startsWith('--') || argv[i + 1] === undefined) throw new Error('usage: Test-MstyHooks.cjs [--asar PATH] [--locator PATH] [--guard-dir PATH] [--endpoint URL]');
    out[argv[i].slice(2)] = argv[i + 1];
  }
  return out;
}

const root = path.resolve(__dirname, '..', '..');
const options = parseArgs(process.argv.slice(2));
const asarPath = options.asar || path.join(process.env.ProgramFiles || 'C:\\Program Files', 'MstyStudio', 'resources', 'app.asar');
const locatorPath = options.locator || path.join(process.env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming'), 'MstyStudio', 'rdna2-runtime.json');
const guardDir = options['guard-dir'] || path.join(root, 'user-data', 'tool-guard');

// Optional live surface: only GETs plus one deliberately unknown op.
async function checkLive(endpoint) {
  const base = String(endpoint).replace(/\/+$/, '');
  const request = async (route, init) => {
    const response = await fetch(base + route, { redirect: 'error', ...init });
    const text = await response.text();
    let body;
    try { body = JSON.parse(text); } catch { body = text; }
    return { response, body };
  };
  const marker = await request('/rdna2/status');
  check('live runtime marker', marker.response.ok && marker.body?.implementation === 'rdna2-managed-runtime', marker.body?.implementation);
  check('live runtime manifest has features', Array.isArray(marker.body?.features) && marker.body.features.length > 0, Array.isArray(marker.body?.features) ? marker.body.features.join(',') : marker.body?.features);
  const features = await request('/v1/runtime/features');
  check('live /v1/runtime/features responds', features.response.ok && features.body?.ok === true, features.response.status);
  const list = Array.isArray(features.body?.features) ? features.body.features : [];
  check('live feature registry is non-empty', list.length > 0, list.length);
  for (const feature of list) {
    check('live feature ' + feature.name + ' has enabled state', typeof feature.enabled === 'boolean');
    check('live feature ' + feature.name + ' has object config', feature.config && typeof feature.config === 'object' && !Array.isArray(feature.config));
    check('live feature ' + feature.name + ' has a bounded icon id', typeof feature.icon === 'string' && feature.icon.length <= 64, feature.icon);
  }
  const unknown = await request('/v1/runtime', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ op: 'runtime.subq.self-test.unknown' }),
  });
  check('live op table rejects an unknown op with 404', unknown.response.status === 404, unknown.response.status);
  const ops = Array.isArray(unknown.body?.available_ops) ? unknown.body.available_ops : [];
  check('live op table lists the feature ops', ops.includes('runtime.features.get') && ops.includes('runtime.features.post'), ops.length);
  check('live op table lists the newer runtime ops',
    ['runtime.argus.get', 'runtime.standing-orders.get', 'runtime.scheduler.get', 'runtime.definition-of-done.get', 'runtime.triggers.get']
      .every((op) => ops.includes(op)), ops.length);
}

(async () => {
try {
  const archive = readAsar(asarPath);
  const main = archive.read('dist-electron/main/index.js').toString('utf8');
  const renderer = archive.read('.output/public/_nuxt/CRwkvIPa.js').toString('utf8');

  const currentLocator = JSON.parse(fs.readFileSync(locatorPath, 'utf8').replace(/^\uFEFF/, ''));
  if (currentLocator.schema === 2) {
    for (const marker of [
      'RDNA2_TOOL_CATALOG_V1', 'RDNA2_TOOL_GUARD_V1',
      'RDNA2_TOOL_CALL_IDENTITY_V1', 'RDNA2_TOOL_ERROR_PASSTHROUGH_V1',
      'RDNA2_MSTY_301_SHARED_RUNTIME_MODEL_SELECTION',
      'RDNA2_MSTY_301_SELECTION_SINGLEFLIGHT', 'rdna2:msty:prepare-selected-model'
    ]) check('main marker ' + marker, main.includes(marker));
    check('renderer chat identity', renderer.includes('RDNA2_MSTY_IDENTITY_V1'));
    check('renderer selection adapter', renderer.includes('RDNA2_MSTY_301_AUTOLOAD_ON_MODEL_SELECTION'));
    check('absolute policy path', typeof currentLocator.policyPath === 'string' && path.isAbsolute(currentLocator.policyPath) && path.basename(currentLocator.policyPath) === 'auto-ssd-policy.json');
    check('absolute archive path', typeof currentLocator.archivePath === 'string' && path.isAbsolute(currentLocator.archivePath));
    check('router command exists', typeof currentLocator.routerCommand === 'string' && path.isAbsolute(currentLocator.routerCommand) && fs.existsSync(currentLocator.routerCommand));
    const guard = options['guard-dir'] || path.join(path.dirname(currentLocator.policyPath), 'tool-guard');
    const config = JSON.parse(fs.readFileSync(path.join(guard, 'tool-guard-config.json'), 'utf8').replace(/^\uFEFF/, ''));
    check('guard Python exists', typeof config.python === 'string' && fs.existsSync(config.python));
    check('guard script exists', typeof config.guardScript === 'string' && fs.existsSync(config.guardScript));
    check('guard bridge exists', fs.existsSync(path.join(guard, 'tool-guard-bridge.cjs')));
    check('guard requires chat identity', config.requireConversationBranchTurnIdentity === true);
    let policyModels = 0;
    const policyPending = !fs.existsSync(currentLocator.policyPath);
    if (!policyPending) {
      const policy = JSON.parse(fs.readFileSync(currentLocator.policyPath, 'utf8').replace(/^\uFEFF/, ''));
      check('policy schema 4', policy.schema === 4);
      check('policy prefix mode', policy.prefix_mode === 'incremental_pre_prompt_v1');
      check('policy cache directory', typeof policy.cache_dir === 'string' && path.isAbsolute(policy.cache_dir));
      check('policy entries array', Array.isArray(policy.entries));
      check('policy derived IDs array when present', policy.native_derived_models === undefined || Array.isArray(policy.native_derived_models));
      policyModels = new Set([...(policy.entries || []).map(e => e.model_id), ...(policy.native_derived_models || [])]).size;
    }
    if (options.endpoint) {
      const base = options.endpoint.replace(/\/+$/, '').replace(/\/v1$/, '');
      const url = new URL(base);
      check('loopback endpoint', url.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(url.hostname));
      if (!failures.length) {
        const statusResponse = await fetch(base + '/rdna2/status', {redirect:'error'});
        const status = await statusResponse.json();
        check('managed router model selection', statusResponse.ok && status.implementation === 'rdna2-managed-runtime' && status.schema === 1 && status.features?.includes('model-selection'));
        const modelsResponse = await fetch(base + '/models', {redirect:'error'});
        const models = await modelsResponse.json();
        check('router model catalog', modelsResponse.ok && Array.isArray(models.data));
      }
    }
    const result = {passed: failures.length === 0, checks: checks.length, failed: failures.length, policyPending, policyModels, failures};
    console.log(JSON.stringify(result, null, 2));
    process.exitCode = result.passed ? 0 : 1;
    return;
  }

  // Every hook marker the installed integration depends on, one assertion each.
  for (const marker of [
    'RDNA2_AUTO_MODEL_SETTINGS_FROM_POLICY',
    'RDNA2_MSTY_MEMORY_ARCHIVE_PATH',
    'RDNA2_VALIDATED_PLE_PRESET_FLAGS',
    'RDNA2_MSTY_SERVICE_START_SINGLEFLIGHT',
    'RDNA2_TOOL_CATALOG_V1',
    'RDNA2_TOOL_GUARD_V1',
    'RDNA2_TOOL_CALL_IDENTITY_V1',
    'RDNA2_TOOL_ERROR_PASSTHROUGH_V1',
    'RDNA2_GENERIC_MODEL_SELECTION_AUTOLOAD',
    'RDNA2_GENERIC_REGISTERED_LOCAL_SETUP_SCOPE',
  ]) check('main marker ' + marker, main.includes(marker));
  check('main reads the runtime policy locator', main.includes('rdna2-runtime.json'));
  check('renderer restores model selection autoload', renderer.includes('RDNA2_AUTOLOAD_ON_RESTORED_MODEL_SELECTION'));
  check('no literal cache-off environment is set', !/MSTY_AUTO_SSD_CACHE_DISABLED\s*[:=]\s*["']?1/.test(main));

  // The locator must point at the active policy and archive, and the policy's
  // sidecar must carry each model's own SSD checkpoint settings.
  const locator = JSON.parse(fs.readFileSync(locatorPath, 'utf8').replace(/^\uFEFF/, ''));
  check('locator schema', locator.schema === 1, locator.schema);
  check('locator policy path is absolute policy.json',
    typeof locator.policyPath === 'string' && path.isAbsolute(locator.policyPath) && path.basename(locator.policyPath).toLowerCase() === 'policy.json', locator.policyPath);
  check('locator archive path is absolute', typeof locator.archivePath === 'string' && path.isAbsolute(locator.archivePath), locator.archivePath);
  const policy = JSON.parse(fs.readFileSync(locator.policyPath, 'utf8'));
  check('policy schema 4', policy.schema === 4, policy.schema);
  check('policy prefix mode', policy.prefix_mode === 'incremental_pre_prompt_v1', policy.prefix_mode);
  check('policy has models', Array.isArray(policy.entries) && policy.entries.length > 0, policy.entries && policy.entries.length);
  const ids = new Set();
  for (const entry of policy.entries || []) {
    const context = entry.identity && entry.identity.config ? entry.identity.config : {};
    check('policy entry ' + entry.model_id + ' has an SSD cache directory', typeof entry.cache_dir === 'string' && entry.cache_dir.length > 0);
    check('policy entry ' + entry.model_id + ' keeps a positive per-model allowance', Number(entry.max_model_bytes) > 0, entry.max_model_bytes);
    check('policy entry ' + entry.model_id + ' keeps SSD checkpoints', Number(context.n_ctx_checkpoints) >= 1, context.n_ctx_checkpoints);
    check('policy entry ' + entry.model_id + ' keeps its context', Number(context.n_ctx) > 0, context.n_ctx);
    check('policy entry ' + entry.model_id + ' keeps its batch', Number(context.n_batch) > 0 && Number(context.n_ubatch) > 0, context.n_batch + '/' + context.n_ubatch);
    check('policy entry ' + entry.model_id + ' is unique', !ids.has(entry.model_id), entry.model_id);
    ids.add(entry.model_id);
  }
  const sidecarPath = path.join(path.dirname(locator.policyPath), 'model-presets.json');
  const sidecar = JSON.parse(fs.readFileSync(sidecarPath, 'utf8'));
  check('preset sidecar schema 1', sidecar.schema === 1, sidecar.schema);
  check('preset sidecar has profiles', Array.isArray(sidecar.profiles) && sidecar.profiles.length > 0, sidecar.profiles && sidecar.profiles.length);
  for (const profile of sidecar.profiles || []) {
    const flags = profile.flags || {};
    check('preset ' + profile.model_id + ' saves SSD checkpoints', Number(flags['ctx-checkpoints']) >= 1, flags['ctx-checkpoints']);
    check('preset ' + profile.model_id + ' keeps its context', Number(flags.c) > 0, flags.c);
    check('preset ' + profile.model_id + ' keeps its batch', Number(flags.b) > 0 && Number(flags.ub) > 0, flags.b + '/' + flags.ub);
    check('preset ' + profile.model_id + ' has no SSD-off flag', !Object.keys(flags).some((key) => /ssd.*(off|disabled?)/i.test(key)));
  }

  // The external guard is part of the hook; its config and files must resolve.
  const config = JSON.parse(fs.readFileSync(path.join(guardDir, 'tool-guard-config.json'), 'utf8').replace(/^\uFEFF/, ''));
  check('guard config state directory', typeof config.stateDirectory === 'string' && path.isAbsolute(config.stateDirectory), config.stateDirectory);
  check('guard python exists', fs.existsSync(config.python), config.python);
  check('guard script exists', fs.existsSync(config.guardScript), config.guardScript);
  check('guard bridge exists', fs.existsSync(path.join(guardDir, 'tool-guard-bridge.cjs')));
  check('guard requires stable chat identity', config.requireConversationBranchTurnIdentity === true);

  if (options.endpoint) await checkLive(options.endpoint);

  const result = {
    passed: failures.length === 0,
    checks: checks.length,
    failed: failures.length,
    asar: asarPath,
    locator: locatorPath,
    policy_models: policy.entries ? policy.entries.length : 0,
    preset_profiles: sidecar.profiles ? sidecar.profiles.length : 0,
    failures,
  };
  console.log(JSON.stringify(result, null, 2));
  process.exitCode = result.passed ? 0 : 1;
} catch (error) {
  console.log(JSON.stringify({ passed: false, checks: checks.length, error: error.message }, null, 2));
  process.exitCode = 1;
}
})();
