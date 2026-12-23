'use strict';
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { patchSource, ARCHIVE_ENV_MARKER, SERVICE_START_ANCHOR, SERVICE_HEALTH_ANCHOR } = require('./patch-model-selection-autoload.cjs');

const source = [
  `function createMstyLocalModelReadiness(deps) {
  const qualified = new Set([
  ]);
  async function prepare(args) {
    if (!args || typeof args.modelId !== "string" || !qualified.has(args.modelId)) {
      throw new Error("Only the seven qualified local models can be prepared");
    }
    if (String(deps.modelsMax()) !== "1") throw new Error("Model selection requires single-model GPU residency");
        if (others.length) throw new Error("Multiple loaded models violate the residency limit");
  }
}


const mstyLocalModelReadiness = {};`,
  `function createMstyLocalChatSnapshotReader(deps) {
  const qualified = new Set([
  ]);
    if (!args || typeof args.modelId !== "string" || !qualified.has(args.modelId)) return { scope: false };
  const parseMemories = value => value;
}
function registerMstyLocalChatSetupIPC() {}`, 
  `async function refreshProfiles() {
  for (const profile of profiles) {
    const profilePath = "C:\\\\fixture\\\\profiles.json";
    if (!profile || profile.status !== "validated_fast_full_tool" || !installedIds.has(profile.model_id)) continue;
  }
}`,
  `class SyntheticService {
${SERVICE_START_ANCHOR}
${SERVICE_HEALTH_ANCHOR}  }
}`
].join('\n');

const first = patchSource(source);
assert.equal(first.alreadyPatched, false);
assert.match(first.source, /RDNA2_GENERIC_MODEL_SELECTION_AUTOLOAD/);
assert.match(first.source, /RDNA2_GENERIC_REGISTERED_LOCAL_SETUP_SCOPE/);
assert.match(first.source, /RDNA2_AUTO_MODEL_SETTINGS_FROM_POLICY/);
assert.match(first.source, new RegExp(ARCHIVE_ENV_MARKER));
assert.match(first.source, /process\.env\.LLAMA_MEMORY_ARCHIVE_DIR = rdna2Locator\.archivePath/);
assert.match(first.source, /rdna2Locator\.archivePath/);
assert.match(first.source, /installAndStartLlamaCppServiceOnce\(args\)/);
try { new vm.Script(first.source); } catch (error) { console.error(first.source); throw error; }
assert.equal(patchSource(first.source).alreadyPatched, true, 'patch is idempotent');
const legacyServiceAnchor = SERVICE_START_ANCHOR.replace(
  '  async installAndStartLlamaCppService(args) {\n',
  '  async installAndStartLlamaCppService(args) {\n    // RDNA2_MSTY_SERVICE_START_SINGLEFLIGHT: existing older patch.\n'
);
const legacyService = source.replace(SERVICE_START_ANCHOR, legacyServiceAnchor);
const upgradedLegacyService = patchSource(legacyService);
assert.match(upgradedLegacyService.source, /RDNA2_MSTY_MEMORY_ARCHIVE_PATH/);
assert.match(upgradedLegacyService.source, /process\.env\.LLAMA_MEMORY_ARCHIVE_DIR = rdna2Locator\.archivePath/);
assert.equal(patchSource(upgradedLegacyService.source).alreadyPatched, true, 'partial older Msty patch upgrades idempotently');
console.log(JSON.stringify({ passed: true, checks: 10, synthetic_source: true, Msty_process_env_configured: true }));
