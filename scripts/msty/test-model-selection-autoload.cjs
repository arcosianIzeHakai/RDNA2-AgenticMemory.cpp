'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const tools = require('./patch-chat-id.cjs');
const { patchSource, patchRendererSource } = require('./patch-model-selection-autoload.cjs');

const archivePath = process.argv[2];
assert.ok(archivePath && fs.existsSync(archivePath), 'pass a supported installed Msty app.asar');
const archive = tools.archive(archivePath);
const entry = tools.entries(archive.header).find(([name]) => name === 'dist-electron/main/index.js')?.[1];
assert.ok(entry, 'main bundle exists');
const fd = fs.openSync(archivePath, 'r');
const bytes = Buffer.alloc(entry.size);
let done = 0;
while (done < bytes.length) { const n = fs.readSync(fd, bytes, done, bytes.length - done, archive.base + Number(entry.offset) + done); assert.ok(n); done += n; }
fs.closeSync(fd);

const transformed = patchSource(bytes.toString('utf8'));
assert.match(transformed.source, /RDNA2_GENERIC_MODEL_SELECTION_AUTOLOAD/);
assert.match(transformed.source, /RDNA2_GENERIC_REGISTERED_LOCAL_SETUP_SCOPE/);
assert.match(transformed.source, /RDNA2_AUTO_MODEL_SETTINGS_FROM_POLICY/);
assert.match(transformed.source, /rdna2-runtime\.json/);
assert.match(transformed.source, /locator\.policyPath/);
assert.match(transformed.source, /path__namespace\.dirname\(policyPath\), "model-presets\.json"/);
assert.match(transformed.source, /replace\(\/\^\\uFEFF\//);
assert.doesNotMatch(transformed.source, /const profilePath = "D:\\\\Codex\\\\Msty-750k/);
assert.match(transformed.source, /RDNA2_MSTY_SERVICE_START_SINGLEFLIGHT/);
assert.match(transformed.source, /RDNA2_MSTY_MEMORY_ARCHIVE_PATH/);
assert.match(transformed.source, /process\.env\.LLAMA_MEMORY_ARCHIVE_DIR = rdna2Locator\.archivePath/);
assert.match(transformed.source, /this\._rdna2InstallStartPromise != null/);
assert.match(transformed.source, /hasHealthyManagedEndpoint\(this\.store\.get\(LLAMACPP_SERVICE_STORE_KEY\)\)/);
assert.doesNotMatch(transformed.source, /profile\.status !== "validated_fast_full_tool"/);
assert.equal(patchSource(transformed.source).alreadyPatched, true, 'portable runtime-policy patch is idempotent');
const patcherText = fs.readFileSync(path.join(__dirname, 'patch-model-selection-autoload.cjs'), 'utf8');
assert.doesNotMatch(patcherText, /D:\\\\Codex\\\\Msty-750k/);
const start = transformed.source.indexOf('function createMstyLocalModelReadiness(deps) {');
const end = transformed.source.indexOf('\n\n\nconst mstyLocalModelReadiness', start);
assert.ok(start >= 0 && end > start, 'readiness factory boundaries exist');
const factorySource = transformed.source.slice(start, end);
assert.doesNotMatch(factorySource, /qualified\.has\(args\.modelId\)/);
assert.doesNotMatch(factorySource, /modelsMax\(\).*single-model GPU residency/);
const factory = vm.runInNewContext(factorySource + '\ncreateMstyLocalModelReadiness', { URL, AbortSignal });

const readerStart = transformed.source.indexOf('function createMstyLocalChatSnapshotReader(deps) {');
const readerEnd = transformed.source.indexOf('function registerMstyLocalChatSetupIPC', readerStart);
assert.ok(readerStart >= 0 && readerEnd > readerStart, 'local setup reader boundaries exist');
const readerSource = transformed.source.slice(readerStart, readerEnd);
assert.doesNotMatch(readerSource, /qualified\.has\(args\.modelId\)/);
assert.match(readerSource, /SELECT providerId FROM languageModelConfigs WHERE modelId = \?/);
const readerFactory = vm.runInNewContext(readerSource + '\ncreateMstyLocalChatSnapshotReader');
const setupStart = transformed.source.indexOf('function createMstyLocalChatSetup(deps) {');
const setupEnd = transformed.source.indexOf('\n\n// Read-only provider for the shared renderer/headless setup formatter.', setupStart);
assert.ok(setupStart >= 0 && setupEnd > setupStart, 'effective setup builder boundary exists');
const setupSource = transformed.source.slice(setupStart, setupEnd);
const setupFactory = vm.runInNewContext(setupSource + '\ncreateMstyLocalChatSetup');

function setupDatabase() {
  return {
    prepare(sql) {
      return {
        all(...args) {
          if (sql.includes('FROM languageModelConfigs')) return [{ providerId: 'local-provider' }];
          if (sql.includes('FROM settings')) return [{ value: 'default-persona' }];
          if (sql.includes('FROM toolsets')) return [{ id: 'default-tools', name: 'Tools' }];
          if (sql.includes('FROM conversationTextProjects')) return [];
          if (sql.includes('FROM skill_preferences')) return [{ skillId: 'filesystem-context', isEnabled: 'true' }];
          throw new Error('Unexpected .all SQL: ' + sql + ' ' + args);
        },
        get(...args) {
          if (sql.includes('FROM languageModelsProviders')) return { providerId: 'llamacpp' };
          if (sql.includes('FROM userPersonas WHERE id')) return { id: 'default-persona', name: 'User', description: 'Personalization', activeVersionId: null, memories: '[]' };
          if (sql.includes('FROM userPersonaVersions')) return null;
          throw new Error('Unexpected .get SQL: ' + sql + ' ' + args);
        }
      };
    },
    close() {}
  };
}

async function verifyCompleteSetupForUnlistedModel() {
  const reader = readerFactory({
    sha256: () => 'fixture-sha256',
    openDatabase: setupDatabase,
    discoverExistingSkills: async () => [{ skillId: 'filesystem-context', meta: { name: 'filesystem-context', description: 'Use filesystem tools carefully.' }, skillMdPath: 'D:/Msty/skills/filesystem-context/SKILL.md' }]
  });
  const setup = setupFactory({ sha256: () => 'fixture-sha256', readSnapshot: reader });
  const result = await setup.prepare({ modelId: 'newly-downloaded-q8-model.gguf', providerId: 'local-provider' });
  assert.equal(result.status, 200);
  assert.equal(result.data.userPersonaContext.id, 'default-persona');
  assert.deepEqual(Array.from(result.data.toolsetsInfo.toolsetIds), ['default-tools']);
  assert.match(result.data.skillsXml, /filesystem-context/);
  assert.match(result.data.systemPromptText, /Personalization/);
  assert.match(result.data.systemPromptText, /Use filesystem tools carefully/);
  assert.equal(result.data.metadata.enabledSkillIds[0], 'filesystem-context');
}

const rendererEntry = tools.entries(archive.header).find(([name]) => name === '.output/public/_nuxt/CRwkvIPa.js')?.[1];
assert.ok(rendererEntry, 'chat renderer bundle exists');
const rendererFd = fs.openSync(archivePath, 'r');
const rendererBytes = Buffer.alloc(rendererEntry.size);
done = 0;
while (done < rendererBytes.length) { const n = fs.readSync(rendererFd, rendererBytes, done, rendererBytes.length - done, archive.base + Number(rendererEntry.offset) + done); assert.ok(n); done += n; }
fs.closeSync(rendererFd);
const rendererResult = patchRendererSource(rendererBytes.toString('utf8'));
assert.match(rendererResult.source, /RDNA2_AUTOLOAD_ON_RESTORED_MODEL_SELECTION/);
assert.match(rendererResult.source, /descriptiveProviderId==="llamacpp"&&h\.value\.modelInfo\?\.id&&\(_mstyPrepareSelection/);
const applySelectionStart = rendererResult.source.indexOf('async function _mstyApplySelection(C,_mstySequence)');
const applySelectionEnd = rendererResult.source.indexOf('return{currentSystemPrompt', applySelectionStart);
assert.ok(applySelectionStart >= 0 && applySelectionEnd > applySelectionStart, 'ordinary picker selection handler exists');
assert.match(rendererResult.source.slice(applySelectionStart, applySelectionEnd), /_mstyPrepareSelection\(C,_mstySequence\)/);

async function exercise(modelId, allowMultiple) {
  let now = 0, loaded = false, loadCalls = 0, started = false;
  const deps = {
    now: () => now,
    sleep: async (ms) => { now += ms; },
    modelsMax: () => allowMultiple ? 4 : 1,
    baseURL: () => 'http://127.0.0.1:11454/',
    resolveSelection: () => ({ providerId: 'managed-local' }),
    ensureService: async () => { started = true; },
    request: async (_base, route, body) => {
      if (route === '/models' && !body) {
        const selected = { id: modelId, owned_by: 'llamacpp', status: loaded
          ? { value: 'loaded', args: ['--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0'] }
          : { value: 'unloaded' } };
        const other = allowMultiple ? [{ id: 'already-loaded.gguf', owned_by: 'llamacpp', status: { value: 'loaded', args: ['--cache-type-k', 'q8_0'] } }] : [];
        return { data: [selected, ...other] };
      }
      if (route === '/models/load') { assert.equal(body.model, modelId); loaded = true; loadCalls++; return {}; }
      if (route.startsWith('/slots?')) return [];
      throw new Error('Unexpected route: ' + route);
    }
  };
  const readiness = factory(deps);
  const result = await readiness.prepare({ modelId, providerId: 'managed-local' });
  assert.equal(result.status, 200);
  assert.equal(result.ready, true);
  assert.equal(result.modelId, modelId);
  assert.equal(started, true);
  assert.equal(loadCalls, 1);
}

(async () => {
  await verifyCompleteSetupForUnlistedModel();
  await exercise('Huihui-Qwen3.5-9B-abliterated/Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf', false);
  await exercise('brand-new-model/Q8_0.gguf', true);
  console.log('PASS: the ordinary picker path supplies default persona, enabled skills, and Tools for a newly registered model, then auto-loads it.');
})().catch(error => { console.error(error); process.exitCode = 1; });
