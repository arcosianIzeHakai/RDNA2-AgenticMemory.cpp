/* Minimal compatibility for model-specific lazy PLE companions. No app writes here. */
'use strict';
const MARKER = 'RDNA2_VALIDATED_PLE_PRESET_FLAGS';
function patchAuxiliaryPresetSource(source) {
  if (source.includes(MARKER)) return { source, alreadyPatched: true };
  // Newer supported application versions do not contain the legacy loader.
  if (!source.includes('async loadModelProfiles(models)')) return { source, alreadyPatched: true };
  const anchor = '    const result = new Map();\n    for (const profile of document.profiles) {';
  const guard = '        if (!allowedFlags.has(key)) throw new Error(`Unsupported model flag ${key} for ${profile.model_id}`);';
  for (const a of [anchor, guard]) {
    if (source.split(a).length !== 2) throw new Error('Unsupported preset loader; auxiliary patch left unchanged');
  }
  let output = source.replace(anchor,
    '    // ' + MARKER + '\n' +
    '    allowedFlags.add("ple"); allowedFlags.add("lazy-mode");\n' + anchor);
  output = output.replace(guard, guard + '\n' + [
    '        if (key === "lazy-mode" && !["on", "auto", "off"].includes(value)) throw new Error(`Invalid lazy-mode for ${profile.model_id}`);',
    '        if (key === "ple") {',
    '          if (typeof value !== "string" || /[\\x00-\\x1f,]/.test(value) || !path__namespace.isAbsolute(value)) throw new Error(`Invalid PLE companion for ${profile.model_id}`);',
    '          const companion = await fs__namespace$1.promises.stat(value);',
    '          if (!companion.isFile()) throw new Error(`PLE companion is not a file for ${profile.model_id}`);',
    '          if (profile.flags["lazy-mode"] !== "on") throw new Error(`PLE preset requires lazy-mode on for ${profile.model_id}`);',
    '        }'
  ].join('\n'));
  return { source: output, alreadyPatched: false };
}
module.exports = { patchAuxiliaryPresetSource, MARKER };
