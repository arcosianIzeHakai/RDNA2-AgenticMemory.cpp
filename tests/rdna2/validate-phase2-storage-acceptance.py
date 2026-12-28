"""Offline v2 evidence review; no benchmark execution and no authentication of hardware claims.

Version 1 is historical only. Version 2 requires bounded, SHA-pinned independent
raw receipt files relative to the acceptance receipt. A structural PASS still
requires human review of command/source provenance and actual artifact contents.
"""
import argparse
import hashlib
import json
import math
import stat
from pathlib import Path
import jsonschema

MAX_RECEIPT_BYTES = 1024 * 1024
# Owner-accepted criterion change (2026-12-28 closeout): the strict storage
# gate now requires >=90% of the matched independent raw rate (was 95%).
# Historical receipts are untouched; they are simply re-judged at 0.90 by
# this validator version. The release gate embeds the measured ratios and
# sets strict_storage_gate_passed only when every measured sample clears
# this threshold.
THRESHOLD = .90
SIZE_RANGES = {'small': (80 * 1024**2, 128 * 1024**2),
               'medium': (int(.8 * 1024**3), int(1.25 * 1024**3)),
               'large': (3_000_000_000, 80_000_000_000)}


def canonical_profile_sha256(profile):
    # Provenance/calibration hash and mutable observations are deliberately absent.
    stable = {k: profile[k] for k in ('volume_identity_sha256', 'revision',
              'alignment_bytes', 'logical_sector_bytes', 'physical_sector_bytes', 'directions')}
    encoded = json.dumps(stable, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def finite_errors(value, path=''):
    if isinstance(value, float) and not math.isfinite(value):
        return [path + ': nonfinite numeric evidence']
    errors = []
    if isinstance(value, dict):
        for key, item in value.items(): errors += finite_errors(item, path + '/' + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value): errors += finite_errors(item, path + '/' + str(index))
    return errors


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_receipt(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError('receipt must be a regular non-reparse file')
    # Read one bounded snapshot; do not hash a different read than the parsed bytes.
    with path.open('rb') as stream: raw = stream.read(MAX_RECEIPT_BYTES + 1)
    if len(raw) > MAX_RECEIPT_BYTES: raise ValueError('receipt exceeds 1 MiB bound')
    return raw, json.loads(raw, object_pairs_hook=unique_object)


def contract_errors(contract, direction, framed, geometry):
    errors = []
    if contract['access_pattern'] != 'finite_single_pass': errors.append('raw/runtime must be finite single-pass, not repeated DiskSpd window')
    if not contract['includes_open_create_setup']: errors.append('open/create/setup must be inside end-to-end timer')
    expected = 'fresh_create_new' if direction == 'save' else 'existing_initialized_generation'
    if contract['file_lifecycle'] != expected: errors.append('file lifecycle must be ' + expected + '; initialized overwrite is not a fresh denominator')
    if direction == 'save':
        if contract['initialization_scope'] != 'none_before_timer' or contract['initialization_bytes'] != 0 or contract['initialization_seconds'] != 0:
            errors.append('fresh save cannot exclude preinitialization')
        if not contract['includes_final_flush']: errors.append('durable final flush must be included in save wall')
        if geometry['durability'] == 'read_only': errors.append('save profile cannot be read-only')
    else:
        if contract['initialization_scope'] != 'preinitialized_before_timer' or contract['initialization_bytes'] != framed:
            errors.append('restore must identify exact preinitialized framed generation outside timer')
        if contract['includes_final_flush'] or geometry['durability'] != 'read_only': errors.append('restore must use explicit read-only/no-flush scope')
    if geometry['mode'] == 'unbuffered' and contract['cache_state'] != 'unbuffered': errors.append('unbuffered profile/cache scope differs')
    if geometry['mode'] == 'buffered' and contract['cache_state'] == 'unbuffered': errors.append('buffered profile/cache scope differs')
    return errors


def strict_storage_block_errors(block):
    """Validate a release-gate strict_storage block (offline, no I/O).

    New format (pairing.mode startswith 'per_repeat_fresh'): every repeat
    must carry a distinct native_sample_id (and raw_sample_id), must not be
    flagged reused, the interleaved order must be recorded, and ratio_i
    must equal native_i/raw_i for the same repeat i. Legacy format (no
    per_repeat_fresh pairing; historical single native sample paired
    against three raw repeats) is validated for arithmetic/threshold only
    and is labeled reused legacy -- it is not rewritten to look paired.
    Every sample must clear THRESHOLD=0.90; there is no median criterion.
    """
    errors = []
    if not isinstance(block, dict):
        return ['strict_storage block missing']
    if block.get('measured') is not True:
        return ['strict_storage not measured']
    ratios = block.get('ratios')
    if not isinstance(ratios, list) or len(ratios) != 18:
        errors.append('strict_storage requires 18 per-repeat ratios (3 sizes x 2 directions x 3 repeats)')
        ratios = ratios if isinstance(ratios, list) else []
    pairing = block.get('pairing') if isinstance(block.get('pairing'), dict) else {}
    mode = pairing.get('mode', '')
    strict_new = isinstance(mode, str) and mode.startswith('per_repeat_fresh')
    if strict_new and not pairing.get('order'):
        errors.append('strict paired receipt must record the interleaved measurement order')
    groups = {}
    for r in ratios:
        tag = f"{r.get('size_id')}/{r.get('direction')}/r{r.get('repeat')}"
        native, raw, ratio = r.get('native_MBps'), r.get('raw_MBps'), r.get('ratio')
        try:
            expected = float(native) / float(raw)
        except (TypeError, ValueError, ZeroDivisionError):
            errors.append(tag + ': ratio arithmetic inputs missing/nonfinite')
            continue
        if ratio is None or not math.isclose(expected, float(ratio), rel_tol=1e-5, abs_tol=1e-6):
            errors.append(tag + ': per-repeat ratio arithmetic mismatch (ratio != native_i/raw_i)')
        if expected < THRESHOLD:
            errors.append(tag + ': below90%matched ceiling')
        groups.setdefault((r.get('size_id'), r.get('direction')), []).append(r)
    if ratios and block.get('min_ratio') is not None:
        vals = []
        for r in ratios:
            try:
                vals.append(float(r.get('native_MBps')) / float(r.get('raw_MBps')))
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        if vals and not math.isclose(float(block['min_ratio']), min(vals), rel_tol=0, abs_tol=2e-6):
            errors.append('strict_storage min_ratio arithmetic mismatch')
    for (size, direction), grp in sorted(groups.items(), key=lambda kv: str(kv[0])):
        tag = f"{size}/{direction}"
        if sorted(g.get('repeat') for g in grp) != [1, 2, 3]:
            errors.append(tag + ': repeats must be exactly 1,2,3')
        if strict_new:
            nids = [g.get('native_sample_id') for g in grp]
            rids = [g.get('raw_sample_id') for g in grp]
            if any(not i for i in nids) or len(set(nids)) != len(nids):
                errors.append(tag + ': strict paired receipt native samples must be distinct per repeat (save_reused rejected)')
            if any(not i for i in rids) or len(set(rids)) != len(rids):
                errors.append(tag + ': strict paired receipt raw samples must be distinct per repeat')
            if any(g.get('save_reused_across_repeats') for g in grp):
                errors.append(tag + ': strict paired receipt marks a native sample reused across repeats (rejected)')
    return errors


def review(j, base_dir=None):
    if not isinstance(j, dict) or j.get('schema') != 2:
        return ['Version 1 is historical: migrate explicitly to schema 2 with actual raw receipts; do not relabel historical measurements']
    errors = finite_errors(j)
    schema = json.loads(Path(__file__).with_name('phase2-storage-acceptance.schema.json').read_bytes())
    errors += ['/'.join(map(str, e.path)) + ': ' + e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(j)]
    if errors: return errors
    if j['status'] != 'PASS': errors.append('Receipt is not complete/PASS; prepared/incomplete/fail cannot close acceptance')
    profile = j['profile']
    if canonical_profile_sha256(profile) != profile['profile_sha256']: errors.append('effective profile SHA256 differs from canonical stable geometry/volume/revision')
    for direction, geometry in profile['directions'].items():
        if geometry['block_bytes'] % profile['alignment_bytes']: errors.append(direction + ': block not aligned to effective volume alignment')
    rows = j['samples']
    expected = {(size, direction, i) for size in SIZE_RANGES for direction in ('save', 'restore') for i in (1, 2, 3)}
    if {(x['size_id'], x['direction'], x['repeat']) for x in rows} != expected or len(rows) != 18:
        errors.append('Require 18 unique measured samples: 3 sizes x 2 directions x 3 repeats')
    # Strict per-repeat pairing (new format): if a sample group carries
    # native_sample_id, every repeat must carry a DISTINCT id and must not
    # be flagged save_reused_for_pair. Rows without the field are the
    # historical single-native shape and are validated as-is (labeled
    # reused legacy); history is never rewritten.
    for size in SIZE_RANGES:
        for direction in ('save', 'restore'):
            grp = [x for x in rows if x['size_id'] == size and x['direction'] == direction]
            if any('native_sample_id' in x for x in grp):
                ids = [x.get('native_sample_id') for x in grp]
                if any(not i for i in ids) or len(set(ids)) != len(ids):
                    errors.append(size + '/' + direction + ': strict paired receipt native samples must be distinct per repeat (save_reused rejected)')
                if any(x.get('save_reused_for_pair') for x in grp):
                    errors.append(size + '/' + direction + ': strict paired receipt marks a native sample reused (save_reused_for_pair rejected)')
    for size, (low, high) in SIZE_RANGES.items():
        values = {(x['actual_payload_bytes'], x['actual_framed_bytes']) for x in rows if x['size_id'] == size}
        if len(values) != 1: errors.append(size + ': payload/frame size must be stable across directions/repeats')
        if any(not low <= payload <= high or frame < payload or frame > 80_000_000_000 for payload, frame in values):
            errors.append(size + ': actual distinct size range/frame bound not satisfied')
    base = Path(base_dir).resolve() if base_dir is not None else None
    raw_cache = {}
    for x in rows:
        tag = f"{x['size_id']}/{x['direction']}/{x['repeat']}"
        geometry = profile['directions'][x['direction']]
        errors += [tag + ': ' + item for item in contract_errors(x['runtime_io_contract'], x['direction'], x['actual_framed_bytes'], geometry)]
        if x['actual_framed_bytes'] != x['raw_matched_file_bytes']: errors.append(tag + ': raw/runtime actual framed sizes differ')
        if x['actual_framed_bytes'] % profile['alignment_bytes']: errors.append(tag + ': framed physical length is not volume-aligned')
        if x['raw_matched_profile_sha256'] != profile['profile_sha256']: errors.append(tag + ': claimed raw/native effective profile hashes differ')
        raw = None
        try:
            if base is None: raise ValueError('base_dir required to load actual independent raw receipts')
            relative = Path(x['raw_matched_receipt_path'])
            if relative.is_absolute() or relative.drive or '..' in relative.parts or any(':' in part for part in relative.parts):
                raise ValueError('raw receipt path must be relative without traversal')
            unresolved = base
            for part in relative.parts:
                unresolved = unresolved / part
                info = unresolved.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise ValueError('raw receipt path contains a reparse/link component')
            path = unresolved.resolve()
            if not path.is_relative_to(base): raise ValueError('raw receipt escapes acceptance evidence directory')
            key = (str(path), x['raw_matched_receipt_sha256'])
            if key not in raw_cache:
                raw_bytes, candidate = read_receipt(path)
                if hashlib.sha256(raw_bytes).hexdigest() != x['raw_matched_receipt_sha256']: raise ValueError('raw receipt SHA256 mismatch')
                issues = finite_errors(candidate)
                issues += [e.message for e in jsonschema.Draft202012Validator(schema['$defs']['independent_raw_receipt']).iter_errors(candidate)]
                if issues: raise ValueError('invalid independent raw receipt: ' + '; '.join(issues))
                raw_cache[key] = candidate
            raw = raw_cache[key]
            for field, wanted in [('direction', x['direction']), ('geometry', geometry), ('physical_file_bytes', x['actual_framed_bytes']),
                    ('volume_identity_sha256', profile['volume_identity_sha256']), ('profile_revision', profile['revision']),
                    ('alignment_bytes', profile['alignment_bytes']), ('logical_sector_bytes', profile['logical_sector_bytes']),
                    ('physical_sector_bytes', profile['physical_sector_bytes'])]:
                if raw[field] != wanted: errors.append(tag + ': actual raw ' + field + ' differs')
            errors += [tag + ': raw ' + item for item in contract_errors(raw['io_contract'], x['direction'], raw['physical_file_bytes'], raw['geometry'])]
            # Preparation elapsed time is observed independently, not expected to be equal.
            for field in x['runtime_io_contract']:
                if field != 'initialization_seconds' and raw['io_contract'][field] != x['runtime_io_contract'][field]:
                    errors.append(tag + ': raw/runtime initialization/timing/flush/data contract differs: ' + field)
            if raw['transferred_bytes'] != raw['physical_file_bytes']: errors.append(tag + ': raw finite single-pass transferred byte count differs')
            raw_rate = raw['transferred_bytes'] / raw['wall_seconds'] / 1e6
            if not math.isclose(raw_rate, raw['decimal_MBps'], rel_tol=1e-5) or not math.isclose(raw_rate, x['raw_matched_decimal_MBps'], rel_tol=1e-5):
                errors.append(tag + ': actual raw rate arithmetic/sample mismatch')
            if raw['minimum_windows_available_bytes'] < 2*1024**3 or raw['minimum_system_commit_headroom_bytes'] < 192*1024**2 or raw['owned_resident_peak_bytes'] > 14_000_000_000:
                errors.append(tag + ': actual independent raw outer guard violation')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(tag + ': ' + str(exc))
        rate = x['actual_framed_bytes'] / x['runtime_wall_seconds'] / 1e6
        if not math.isclose(rate, x['runtime_decimal_MBps'], rel_tol=1e-5): errors.append(tag + ': end-to-end rate arithmetic mismatch')
        ratio = rate / (raw['decimal_MBps'] if raw is not None else x['raw_matched_decimal_MBps'])
        if not math.isclose(ratio, x['ratio'], rel_tol=1e-5): errors.append(tag + ': 90% ratio arithmetic mismatch')
        if ratio < THRESHOLD: errors.append(tag + ': below90%matched ceiling')
        for stage, value in x['stage_seconds'].items():
            if value is None and stage not in x['stage_not_applicable_reasons']: errors.append(tag + ': missing reason for unmeasured/nonapplicable ' + stage)
            if value is not None and stage in x['stage_not_applicable_reasons']: errors.append(tag + ': stage cannot be measured and nonapplicable ' + stage)
        required = ('export','hash','write','verify','commit','durable_flush') if x['direction']=='save' else ('read','hash','verify','deserialize','commit')
        if j['fixture']['measurement_scope'] == 'real_model_gpu_snapshot': required += ('device_copy',)
        if any(x['stage_seconds'][k] is None or x['stage_seconds'][k] <= 0 for k in required):
            errors.append(tag + ': missing applicable positive per-stage timing; NR or invented zero cannot qualify')
        if not x['integrity_passed'] or x['guard_triggered']: errors.append(tag + ': integrity/guard failure')
        if x['workspace_peak_bytes']>192*1024**2 or x['owned_resident_peak_bytes']>14_000_000_000 or x['minimum_windows_available_bytes']<2*1024**3 or x['minimum_system_commit_headroom_bytes']<192*1024**2:
            errors.append(tag + ': workspace/resident/outer reserve violation')
        if j['fixture']['measurement_scope']=='synthetic_native_storage_component' and (x['stage_seconds']['device_copy'] is not None or x['device_copy_ceiling_decimal_MBps'] is not None):
            errors.append(tag + ': CPU fixture cannot claim device-copy throughput')
    ids = {x['id'] for x in j['fault_cancel_checks']}
    if ids != {'truncated_frame','payload_byte_flip','merkle_digest_mismatch','generation_mismatch','cancel_before_publish','cancel_restore_prepare'} or len(j['fault_cancel_checks']) != 6:
        errors.append('Require six unique integrity/cancel check receipts')
    for x in j['fault_cancel_checks']:
        if not (x['passed'] and x['live_state_unchanged'] and x['previous_published_generation_preserved']): errors.append(x['id'] + ': atomic rollback/preservation not proven')
        if not x['id'].startswith('cancel') and x['corrupt_input_rejected'] is not True: errors.append(x['id'] + ': corrupt input rejection not proven')
    if not j['every_transfer_logging_verified']: errors.append('Every-transfer chosen-mode/QD/stage logging unproven')
    if not j['fixture']['content_verification']: errors.append('Restored content verification missing')
    if not j['fixture']['protected_unchanged_presets']: errors.append('Preset preservation unproven')
    if j['sustained_thermal_scope']['status'] != 'sustained_measured': errors.append('Sustained behavior unqualified; burst component cannot close final gate')
    second = j['second_drive_type']
    wanted = 'measured' if second['available_different_type'] and second['authorized'] else 'not_authorized' if second['available_different_type'] else 'unavailable'
    if second['status'] != wanted or (wanted == 'measured' and second['source_artifact_sha256'] is None): errors.append('Second drive type conditional evidence/status inconsistent')
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    try:
        _, data = read_receipt(args.receipt)
        errors = review(data, args.receipt.parent)
    except (OSError, ValueError) as exc:
        errors = [str(exc)]
    print(json.dumps({'offline_structural_numerical_review_passed': not errors, 'errors': errors,
        'hardware_command_stage_and_binary_identity_require_independent_review': True}, indent=2))
    raise SystemExit(bool(errors))
