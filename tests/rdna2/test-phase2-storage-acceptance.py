"""CPU-only v2 acceptance-policy tests; tiny synthetic receipts, never benchmarks.

The v1 fixture is intentionally retained below for historical migration tests.
Its labels do not prove three real sizes and it cannot pass version 2 review.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('review', Path(__file__).with_name('validate-phase2-storage-acceptance.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def legacy_fixture(ratio=.95):
 h='0'*64;profile={'volume_identity_sha256':h,'profile_sha256':h,'block_bytes':1048576,'queue_depth':8,'threads':1,'mode':'unbuffered','io_priority':'normal','logical_sector_bytes':512,'physical_sector_bytes':4096,'durability':'final_flush','calibration_source_sha256':h}
 rows=[]
 for size in ['small','medium','large']:
  for direction in ['save','restore']:
   for repeat in [1,2,3]:
    rows.append(dict(size_id=size,direction=direction,repeat=repeat,actual_payload_bytes=1048576,actual_framed_bytes=1048576,runtime_wall_seconds=1048576/(ratio*100e6),runtime_decimal_MBps=ratio*100,raw_matched_receipt_sha256=h,raw_matched_file_bytes=1048576,raw_matched_profile_sha256=h,raw_matched_decimal_MBps=100,ratio=ratio,stage_seconds={x:0.001 for x in ['export','hash','write','verify','commit','read','deserialize','device_copy','durable_flush']},stage_scope='exclusive_stage_durations_and_overlapped_wall_intervals_recorded_separately',stage_intervals_sha256=h,guard_scope='external_acceptance_process_tree',outer_guard_receipt_sha256=h,minimum_system_commit_headroom_bytes=512*1024**2,stage_not_applicable_reasons={},integrity_passed=True,workspace_peak_bytes=1048576,owned_resident_peak_bytes=1048576,minimum_windows_available_bytes=4*1024**3,guard_triggered=False,device_copy_ceiling_decimal_MBps=None,source_artifact_sha256=h))
 for row in rows:
  row['stage_seconds']['device_copy']=None;row['stage_not_applicable_reasons']['device_copy']='CPU-only fixture; no device transfer'
 checks=[dict(id=x,passed=True,corrupt_input_rejected=None if x.startswith('cancel')else True,live_state_unchanged=True,previous_published_generation_preserved=True,source_artifact_sha256=h)for x in ['truncated_frame','payload_byte_flip','merkle_digest_mismatch','generation_mismatch','cancel_before_publish','cancel_restore_prepare']]
 return dict(schema=1,status='PASS',source=dict(head='0'*40,dirty=False,diff_sha256=h,binary_manifest_sha256=h,core_binary_hashes={'synthetic-test.exe':h}),profile=profile,fixture=dict(kind='native_snapshot',measurement_scope='synthetic_native_storage_component',native_serializer_path='synthetic-validator-fixture-only',source_payload_sha256=h,content_verification=True,speculative_state='none',protected_unchanged_presets=True),samples=rows,fault_cancel_checks=checks,sustained_thermal_scope=dict(status='sustained_measured',source_artifact_sha256=h,limitation='Synthetic validator data, not measurements'),second_drive_type=dict(status='unavailable',limitation='Synthetic test'),status_endpoint_receipt_sha256=h,every_transfer_logging_verified=True,acceptance_threshold=.90)

class Boundary(unittest.TestCase):
    def setUp(self):
        root = Path(r'D:\Codex\work')
        if not root.is_dir(): raise RuntimeError('D-only test workspace missing')
        self.temp = tempfile.TemporaryDirectory(prefix='storage-policy-fixture-', dir=root)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.j = self.fixture()

    def fixture(self, ratio=.95):
        j = legacy_fixture(ratio)
        j['schema'] = 2
        h = '0'*64
        save = dict(block_bytes=4194304,queue_depth=4,threads=1,mode='unbuffered',io_priority='normal',durability='final_flush')
        restore = dict(block_bytes=1048576,queue_depth=8,threads=1,mode='unbuffered',io_priority='normal',durability='read_only')
        j['profile'] = dict(volume_identity_sha256=h,revision=3,alignment_bytes=4096,logical_sector_bytes=512,
            physical_sector_bytes=4096,directions=dict(save=save,restore=restore),profile_sha256=h,calibration_source_sha256=h)
        j['profile']['profile_sha256'] = module.canonical_profile_sha256(j['profile'])
        j['second_drive_type'] = dict(available_different_type=False,authorized=False,status='unavailable',
            limitation='Synthetic same-type hardware fixture only',source_artifact_sha256=None)
        sizes = dict(small=100*1024**2,medium=1024**3,large=3*1024**3)
        for row in j['samples']:
            physical = sizes[row['size_id']]+8192
            direction = row['direction']
            row['actual_payload_bytes'] = sizes[row['size_id']]
            row['actual_framed_bytes'] = row['raw_matched_file_bytes'] = physical
            row['runtime_wall_seconds'] = physical / (ratio*100e6)
            row['raw_matched_profile_sha256'] = j['profile']['profile_sha256']
            contract = dict(file_lifecycle='fresh_create_new' if direction=='save' else 'existing_initialized_generation',
                access_pattern='finite_single_pass',initialization_scope='none_before_timer' if direction=='save' else 'preinitialized_before_timer',
                initialization_bytes=0 if direction=='save' else physical,initialization_seconds=0 if direction=='save' else .01,
                timing_scope='end_to_end_finite_transfer',includes_open_create_setup=True,includes_final_flush=direction=='save',
                cache_state='unbuffered',data_pattern='incompressible_seeded',data_pattern_sha256=h)
            row['runtime_io_contract'] = contract
            path = self.base / (row['size_id']+'-'+direction+'.json')
            raw = dict(schema=1,kind='independent_raw_storage',implementation_family='independent_win32_fileio',
                independent_from_runtime_engine=True,tool_binary_sha256=h,tool_source_sha256=h,volume_identity_sha256=h,
                profile_revision=3,alignment_bytes=4096,logical_sector_bytes=512,physical_sector_bytes=4096,direction=direction,
                geometry=j['profile']['directions'][direction],physical_file_bytes=physical,transferred_bytes=physical,
                wall_seconds=physical/100e6,decimal_MBps=100,io_contract=contract,command_receipt_sha256=h,
                outer_guard_receipt_sha256=h,minimum_windows_available_bytes=4*1024**3,
                minimum_system_commit_headroom_bytes=512*1024**2,owned_resident_peak_bytes=1024**2,guard_triggered=False)
            data = (json.dumps(raw,sort_keys=True)+'\n').encode()
            path.write_bytes(data)
            row['raw_matched_receipt_path'] = path.name
            row['raw_matched_receipt_sha256'] = hashlib.sha256(data).hexdigest()
        return j

    def review(self): return module.review(self.j,self.base)
    def reject(self, fragment=None):
        errors = self.review()
        self.assertTrue(errors)
        if fragment: self.assertTrue(any(fragment in e for e in errors),errors)
    def mutate_raw(self, change):
        row = self.j['samples'][0]
        path = self.base / row['raw_matched_receipt_path']
        raw = json.loads(path.read_bytes());change(raw)
        data = (json.dumps(raw,sort_keys=True)+'\n').encode();path.write_bytes(data)
        for r in self.j['samples']:
            if r['raw_matched_receipt_path']==path.name:r['raw_matched_receipt_sha256']=hashlib.sha256(data).hexdigest()

    def test_incomplete_receipt_cannot_close_gate(self): self.j['status']='INCOMPLETE';self.reject('not complete/PASS')
    def test_090_exact_accept(self): self.j=self.fixture(.90);self.assertEqual(self.review(),[])
    def test_0899999_reject(self): self.j=self.fixture(.899999);self.reject('below90%')
    def test_all_18_must_pass_not_median(self):
        row=self.j['samples'][-1];row['runtime_decimal_MBps']=89;row['ratio']=.89;row['runtime_wall_seconds']=row['actual_framed_bytes']/89e6
        self.reject('below90%')
    def test_caller_cannot_lower_threshold(self): self.j['acceptance_threshold']=.8;self.reject()
    def test_claimed_ratio_does_not_override_actual_rate(self):
        self.j=self.fixture(.899999)
        for row in self.j['samples']:row['ratio']=.90
        self.reject()
    def test_duplicate_or_missing_repeat(self): self.j['samples'][-1]=copy.deepcopy(self.j['samples'][-2]);self.reject('18 unique')
    def test_three_labels_cannot_mean_same_size(self):
        for row in self.j['samples']:row['actual_payload_bytes']=1024**2
        self.reject('size range')
    def test_repeat_sizes_stable(self): self.j['samples'][0]['actual_framed_bytes']+=4096;self.reject('stable')
    def test_asymmetric_profile_is_supported(self):
        self.assertNotEqual(self.j['profile']['directions']['save'],self.j['profile']['directions']['restore']);self.assertEqual(self.review(),[])
    def test_profile_hash_is_effective_not_claimed(self): self.j['profile']['revision']+=1;self.reject('canonical')
    def test_mutable_metrics_not_profile(self): self.j['profile']['last_transfer_ms']=1;self.reject()
    def test_raw_profile_geometry_really_loaded(self): self.mutate_raw(lambda r:r['geometry'].update(queue_depth=8));self.reject('geometry')
    def test_raw_volume_really_loaded(self): self.mutate_raw(lambda r:r.update(volume_identity_sha256='1'*64));self.reject('volume_identity')
    def test_raw_size_really_loaded(self): self.mutate_raw(lambda r:r.update(physical_file_bytes=r['physical_file_bytes']+4096));self.reject('physical_file_bytes')
    def test_raw_source_method_required(self): self.mutate_raw(lambda r:r.pop('tool_source_sha256'));self.reject('invalid independent')
    def test_raw_not_runtime_engine(self): self.mutate_raw(lambda r:r.update(independent_from_runtime_engine=False));self.reject('invalid independent')
    def test_duplicate_raw_json_keys_reject(self):
        row=self.j['samples'][0];path=self.base/row['raw_matched_receipt_path']
        data=path.read_bytes().replace(b'"schema": 1',b'"schema": 1, "schema": 1')
        path.write_bytes(data)
        for r in self.j['samples']:
            if r['raw_matched_receipt_path']==path.name:r['raw_matched_receipt_sha256']=hashlib.sha256(data).hexdigest()
        self.reject('duplicate JSON key')
    def test_no_alternate_data_stream_path(self): self.j['samples'][0]['raw_matched_receipt_path']='raw.json:stream';self.reject('relative')
    def test_raw_nonfinite_rejects(self): self.mutate_raw(lambda r:r.update(wall_seconds=float('inf')));self.reject('nonfinite')
    def test_raw_hash_mismatch(self):
        path=self.base/self.j['samples'][0]['raw_matched_receipt_path'];path.write_bytes(path.read_bytes()+b' ');self.reject('SHA256')
    def test_missing_raw_file(self): (self.base/self.j['samples'][0]['raw_matched_receipt_path']).unlink();self.reject()
    def test_raw_receipt_bound(self):
        (self.base/self.j['samples'][0]['raw_matched_receipt_path']).write_bytes(b' '*(module.MAX_RECEIPT_BYTES+1));self.reject('1 MiB')
    def test_no_absolute_receipt_path(self): self.j['samples'][0]['raw_matched_receipt_path']=str(self.base/'raw.json');self.reject('relative')
    def test_no_receipt_traversal(self): self.j['samples'][0]['raw_matched_receipt_path']='../raw.json';self.reject('traversal')
    def test_receipt_must_be_regular_file(self): self.j['samples'][0]['raw_matched_receipt_path']='.';self.reject('regular')
    def test_repeated_diskspd_is_not_fresh_save_denominator(self):
        self.mutate_raw(lambda r:(r.update(implementation_family='microsoft_diskspd'),r['io_contract'].update(access_pattern='repeated_window',file_lifecycle='initialized_overwrite')))
        self.reject('finite single-pass')
    def test_initialized_overwrite_even_finite_not_fresh(self): self.mutate_raw(lambda r:r['io_contract'].update(file_lifecycle='initialized_overwrite'));self.reject('fresh_create_new')
    def test_save_excluded_initialization_rejects(self): self.mutate_raw(lambda r:r['io_contract'].update(initialization_scope='preinitialized_before_timer',initialization_bytes=1));self.reject('preinitialization')
    def test_save_flush_outside_wall_rejects(self): self.mutate_raw(lambda r:r['io_contract'].update(includes_final_flush=False));self.reject('final flush')
    def test_open_setup_excluded_rejects(self): self.mutate_raw(lambda r:r['io_contract'].update(includes_open_create_setup=False));self.reject('inside end-to-end')
    def test_transferred_byte_count_not_file_length_substitute(self): self.mutate_raw(lambda r:r.update(transferred_bytes=r['physical_file_bytes']*2));self.reject('single-pass transferred')
    def test_actual_raw_rate_recomputed(self): self.mutate_raw(lambda r:r.update(wall_seconds=r['wall_seconds']*2));self.reject('raw rate')
    def test_cpu_fixture_cannot_claim_device_copy(self): self.j['samples'][0]['stage_seconds']['device_copy']=.001;self.j['samples'][0]['stage_not_applicable_reasons'].clear();self.reject('CPU fixture')
    def test_missing_nonapplicable_reason_rejects(self): self.j['samples'][0]['stage_not_applicable_reasons'].clear();self.reject('missing reason')
    def test_applicable_nr_with_reason_still_rejects(self): self.j['samples'][0]['stage_seconds']['hash']=None;self.j['samples'][0]['stage_not_applicable_reasons']['hash']='not recorded';self.reject('applicable positive')
    def test_zero_cannot_replace_missing_stage(self): self.j['samples'][0]['stage_seconds']['hash']=0;self.reject('invented zero')
    def test_nonfinite_stage(self): self.j['samples'][0]['stage_seconds']['hash']=float('nan');self.reject('nonfinite')
    def test_raw_guard_not_claimed_only(self): self.mutate_raw(lambda r:r.update(minimum_system_commit_headroom_bytes=1));self.reject('raw outer guard')
    def test_runtime_guard_limits(self): self.j['samples'][0]['minimum_windows_available_bytes']=2*1024**3-1;self.reject('outer reserve')
    def test_second_type_if_available_authorized_requires_receipt(self): self.j['second_drive_type'].update(available_different_type=True,authorized=True);self.reject('Second drive')
    def test_sustained_not_burst(self): self.j['sustained_thermal_scope']['status']='burst_only';self.reject('Sustained')
    def test_old_format_without_native_ids_still_validates(self):
        # Historical single-native shape: no native_sample_id fields anywhere.
        # Must still validate exactly as before (labeled reused legacy; not rewritten).
        for row in self.j['samples']:
            self.assertNotIn('native_sample_id', row)
        self.assertEqual(self.review(),[])
    def test_new_format_distinct_native_ids_validates(self):
        for row in self.j['samples']:
            row['native_sample_id']=f"{row['size_id']}-{row['direction']}-r{row['repeat']}-native"
            row['save_reused_for_pair']=False
        self.assertEqual(self.review(),[])
    def test_new_format_reused_native_id_rejects(self):
        for row in self.j['samples']:
            row['native_sample_id']=f"{row['size_id']}-{row['direction']}-r{row['repeat']}-native"
            row['save_reused_for_pair']=False
        for row in self.j['samples']:
            if row['size_id']=='small' and row['direction']=='save':
                row['native_sample_id']='small-save-SHARED-native'
        self.reject('distinct per repeat')
    def test_new_format_save_reused_flag_rejects(self):
        for row in self.j['samples']:
            row['native_sample_id']=f"{row['size_id']}-{row['direction']}-r{row['repeat']}-native"
            row['save_reused_for_pair']=False
        self.j['samples'][1]['save_reused_for_pair']=True
        self.reject('save_reused')
    def strict_block(self, mode='per_repeat_fresh_interleaved_native_first', native=95.0, raw=100.0, reused=False):
        ratios=[]
        for size in ['small','medium','large']:
            for direction in ['save','restore']:
                for repeat in [1,2,3]:
                    r=dict(size_id=size,direction=direction,repeat=repeat,native_MBps=native,raw_MBps=raw,ratio=round(native/raw,6))
                    if mode.startswith('per_repeat_fresh'):
                        r['native_sample_id']=f"{size}-{direction}-r{repeat}-native"
                        r['raw_sample_id']=f"{size}-{direction}-r{repeat}-raw"
                        r['save_reused_across_repeats']=reused
                        if reused and repeat>1: r['native_sample_id']=f"{size}-{direction}-r1-native"
                    ratios.append(r)
        block=dict(measured=True,threshold=.90,ratios=ratios,min_ratio=min(x['ratio'] for x in ratios))
        if mode.startswith('per_repeat_fresh'):
            block['pairing']=dict(mode=mode,order=[dict(seq=i+1,size_id=r['size_id'],repeat=r['repeat']) for i,r in enumerate(ratios)])
        return block
    def test_strict_block_old_format_validates(self):
        block=self.strict_block(mode='legacy_single_native', native=95.0)
        self.assertEqual(module.strict_storage_block_errors(block),[])
    def test_strict_block_old_format_below_threshold_rejects(self):
        block=self.strict_block(mode='legacy_single_native', native=90.0-1e-9, raw=100.0)
        errors=module.strict_storage_block_errors(block)
        self.assertTrue(any('below90' in e for e in errors),errors)
    def test_strict_block_new_format_distinct_validates(self):
        self.assertEqual(module.strict_storage_block_errors(self.strict_block()),[])
    def test_strict_block_new_format_reused_rejects(self):
        errors=module.strict_storage_block_errors(self.strict_block(reused=True))
        self.assertTrue(any('distinct per repeat' in e or 'reused' in e for e in errors),errors)
    def test_strict_block_ratio_arithmetic_per_repeat(self):
        block=self.strict_block()
        block['ratios'][0]['ratio']=0.99  # claimed, contradicts 95/100
        errors=module.strict_storage_block_errors(block)
        self.assertTrue(any('arithmetic' in e for e in errors),errors)
    def test_strict_block_requires_recorded_order(self):
        block=self.strict_block()
        block['pairing']['order']=[]
        errors=module.strict_storage_block_errors(block)
        self.assertTrue(any('order' in e for e in errors),errors)
    def test_legacy_fixture_explicitly_historical(self): self.assertTrue(any('historical' in e for e in module.review(legacy_fixture(),self.base)))

if __name__=='__main__':unittest.main()
