"""Synthetic plan checks; no owner configuration or real model/server is touched."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

RUNNER = Path(__file__).with_name('run-qwen4-spec-ab.py')
SPEC = importlib.util.spec_from_file_location('qwen4_spec_plan_runner', RUNNER)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class Qwen4SpecPlanTests(unittest.TestCase):
    def setUp(self):
        self.original = {
            'c': '500000', 'n-gpu-layers': '99', 'np': '1', 'b': '512', 'ub': '64',
            'threads': '8', 'threads-batch': '8', 'cache-type-k': 'q8_0',
            'cache-type-v': 'q8_0', 'lazy-mode': 'on', 'load-mode': 'dio',
            'n-predict': '32768', 'temperature': '0.4',
        }

    def test_context_changes_only_launch_c(self):
        changed = runner.preset_for_context(self.original, 262144)
        self.assertEqual(changed['c'], '262144')
        self.assertEqual({k:v for k,v in changed.items() if k!='c'},
                         {k:v for k,v in self.original.items() if k!='c'})
        self.assertEqual(self.original['c'], '500000')

    def test_mode_selection_is_off_first_ordered_subsequence(self):
        self.assertEqual(runner.selected_modes('off,ngram-mod'), ['off','ngram-mod'])
        self.assertEqual(runner.selected_modes('off'), ['off'])
        for invalid in ('ngram-mod', 'off,draft-mtp,ngram-mod', 'off,ngram-mod,ngram-mod'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                runner.selected_modes(invalid)

    def test_plan_replay_rejects_context_runtime_or_model_changes(self):
        expected={'context_size':262144,'runtime_env_sha256':'a'*64,'model_state':{'size_bytes':8}}
        runner.check_plan_identity(expected,expected)
        for key,value in [('context_size',500000),('runtime_env_sha256','b'*64),('model_state',{'size_bytes':9})]:
            changed=dict(expected);changed[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.check_plan_identity(changed,expected)

    def test_prepare_emits_two_context_plans_without_changing_other_flags(self):
        # Synthetic fixtures only: no saved project/catalog/request owner data is read.
        with tempfile.TemporaryDirectory(prefix='qwen4-plan-',dir=r'D:\Codex\work') as scratch:
            root=Path(scratch);model_root=root/'models';model_root.mkdir()
            (model_root/runner.MODEL).write_bytes(b'synthetic-model-identity')
            canonical=root/'canonical.json'
            canonical.write_text(json.dumps({'temperature':0.4,'max_tokens':32768,'top_k':20,'min_p':0,
                'messages':[{'role':'system','content':'synthetic system'}],
                'tools':[{'function':{'name':f'tool_{i}'}} for i in range(134)]}),encoding='utf-8')
            catalog=root/'catalog.json'
            flags={'c':'500000','n-gpu-layers':'99','np':'1','b':'512','ub':'64','threads':'8',
                'threads-batch':'8','cache-type-k':'q8_0','cache-type-v':'q8_0','lazy-mode':'on',
                'load-mode':'dio','n-predict':'32768','jinja':'true'}
            catalog.write_text(json.dumps({'models':[{'model_id':runner.MODEL,'ini':flags,
                'request':{'temperature':0.4,'max_tokens':32768,'top_k':20,'min_p':0}}]}),encoding='utf-8')
            runtime_env=root/'runtime-env.json';runtime_env.write_text('{}',encoding='utf-8')
            server_dir=root/'server';server_dir.mkdir()
            server=server_dir/'llama-server.exe';server.write_bytes(b'synthetic-exe')
            runtime_bin=root/'runtime-bin';runtime_bin.mkdir()
            runtime_dll=runtime_bin/'ggml-hip.dll';runtime_dll.write_bytes(b'synthetic-dll-v1')
            expected_rows={'revision':runner.DATASET_REVISION,'rows':[{'row_index':0,'row':{
                'question_id':'synthetic-id','category':'mixed','turns':['synthetic turn']}}]}
            outputs=[]
            for context in (262144,500000):
                output=root/f'context-{context}';output.mkdir()
                (output/'speed-bench-selected.private.json').write_text(json.dumps(expected_rows),encoding='utf-8')
                args=type('Args',(),{'output_root':output,'preset_catalog':catalog,'canonical_request':canonical,
                    'runtime_env':runtime_env,'model_root':model_root,'context_size':context,'server':server,
                    'runtime_bin':runtime_bin,'modes':'off,ngram-mod','download_data':False,'ngram_match':24,
                    'ngram_min':48,'ngram_max':64,'draft_max':3})()
                _,plan=runner.prepare(args);outputs.append((args,plan))
                self.assertEqual(plan['preset']['c'],str(context))
                self.assertEqual({k:v for k,v in plan['preset'].items() if k!='c'},
                                 {k:v for k,v in flags.items() if k!='c'})
                self.assertEqual(plan['maximum_output_tokens'],32768)
                self.assertEqual(plan['selected_modes'],['off','ngram-mod'])
            changed_args,plan=outputs[0]
            plan_path=changed_args.output_root/'plan.private.json'
            request_path=changed_args.output_root/'speed-case-01.request.private.json'
            prior_plan=plan_path.read_bytes();prior_request=request_path.read_bytes()
            server_sha=runner.digest(server)
            runtime_dll.write_bytes(b'synthetic-dll-v2')
            self.assertEqual(runner.digest(server),server_sha)
            with self.assertRaisesRegex(ValueError,'runtime_artifact_manifest'):
                runner.prepare(changed_args)
            self.assertEqual(plan_path.read_bytes(),prior_plan)
            self.assertEqual(request_path.read_bytes(),prior_request)

            changed_args.context_size=500000
            with self.assertRaisesRegex(ValueError,'context_size'):
                runner.prepare(changed_args)

            invalid_output=root/'invalid-modes'
            invalid_args=type('Args',(),{**vars(changed_args),'output_root':invalid_output,'modes':'ngram-mod,off'})()
            catalog_bytes=catalog.read_bytes()
            with self.assertRaisesRegex(ValueError,'off-first'):
                runner.prepare(invalid_args)
            self.assertFalse(invalid_output.exists())
            self.assertEqual(catalog.read_bytes(),catalog_bytes)


if __name__ == '__main__':
    unittest.main()
