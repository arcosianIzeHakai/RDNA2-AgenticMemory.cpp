"""Mocked ROCm/DIO owner proof; no Windows handles, worker or model is opened."""
import copy
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from golden_trace_gate import require
from qualified_skill_worker import from_owned_rocm_dio_worker
from skill_rocm_worker_log import parse_rocm_dio_log
from skill_shootout_receipts import encode, raw_hash
from skill_worker_file_pin import PrelaunchGGUFFilePin, _WinReadPin

BASE=Path(os.environ.get("SKILL_DIO_PROOF_TEST_ROOT","D:/Codex/work/RDNA2-16GB-Runtime/tmp/1259-rocm-dio-proof"))/("run-"+str(time.monotonic_ns()))


def log_fixture(model):
    return f"""Device 0: AMD Radeon RX 6800 XT, gfx1030 (0x1030)
Device 1: AMD Radeon Graphics, gfx1036
srv load_model: loading model '{model}'
llama_model_loader: loaded meta data with 1 keys and 1 tensors from {model} (version GGUF V3 (latest))
llama_prepare_model_devices: using device ROCm0 (AMD Radeon RX 6800 XT)
load_tensors: loading model tensors, this can take a while... (load_mode = dio)
load_tensors: offloaded 33/33 layers to GPU
llama_context: n_ctx = 16384
llama_context: n_batch = 512
llama_context: n_ubatch = 512
llama_context: n_seq_max = 1
llama_context: flash_attn = enabled
llama_kv_cache: ROCm0 KV buffer size = 100 MiB
llama_kv_cache: K (q8_0): 50 MiB, V (q8_0): 50 MiB
common_param: n_threads = 8
srv load_model: initializing n_ctx_slot = 16384
srv server_run_i: model loaded
srv server_on_li: listening on http://127.0.0.1:54321
"""


class FakePinBackend:
    last=None
    def __init__(self,path):
        type(self).last=self
        self.closed=False;self.raw=path.read_bytes()
        self.metadata={"path":str(path),"volume_serial":"2"*16,"file_id":"1"*32,
                       "size_bytes":len(self.raw),"last_write_ticks":123}
    def identity(self):
        require(not self.closed)
        return dict(self.metadata)
    def chunks(self):yield self.raw
    def close(self):self.closed=True


class RocmDIOProofTest(unittest.TestCase):
    def setUp(self):
        self.root=BASE/self._testMethodName;self.root.mkdir(parents=True)
        self.model=self.root/"model.gguf";self.model.write_bytes(b"mocked GGUF bytes; never loaded")
        self.model_hash=raw_hash(self.model.read_bytes())

    def test_windows_pin_requests_read_sharing_without_write_or_delete(self):
        functions=("CreateFileW","CloseHandle","GetFileInformationByHandleEx","GetFileSizeEx","SetFilePointerEx","ReadFile","GetFinalPathNameByHandleW")
        api=SimpleNamespace(**{name:Mock(return_value=1) for name in functions})
        with patch("skill_worker_file_pin.ctypes.WinDLL",return_value=api,create=True):
            if os.name!="nt":return
            pin=_WinReadPin(self.model)
            args=api.CreateFileW.call_args.args
            self.assertEqual(args[1],0x80000000)
            self.assertEqual(args[2],0x1)  # SHARE_READ, not SHARE_WRITE or SHARE_DELETE
            self.assertEqual(args[4],3)
            pin.close()
            api.CloseHandle.assert_called_once_with(1)

    def test_pin_hash_identity_lifetime_and_failure_cleanup(self):
        with patch("skill_worker_file_pin._WinReadPin",FakePinBackend):
            with self.assertRaises(ValueError):PrelaunchGGUFFilePin(self.model,"f"*64)
            self.assertTrue(FakePinBackend.last.closed)
            pin=PrelaunchGGUFFilePin(self.model,self.model_hash)
            self.assertEqual(pin.snapshot()["share_mode"],"read_only_no_write_no_delete")
            pin.backend.metadata["file_id"]="3"*32
            with self.assertRaises(ValueError):pin.snapshot()
            pin.close()
            with self.assertRaises(ValueError):pin.snapshot()

    def test_complete_dio_startup_and_exact_gpu_kv_settings(self):
        facts=parse_rocm_dio_log(log_fixture(self.model),self.model)
        actual=facts["effective_settings"]
        self.assertEqual((actual["device"],actual["gfx_arch"],actual["load_mode"]),("ROCm0","gfx1030","dio"))
        self.assertEqual((actual["n_ctx"],actual["n_ctx_slot"],actual["n_batch"],actual["n_ubatch"]),(16384,16384,512,512))
        self.assertEqual((actual["kv_device"],actual["kv_k"],actual["kv_v"]),("ROCm0","q8_0","q8_0"))
        self.assertEqual((actual["offloaded_layers"],actual["model_layers"]),(33,33))
        (self.root/"mocked-startup.log").write_bytes(log_fixture(self.model).encode())

    def test_fallback_incomplete_wrong_arch_mode_or_model_is_refused(self):
        log=log_fixture(self.model)
        alternate=self.root/"other.gguf";alternate.write_bytes(b"other")
        variants=[log+"Falling back to buffered I/O\n",log+"Failed to open file for unbuffered I/O\n",
                  log.replace("load_mode = dio","load_mode = mmap"),log.replace("gfx1030","gfx1036"),
                  log.replace("srv server_run_i: model loaded", "not ready"),log.replace(str(self.model),str(alternate)),
                  log+"llama_model_loader: additional 1 GGUFs metadata loaded.\n"]
        for text in variants:
            with self.assertRaises(ValueError):parse_rocm_dio_log(text,self.model)

    def test_owned_dio_worker_without_mapping_requires_prelaunch_pin_and_exact_hip_set(self):
        server=self.root/"server.exe";server.write_bytes(b"mock server")
        template=self.root/"template.jinja";template.write_bytes(b"mock template")
        hip=self.root/"ggml-hip.dll";hip.write_bytes(b"mock HIP backend")
        amd=self.root/"amdhip64.dll";amd.write_bytes(b"mock AMD runtime")
        log_path=self.root/"startup.log";log_path.write_bytes(log_fixture(self.model).encode())
        settings=parse_rocm_dio_log(log_fixture(self.model),self.model)["effective_settings"]
        settings_path=self.root/"worker-settings.json";settings_path.write_bytes(encode(settings))
        command=[str(server),"-m",str(self.model),"--chat-template-file",str(template),"--alias","fixture",
                 "--host","127.0.0.1","--port","54321","--device","ROCm0","-ngl","99","--load-mode","dio"]
        expected={"server":str(server),"model":str(self.model),"template":str(template),"model_id":"fixture",
                  "model_sha256":self.model_hash,"template_sha256":raw_hash(template.read_bytes()),
                  "worker_kind":"rocm_dio","requested_gpu_layers":99,"worker_settings":settings,
                  "runtime_files":{str(p):raw_hash(p.read_bytes()) for p in (server,hip,amd)}}
        with patch("skill_worker_file_pin._WinReadPin",FakePinBackend):
            pin=PrelaunchGGUFFilePin(self.model,self.model_hash)
            proc=SimpleNamespace(pid=123,args=command,poll=lambda:None)
            state={"maps":[server,hip,amd],"listener":123,"created":(pin.ready_at_us+100_000)/1_000_000}
            process=SimpleNamespace(pid=123,is_running=lambda:True,create_time=lambda:state["created"],
                exe=lambda:str(server),cmdline=lambda:command,
                memory_maps=lambda **_:[SimpleNamespace(path=str(p)) for p in state["maps"]])
            fake=SimpleNamespace(Process=lambda _:process,CONN_LISTEN="LISTEN",
                net_connections=lambda **_:[SimpleNamespace(status="LISTEN",pid=state["listener"],
                    laddr=SimpleNamespace(ip="127.0.0.1",port=54321))])
            worker=from_owned_rocm_dio_worker(proc,command,server,self.model,template,
                "http://127.0.0.1:54321/v1/chat/completions",lambda *_:None,log_path,settings_path,pin)
            with patch.dict("sys.modules",{"psutil":fake}):
                if os.name=="nt":
                    result=worker.snapshot(expected)
                    self.assertEqual(result["model_file_pin"]["sha256"],self.model_hash)
                    self.assertNotIn(self.model,state["maps"])
                state["maps"]=[server,hip]
                with self.assertRaises(ValueError):worker.snapshot(expected)
                state["maps"]=[server,hip,amd]
                state["listener"]=999
                with self.assertRaises(ValueError):worker.snapshot(expected)
                state["listener"]=123
                state["created"]=(pin.ready_at_us-100_000)/1_000_000
                worker.start_time_us=None
                with self.assertRaises(ValueError):worker.snapshot(expected)
                pin.close()
                with self.assertRaises(ValueError):worker.snapshot(expected)


if __name__=="__main__":
    print("retained_mock_proof_root="+str(BASE))
    unittest.main()
