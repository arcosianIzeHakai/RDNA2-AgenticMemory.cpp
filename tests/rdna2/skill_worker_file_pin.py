"""Temporary owner read-only GGUF pin; no process/model is launched.

The share-read handle permits other readers, denies write/replacement, and
must be opened and hashed BEFORE the owned worker is created. Close it only
after capture/worker exit. No persistent ownership lock is written.
"""
import ctypes
from ctypes import wintypes
import hashlib
import os
from pathlib import Path
import time

from golden_trace_gate import is_sha256, require


class _WinReadPin:
    def __init__(self, path):
        require(os.name == "nt")
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateFileW.argtypes = [wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                                        wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        self.api.CreateFileW.restype = wintypes.HANDLE
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.api.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
        self.api.GetFileInformationByHandleEx.restype = wintypes.BOOL
        self.api.GetFileSizeEx.argtypes = [wintypes.HANDLE,ctypes.POINTER(ctypes.c_longlong)]
        self.api.GetFileSizeEx.restype = wintypes.BOOL
        self.api.SetFilePointerEx.argtypes = [wintypes.HANDLE,ctypes.c_longlong,ctypes.c_void_p,wintypes.DWORD]
        self.api.SetFilePointerEx.restype = wintypes.BOOL
        self.api.ReadFile.argtypes = [wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),ctypes.c_void_p]
        self.api.ReadFile.restype = wintypes.BOOL
        self.api.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE,wintypes.LPWSTR,wintypes.DWORD,wintypes.DWORD]
        self.api.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        # GENERIC_READ; FILE_SHARE_READ only; OPEN_EXISTING; SEQUENTIAL_SCAN.
        self.handle = self.api.CreateFileW(str(path),0x80000000,0x1,None,3,0x08000000,None)
        require(self.handle not in (None,ctypes.c_void_p(-1).value))

    def identity(self):
        class FileIdInfo(ctypes.Structure):
            _fields_=[("volume",ctypes.c_ulonglong),("identifier",ctypes.c_ubyte*16)]
        class BasicInfo(ctypes.Structure):
            _fields_=[("created",ctypes.c_longlong),("accessed",ctypes.c_longlong),
                      ("written",ctypes.c_longlong),("changed",ctypes.c_longlong),("attributes",wintypes.DWORD)]
        identity, basic, size = FileIdInfo(), BasicInfo(), ctypes.c_longlong()
        require(self.api.GetFileInformationByHandleEx(self.handle,18,ctypes.byref(identity),ctypes.sizeof(identity)))
        require(self.api.GetFileInformationByHandleEx(self.handle,0,ctypes.byref(basic),ctypes.sizeof(basic)))
        require(self.api.GetFileSizeEx(self.handle,ctypes.byref(size)) and size.value>0 and not basic.attributes&0x10)
        buffer=ctypes.create_unicode_buffer(32768)
        count=self.api.GetFinalPathNameByHandleW(self.handle,buffer,len(buffer),0)
        require(0<count<len(buffer))
        path=buffer.value
        if path.startswith("\\\\?\\UNC\\"):path="\\\\"+path[8:]
        elif path.startswith("\\\\?\\"):path=path[4:]
        return {"path":str(Path(path).resolve(strict=True)),"volume_serial":format(identity.volume,"016x"),
                "file_id":bytes(identity.identifier).hex(),"size_bytes":size.value,"last_write_ticks":basic.written}

    def chunks(self):
        require(self.api.SetFilePointerEx(self.handle,0,None,0))
        buffer=ctypes.create_string_buffer(1024*1024)
        while True:
            count=wintypes.DWORD()
            require(self.api.ReadFile(self.handle,buffer,len(buffer),ctypes.byref(count),None))
            if not count.value:break
            yield buffer.raw[:count.value]

    def close(self):
        if self.handle is not None:
            require(self.api.CloseHandle(self.handle))
            self.handle=None


class PrelaunchGGUFFilePin:
    def __init__(self, path, expected_sha256):
        require(is_sha256(expected_sha256))
        self.path=Path(path).resolve(strict=True)
        require(self.path.is_file())
        self.backend=None
        try:
            self.backend=_WinReadPin(self.path)
            before=self.backend.identity()
            hasher=hashlib.sha256();count=0
            for chunk in self.backend.chunks():hasher.update(chunk);count+=len(chunk)
            after=self.backend.identity()
            require(before==after and count==before["size_bytes"] and hasher.hexdigest()==expected_sha256)
            require(os.path.normcase(before["path"])==os.path.normcase(str(self.path)))
            self.identity=before
            self.sha256=expected_sha256
            self.ready_at_us=time.time_ns()//1000
        except Exception:
            self.close()
            raise

    def snapshot(self):
        require(self.backend is not None and self.backend.identity()==self.identity)
        return {**self.identity,"sha256":self.sha256,"ready_at_us":self.ready_at_us,
                "owner_pid":os.getpid(),"share_mode":"read_only_no_write_no_delete"}

    def close(self):
        if self.backend is not None:
            self.backend.close();self.backend=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
