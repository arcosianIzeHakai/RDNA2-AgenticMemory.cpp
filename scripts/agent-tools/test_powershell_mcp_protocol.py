"""Windows process-level checks for the owned PowerShell MCP bridge."""
import asyncio
import ctypes
import importlib.util
import os
from pathlib import Path
import re
import sys
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
BRIDGE = HERE / 'powershell_mcp_bridge.py'


@unittest.skipUnless(os.name == 'nt', 'PowerShell bridge integration requires Windows')
class PowerShellMCPProtocolTests(unittest.TestCase):
    def test_wire_error_status_diagnostic_and_successful_repeats(self):
        async def check():
            with open(os.devnull, 'w', encoding='utf-8') as errlog:
                params = StdioServerParameters(command=sys.executable, args=['-B', str(BRIDGE)], errlog=errlog)
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        for _ in range(4):
                            result = await session.call_tool(
                                'execute_command',
                                {'command': '[pscustomobject]@{value=7} | ConvertTo-Json -Compress'},
                            )
                            text = '\n'.join(item.text for item in result.content if hasattr(item, 'text'))
                            self.assertFalse(result.is_error)
                            self.assertEqual(text, '{"value":7}')
                        missing = Path(os.environ.get('TEMP', os.environ.get('TMP', '.'))) / 'rdna2-bridge-missing-probe.txt'
                        command = "Get-Item -LiteralPath '" + str(missing).replace("'", "''") + "' | Out-String"
                        result = await session.call_tool('execute_command', {'command': command})
                        text = '\n'.join(item.text for item in result.content if hasattr(item, 'text'))
                        self.assertTrue(result.is_error)
                        self.assertIn('Cannot find path', text)
                        self.assertIn('Recovery lesson:', text)
                        self.assertNotIn('\x1b[', text)
                        wrapper = await session.call_tool(
                            'execute_command', {'command': 'powershell -Command Get-Date'}
                        )
                        wrapper_text = '\n'.join(item.text for item in wrapper.content if hasattr(item, 'text'))
                        self.assertTrue(wrapper.is_error)
                        self.assertIn('this tool already starts PowerShell', wrapper_text)
                        self.assertIn('No child process was created', wrapper_text)

        asyncio.run(check())

    def test_fourth_identical_failure_is_blocked_with_mcp_error_status(self):
        async def check():
            with open(os.devnull, 'w', encoding='utf-8') as errlog:
                params = StdioServerParameters(command=sys.executable, args=['-B', str(BRIDGE)], errlog=errlog)
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        missing = Path(os.environ.get('TEMP', os.environ.get('TMP', '.'))) / 'rdna2-bridge-repeat-missing-probe.txt'
                        command = "Get-Item -LiteralPath '" + str(missing).replace("'", "''") + "' | Out-String"
                        for attempt in range(4):
                            result = await session.call_tool('execute_command', {'command': command})
                            text = '\\n'.join(item.text for item in result.content if hasattr(item, 'text'))
                            self.assertTrue(result.is_error)
                            if attempt < 3:
                                self.assertIn('Cannot find path', text)
                            else:
                                self.assertIn('already failed 3 times', text)
                                self.assertIn('No command was executed', text)

        asyncio.run(check())

    def test_timeout_stops_owned_child_process(self):
        spec = importlib.util.spec_from_file_location('rdna2_bridge_timeout_integration', BRIDGE)
        bridge = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bridge
        spec.loader.exec_module(bridge)
        old_timeout = bridge.COMMAND_TIMEOUT_SECONDS
        bridge.COMMAND_TIMEOUT_SECONDS = 2
        command = (
            "$psi = [Diagnostics.ProcessStartInfo]::new(); "
            "$psi.FileName = Join-Path $env:WINDIR 'System32\\cmd.exe'; "
            "$psi.Arguments = '/c \"ping.exe -n 30 127.0.0.1 >nul\"'; "
            "$psi.UseShellExecute = $false; "
            "$child = [Diagnostics.Process]::Start($psi); "
            "[Console]::Out.WriteLine('CHILD_PID=' + $child.Id); [Console]::Out.Flush(); "
            "Wait-Process -Id $child.Id"
        )
        try:
            with self.assertRaises(bridge.ToolError) as caught:
                bridge.execute_command(command)
            self.assertIn('timed out after 2 seconds', str(caught.exception))
            match = re.search(r'CHILD_PID=(\d+)', str(caught.exception))
            self.assertIsNotNone(match, 'Child PID was not returned before timeout')
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            kernel.WaitForSingleObject.restype = ctypes.c_uint
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x00100000, 0, int(match.group(1)))
            if handle:
                try:
                    self.assertNotEqual(kernel.WaitForSingleObject(handle, 0), 0x00000102,
                                        'The command-owned child survived the timeout')
                finally:
                    kernel.CloseHandle(handle)
        finally:
            bridge.COMMAND_TIMEOUT_SECONDS = old_timeout


if __name__ == '__main__':
    unittest.main()
