"""Owned bridge regression checks: no shell, MCP service or model is started."""
import sys,time,types,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import powershell_mcp_bridge as bridge

class BridgeTests(unittest.TestCase):
    def setUp(self):
        bridge.history.clear()
        bridge.target_history.clear()
        self.clock=[0.0];self.calls=[]
        self.scenario={'rc':0,'stdout':'successful output','stderr':'','timeout':False}
        outer=self
        class Process:
            def __init__(self,*args,**kwargs):
                self.returncode=None;self.timeouts=[];outer.calls.append(self)
                outer.argv.append(args[0])
                assert kwargs['stdin']==bridge.subprocess.DEVNULL
                assert '-NonInteractive' in args[0]
                if bridge.os.name=='nt':
                    assert kwargs['creationflags'] & getattr(bridge.subprocess,'CREATE_SUSPENDED',0x00000004)
            def communicate(self,timeout=None):
                assert timeout is not None
                self.timeouts.append(timeout)
                if outer.scenario['timeout'] and len(self.timeouts)==1:
                    raise bridge.subprocess.TimeoutExpired('synthetic probe',timeout)
                self.returncode=outer.scenario['rc']
                return outer.scenario['stdout'],outer.scenario['stderr']
            def poll(self):return self.returncode
            def kill(self):self.returncode=-9
        self.argv=[]
        self.patches=[patch.object(bridge,'time',types.SimpleNamespace(monotonic=lambda:self.clock[0])),patch.object(bridge,'_command_job',lambda p:None),patch.object(bridge,'_resume_command',lambda p:None),patch.object(bridge.subprocess,'Popen',Process)]
        for item in self.patches:item.start()
    def tearDown(self):
        for item in reversed(self.patches):item.stop()
        bridge.history.clear()
    def attempt_failure(self,command='failing command'):
        self.scenario.update(rc=1,stdout='',stderr='synthetic failure')
        with self.assertRaises(bridge.ToolError):bridge.execute_command(command)
    def test_four_successes_remain_allowed(self):
        for _ in range(4):self.assertEqual(bridge.execute_command('same command'),'successful output')
        self.assertEqual(len(self.calls),4)
    def test_three_actual_failures_are_signalled(self):
        for _ in range(3):self.attempt_failure()
        self.assertEqual(len(self.calls),3)
    def test_fourth_unchanged_failure_is_blocked_before_execution(self):
        for _ in range(bridge.MAX_IDENTICAL_FAILURES):self.attempt_failure()
        with self.assertRaises(bridge.ToolError):bridge.execute_command('failing command')
        self.assertEqual(len(self.calls),bridge.MAX_IDENTICAL_FAILURES)
    def test_actual_failure_cooldown_expires(self):
        for _ in range(bridge.MAX_IDENTICAL_FAILURES):self.attempt_failure()
        self.clock[0]=301;self.attempt_failure()
        self.assertEqual(len(self.calls),bridge.MAX_IDENTICAL_FAILURES+1)
        self.assertEqual(bridge.history['failing command'][0],1)
    def test_success_clears_failure_streak(self):
        self.attempt_failure();self.scenario.update(rc=0,stdout='successful output',stderr='')
        self.assertEqual(bridge.execute_command('failing command'),'successful output')
        self.assertNotIn('failing command',bridge.history)

    def test_csv_target_breaker_stops_distinct_failed_calculations(self):
        path = r'D:\Codex\work\qualification\orders.csv'
        commands = [
            f"$rows=Import-Csv '{path}'; throw 'synthetic failure one'",
            f"$rows = Import-Csv {path}; throw 'synthetic failure two'",
            f"$rows=Import-Csv '{path}'; throw 'synthetic failure three'",
        ]
        for command in commands:
            self.attempt_failure(command)
        call_count = len(self.calls)
        with self.assertRaisesRegex(bridge.ToolError, '3 CSV calculations for this input failed'):
            bridge.execute_command(f"$rows=Import-Csv '{path}'; $rows.Count")
        self.assertEqual(len(self.calls), call_count)

    def test_csv_header_inspection_and_successful_correction_clear_target_streak(self):
        path = r'D:\Codex\work\qualification\orders.csv'
        for i in range(bridge.MAX_TARGET_FAILURES):
            self.attempt_failure(f"$rows=Import-Csv '{path}'; throw 'synthetic failure {i}'")
        self.assertIn(bridge._failure_target_key(f"Import-Csv '{path}'"), bridge.target_history)
        self.scenario.update(rc=0, stdout='successful output', stderr='')
        self.assertEqual(
            bridge.execute_command(f"Import-Csv '{path}' | Select-Object -First 1 | ConvertTo-Json -Compress"),
            'successful output',
        )
        self.assertFalse(bridge.target_history)
        self.assertEqual(bridge.execute_command(f"$rows=Import-Csv '{path}'; $rows.Count"), 'successful output')
        bridge.target_history.clear()
        bridge.history.clear()

    def test_get_content_csv_inspection_clears_target_streak(self):
        path = r'D:\Codex\work\qualification\orders.csv'
        for i in range(bridge.MAX_TARGET_FAILURES):
            self.attempt_failure(f"$rows=Import-Csv '{path}'; throw 'synthetic failure {i}'")
        self.assertIn(bridge._failure_target_key(f"Import-Csv '{path}'"), bridge.target_history)
        self.scenario.update(rc=0, stdout='header1,header2', stderr='')
        self.assertEqual(
            bridge.execute_command(f"Get-Content -LiteralPath '{path}' -TotalCount 2"),
            'header1,header2',
        )
        self.assertFalse(bridge.target_history)
        self.assertEqual(bridge.execute_command(f"$rows=Import-Csv '{path}'; $rows.Count"), 'header1,header2')

    def test_csv_commands_run_with_strict_property_checks(self):
        self.assertIn('Set-StrictMode -Version Latest', bridge._wrapped_command("Import-Csv '.\\orders.csv'"))
        self.assertNotIn('Set-StrictMode', bridge._wrapped_command('Get-Date'))

    def test_csv_script_invocation_also_gets_strict_property_checks(self):
        with patch.object(bridge.Path, 'read_text', return_value="$rows=Import-Csv './orders.csv'"):
            command = "& 'D:\\Codex\\work\\orders.ps1'"
            self.assertTrue(bridge._uses_import_csv(command))
            self.assertIn('Set-StrictMode -Version Latest', bridge._wrapped_command(command))

    def test_known_csv_calculation_traps_are_rejected_before_process_start(self):
        path = r'D:\Codex\work\qualification\orders.csv'
        invalid = [
            f"$rows=Import-Csv '{path}'; $gross += $r.units * $r.unit_price",
            f"$rows=Import-Csv '{path}'; [decimal]$rows | Measure-Object",
            f"$rows=Import-Csv '{path}'; $rows | Measure-Object -Property Sum",
            f"$rows=Import-Csv '{path}'; Write-Output '$gross'",
            f"$rows=Import-Csv '{path}'; $json=[pscustomobject]@{{rows=$rows.Count; $json | ConvertTo-Json",
            f"$rows=Import-Csv '{path}'； $rows.Count",
        ]
        for command in invalid:
            with self.subTest(command=command):
                with self.assertRaises(bridge.ToolError):
                    bridge.execute_command(command)
        self.assertEqual(self.calls, [])

    def test_csv_header_diagnostic_names_exact_header_recovery(self):
        lesson = bridge._recovery_lesson("The property 'UnitPrice' cannot be found on this object.", 'execution')
        self.assertIn('exact CSV headers', lesson)
    def test_zero_exit_powershell_error_is_not_success(self):
        self.scenario.update(rc=0,stdout='',stderr="Sum: The term 'Sum' is not recognized as a name of a cmdlet")
        with self.assertRaises(bridge.ToolError):bridge.execute_command('synthetic invalid expression')
    def test_get_item_nonterminating_error_is_classified(self):
        self.scenario.update(rc=0,stdout='',stderr="Get-Item: Cannot find path 'D:\\missing' because it does not exist.")
        with self.assertRaises(bridge.ToolError):bridge.execute_command('Get-Item -LiteralPath D:\\missing')
    def test_detached_process_creation_is_rejected_before_launch(self):
        for command in ('Start-Process notepad', 'Start-Job { Get-Date }', 'saps notepad'):
            with self.subTest(command=command):
                with self.assertRaisesRegex(bridge.ToolError, 'Detached or background process creation is disabled'):
                    bridge.execute_command(command)
        self.assertEqual(self.calls,[])
    def test_detached_command_names_in_comments_and_strings_are_not_rejected(self):
        for command in ("Write-Output 'Start-Process notepad'", "# Start-Job { Get-Date }\nWrite-Output ok"):
            with self.subTest(command=command):
                self.assertEqual(bridge.execute_command(command), 'successful output')

    def test_shell_wrappers_are_rejected_before_child_process_creation(self):
        wrappers = (
            'powershell -Command Get-Date',
            'pwsh -c Get-Date',
            'cmd.exe /c dir',
        )
        for command in wrappers:
            with self.subTest(command=command):
                with self.assertRaisesRegex(bridge.ToolError, 'this tool already starts PowerShell'):
                    bridge.execute_command(command)
        self.assertEqual(self.calls, [])

    def test_shell_names_inside_raw_powershell_strings_are_allowed(self):
        self.assertEqual(bridge.execute_command("Write-Output 'powershell -Command'"), 'successful output')
    def test_nonterminating_error_wrapper_clears_and_checks_error_stream(self):
        bridge.execute_command('Write-Output 7')
        wrapped=self.argv[-1][-1]
        self.assertIn('$global:Error.Clear()',wrapped)
        self.assertIn(bridge.POWERSHELL_ERROR_MARKER,wrapped)
        self.assertIn('exit 1',wrapped)
    def test_successful_stdout_may_contain_error_class_names(self):
        self.scenario.update(rc=0,stdout='source contains RuntimeException and ParserError',stderr='')
        self.assertEqual(bridge.execute_command('synthetic successful log read'),'source contains RuntimeException and ParserError')
    def test_timeout_cleanup_waits_are_bounded(self):
        self.scenario.update(timeout=True)
        started=time.monotonic()
        with self.assertRaises(bridge.ToolError):bridge.execute_command('synthetic timeout')
        self.assertEqual(self.calls[-1].timeouts,[bridge.COMMAND_TIMEOUT_SECONDS,bridge.OUTPUT_DRAIN_SECONDS])
        self.assertLess(time.monotonic()-started,1)

if __name__=='__main__':unittest.main()
