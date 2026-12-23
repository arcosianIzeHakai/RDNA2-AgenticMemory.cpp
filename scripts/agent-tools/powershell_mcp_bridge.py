#!/usr/bin/env python3
import os
import re
import time
import threading
import shutil
import subprocess
import sys
from pathlib import Path

# Locate Win32 PowerShell (avoid MSIX WindowsApps stubs that escape Win32 JobObjects)
def _select_powershell():
    candidates = [
        r"C:\Program Files\PowerShell\7\pwsh.exe",
        r"C:\Program Files (x86)\PowerShell\7\pwsh.exe",
        shutil.which("pwsh.exe"),
        shutil.which("pwsh"),
        os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), r"System32\WindowsPowerShell\v1.0\powershell.exe"),
        shutil.which("powershell.exe"),
    ]
    non_alias = [p for p in candidates if p and os.path.exists(p) and "\\WindowsApps\\" not in os.path.normpath(p)]
    if non_alias:
        return non_alias[0]
    return next((p for p in candidates if p and os.path.exists(p)), "powershell.exe")


PWSH_EXE = _select_powershell()

# Support both MCP SDK 1.x (FastMCP) and 2.x (MCPServer)
try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("PowerShell-PythonBridge")
except (ImportError, ModuleNotFoundError):
    from mcp.server.mcpserver import MCPServer
    mcp = MCPServer("PowerShell-PythonBridge")

try:
    from mcp.server.fastmcp.exceptions import ToolError
except ImportError:
    try:
        # The current MCPServer SDK moved ToolError out of FastMCP. Importing
        # that SDK's exception is essential: its tool runner deliberately hides
        # unexpected exceptions, which would otherwise hide the PowerShell
        # diagnostic from the agent too.
        from mcp.server.mcpserver.tools.base import ToolError
    except ImportError:
        class ToolError(RuntimeError):
            pass

history = {}
target_history = {}
_history_lock = threading.Lock()
FAILURE_COOLDOWN = 300
MAX_IDENTICAL_FAILURES = 3
MAX_TARGET_FAILURES = 3
COMMAND_TIMEOUT_SECONDS = 24
OUTPUT_DRAIN_SECONDS = 2
POWERSHELL_ERROR_MARKER = 'RDNA2_POWERSHELL_ERROR:'
_DETACHED_PROCESS = re.compile(
    r'(?im)(?:^|[;|{}][ \t]*|\r?\n[ \t]*)(?:&[ \t]*)?'
    r'(?:Start-Process|Start-Job|Start-ThreadJob|Register-ScheduledJob|New-Job|saps|start)'
    r'(?=$|[ \t;|{}])'
)
_SHELL_WRAPPER = re.compile(r'(?i)^\s*(?:&\s*)?(?:pwsh|powershell|cmd)(?:\.exe)?\b')
_PS_SCRIPT_PATH = re.compile(
    r'(?im)(?:^|[;|{}]|\r?\n)\s*(?:&|\.)\s*(?:'
    r"'(?P<single>[^']+\.ps1)'|\"(?P<double>[^\"]+\.ps1)\"|(?P<bare>[^\s;|]+\.ps1))",
)
_CSV_NUMERIC_CAST = r'\[\s*(?:decimal|double|single|float|u?int(?:8|16|32|64)?|long|short)\s*\]\s*'
_CSV_PROPERTY_PRODUCT = re.compile(
    r'(?P<left_cast>' + _CSV_NUMERIC_CAST + r')?(?P<left>\$(?:_|[A-Za-z_]\w*)\s*\.\s*[A-Za-z_]\w*)\s*\*\s*'
    r'(?P<right_cast>' + _CSV_NUMERIC_CAST + r')?(?P<right>\$(?:_|[A-Za-z_]\w*)\s*\.\s*[A-Za-z_]\w*)',
    re.I,
)
_CSV_COLLECTION_CAST = re.compile(r'\[\s*decimal\s*\]\s*\$(?:data|csv|rows|grp)\b\s*\|', re.I)
_CSV_SUM_MISUSE = re.compile(
    r'\bMeasure-Object\b[^;|\r\n]*\s-Property\s+Sum\b|'
    r'\bMeasure-Object\b[^;|\r\n]*\s-Sum\b[^;|\r\n]*\s-Property\s+Sum\b', re.I,
)
_CSV_LITERAL_INTERPOLATION = re.compile(
    r"\b(?:Write-Host|Write-Output|Write-Warning|Write-Error)\s+'[^'\r\n]*\$(?:[A-Za-z_]\w*|\()[^'\r\n]*'", re.I,
)
_JSON_ASSIGNMENT = re.compile(r'\$json\s*=\s*\[\s*pscustomobject\s*\]@\{', re.I)
_JSON_PIPE = re.compile(r'\$json\s*\|\s*ConvertTo-Json\b', re.I)


def _has_uncast_csv_product(command):
    if not re.search(r'\bImport-Csv\b', command, re.I):
        return False
    return any(not match.group('left_cast') or not match.group('right_cast')
               for match in _CSV_PROPERTY_PRODUCT.finditer(command))


def _uses_import_csv(command):
    if re.search(r'\bImport-Csv\b', command, re.I):
        return True
    for match in _PS_SCRIPT_PATH.finditer(command):
        script_path = next((value for value in match.groupdict().values() if value), None)
        if not script_path:
            continue
        try:
            if re.search(r'\bImport-Csv\b', Path(script_path).read_text(encoding='utf-8-sig'), re.I):
                return True
        except (OSError, UnicodeError):
            continue
    return False


def _has_unclosed_json_object(command):
    assignment = _JSON_ASSIGNMENT.search(command)
    if not assignment:
        return False
    pipeline = _JSON_PIPE.search(command, assignment.end())
    if not pipeline:
        return False
    depth = 1
    quote = None
    index = assignment.end()
    while index < pipeline.start():
        char = command[index]
        if quote == "'":
            if char == "'":
                if index + 1 < pipeline.start() and command[index + 1] == "'":
                    index += 2
                    continue
                quote = None
        elif quote == '"':
            if char == '`':
                index += 2
                continue
            if char == '"':
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
        index += 1
    return depth > 0

def _check_failure_limit(command):
    now = time.monotonic()
    with _history_lock:
        item = history.get(command)
        if item and now - item[1] >= FAILURE_COOLDOWN:
            del history[command]
            item = None
        if item and item[0] >= MAX_IDENTICAL_FAILURES:
            remaining = max(1, int(FAILURE_COOLDOWN - (now - item[1]) + 0.999))
            raise ToolError(
                'Blocked before execution: this unchanged PowerShell command already failed '
                + str(item[0]) + ' times. Correct the reported cause or use a different approach. '
                + 'The block expires in about ' + str(remaining) + ' seconds. No command was executed.'
            )


_IMPORT_CSV_LITERAL = re.compile(
    r'\bImport-Csv\b\s+(?:-(?:LiteralPath|Path)\s+)?'
    r"(?:(?P<single>'[^']+')|(?P<double>\"[^\"\r\n]+\")|(?P<bare>[^\s;|,]+))",
    re.I,
)
_CSV_INSPECTION = re.compile(
    r'\b(?:Get-Content|Get-Item|Get-ChildItem|Resolve-Path)\b|'
    r'\bImport-Csv\b[^;|\r\n]*\|\s*(?:Select-Object|ForEach-Object)\b|'
    r'PSObject\s*\.\s*Properties\s*\.\s*Name',
    re.I,
)


_CSV_LITERAL_PATH = re.compile(
    r"(?:'([^'\r\n]+\.csv)'|\"([^\"\r\n]+\.csv)\"|([^\s;|,'\"]+\.csv))",
    re.I,
)


def _hash_target_path(raw):
    """Normalize and hash a literal CSV file path for target-scoped streak tracking."""
    import hashlib
    if raw[:1] in "'\"":
        raw = raw[1:-1]
    raw = raw.replace('/', os.sep).replace('\\\\', '\\')
    normalized = os.path.normcase(os.path.abspath(os.path.expandvars(raw)))
    return hashlib.sha256(normalized.encode('utf-8', errors='replace')).hexdigest()


def _failure_target_key(command):
    """Hash a literal Import-Csv input path for a small target-scoped breaker."""
    match = _IMPORT_CSV_LITERAL.search(command)
    if not match:
        return None
    raw = next(value for value in match.groupdict().values() if value is not None)
    return _hash_target_path(raw)


def _success_target_keys(command):
    """Collect literal Import-Csv and inspected CSV paths whose failure streak should reset."""
    keys = []
    primary = _failure_target_key(command)
    if primary:
        keys.append(primary)
    for match in _CSV_LITERAL_PATH.finditer(command):
        raw = next((group for group in match.groups() if group), None)
        if raw:
            key = _hash_target_path(raw)
            if key not in keys:
                keys.append(key)
    return keys


def _check_target_failure_limit(command):
    key = _failure_target_key(command)
    if not key or _CSV_INSPECTION.search(command):
        return
    now = time.monotonic()
    with _history_lock:
        item = target_history.get(key)
        if item and now - item[1] >= FAILURE_COOLDOWN:
            del target_history[key]
            item = None
        if item and item[0] >= MAX_TARGET_FAILURES:
            remaining = max(1, int(FAILURE_COOLDOWN - (now - item[1]) + 0.999))
            raise ToolError(
                'Blocked before execution: ' + str(item[0]) + ' CSV calculations for this input failed. '
                'No further calculation ran. Inspect the CSV headers and one sample row with Get-Content or '
                'Import-Csv | Select-Object -First 1, then retry with the exact column names and decimal foreach loops. '
                'This target block expires in about ' + str(remaining) + ' seconds.'
            )

def _record_failure(command, message, failure_kind='execution'):
    now = time.monotonic()
    with _history_lock:
        item = history.get(command)
        count = item[0] if item and item[2] == failure_kind and now - item[1] < FAILURE_COOLDOWN else 0
        count += 1
        history[command] = (count, now, failure_kind)
        target_key = _failure_target_key(command)
        if target_key:
            target_item = target_history.get(target_key)
            target_count = target_item[0] if target_item and now - target_item[1] < FAILURE_COOLDOWN else 0
            target_history[target_key] = (target_count + 1, now, failure_kind)
    if count >= 2:
        message += '\nRecovery lesson: This unchanged command has failed repeatedly. Use the full diagnostic to correct the path, syntax, parameter, or value; do not retry it unchanged.'
    raise ToolError(message)

def _record_success(command):
    with _history_lock:
        history.pop(command, None)
        for target_key in _success_target_keys(command):
            target_history.pop(target_key, None)

_ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
_PS_ERROR = re.compile(
    r"CategoryInfo\s*:|FullyQualifiedErrorId\s*:|RDNA2_POWERSHELL_ERROR:|"
    r"\b(?:ParserError|CommandNotFoundException|ParameterBindingException|RuntimeException|"
    r"MethodInvocationException|ItemNotFoundException|FileNotFoundException)\b|"
    r"is not recognized as (?:a|the) name of a (?:cmdlet|function)|"
    r"^\s*(?:Get-Item|Get-ChildItem|Import-Csv|ConvertFrom-Csv|ConvertFrom-Json|"
    r"Sort-Object|Group-Object|Measure-Object|Set-Content|Add-Content|Resolve-Path|Sum):\s+"
    r"(?:Cannot\b|The term\b|A parameter\b|An item\b|Access to\b|Exception\b)", re.I | re.M,
)


def _wrapped_command(command):
    """Turn PowerShell's non-terminating Error stream into a failing process result."""
    csv_strict_mode = ''
    if _uses_import_csv(command):
        # Missing CSV properties otherwise evaluate to $null and can look like zero totals.
        csv_strict_mode = "Set-StrictMode -Version Latest\n$ErrorActionPreference = 'Stop'\n"
    return (
        '$global:Error.Clear()\n'
        + csv_strict_mode
        + command
        + '\n$__rdna2_errors = @($global:Error)\n'
        + 'if ($__rdna2_errors.Count -gt 0) {\n'
        + '  [Console]::Error.WriteLine("' + POWERSHELL_ERROR_MARKER + ' " + '
        + '(($__rdna2_errors | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine))\n'
        + '  exit 1\n'
        + '}\n'
    )


def _error_kind(output, fallback='execution'):
    plain = _ANSI.sub('', output or '')
    if re.search(r'(?i)(?:cannot find path|cannot find item|no such file)', plain):
        return 'path_not_found'
    if re.search(r'(?i)(?:ParserError|UnexpectedToken|MissingExpression)', plain):
        return 'syntax'
    if re.search(r'(?i)(?:ParameterBindingException|parameter.{0,40}(?:more than once|cannot be found|is missing))', plain):
        return 'parameter'
    if re.search(r'(?i)(?:Cannot convert|cannot be converted|conversion from .{1,60} to .{1,60} failed)', plain):
        return 'type_conversion'
    return fallback


def _recovery_lesson(output, failure_kind, command=''):
    plain = _ANSI.sub('', output or '')
    if re.search(r"(?i)property ['\"]Sum['\"] cannot be found", plain) and re.search(r'\bGroup-Object\b', command, re.I):
        return 'Group-Object results do not have a `.Sum` member. Sum fields in each `.Group` with a decimal accumulator.'
    invalid_property = re.search(r'(?i)value of argument [\"\']([^\"\']+)[\"\'] is not valid', plain)
    if invalid_property:
        return 'CSV field `' + invalid_property.group(1) + '` is not a valid header. Inspect `$rows[0].PSObject.Properties.Name` and use an exact returned name.'
    if re.search(r'(?i)(?:property|member).{0,100}(?:cannot be found|does not exist|is not present)', plain):
        return 'Read the exact CSV headers with `$rows[0].PSObject.Properties.Name`, then use only names returned there.'
    if failure_kind == 'timeout':
        return 'Narrow the input, avoid interactive or background child processes, and do not repeat the unchanged command.'
    if _error_kind(plain) == 'path_not_found':
        return 'List the parent directory and use the exact path returned by the tool; do not guess or silently rewrite it.'
    if _error_kind(plain) == 'parameter':
        return 'Remove duplicate parameters and use the exact parameter name and type shown by the error.'
    if _error_kind(plain) == 'type_conversion':
        return 'Convert the named value to the required type before retrying.'
    if _error_kind(plain) == 'syntax':
        return 'Correct the specific PowerShell syntax error; this tool accepts raw PowerShell, not a shell wrapper.'
    return 'Read the complete error and correct the reported cause before retrying.'


def _command_job(process):
    """Isolate only this new command and its descendants in a private kill-on-close job."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.TerminateJobObject.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "Cannot create private command job")
    if not kernel.AssignProcessToJobObject(job, wintypes.HANDLE(int(process._handle))):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise OSError(error, "Cannot isolate the new command process")
    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
            ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
            ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
            ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
            ('SchedulingClass', wintypes.DWORD),
        ]
    class IoCounters(ctypes.Structure):
        _fields_ = [('ReadOperationCount', ctypes.c_ulonglong), ('WriteOperationCount', ctypes.c_ulonglong),
                    ('OtherOperationCount', ctypes.c_ulonglong), ('ReadTransferCount', ctypes.c_ulonglong),
                    ('WriteTransferCount', ctypes.c_ulonglong), ('OtherTransferCount', ctypes.c_ulonglong)]
    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [('BasicLimitInformation', BasicLimitInformation), ('IoInfo', IoCounters),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
    limits = ExtendedLimitInformation()
    limits.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        error = ctypes.get_last_error()
        kernel.TerminateJobObject(job, 1)
        kernel.CloseHandle(job)
        raise OSError(error, 'Cannot apply private child-process lifetime limit')
    return kernel, job


def _resume_command(process):
    """Resume a Windows process only after it is inside its owned job."""
    if os.name != 'nt':
        return
    import ctypes
    from ctypes import wintypes
    ntdll = ctypes.WinDLL('ntdll', use_last_error=True)
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    status = ntdll.NtResumeProcess(wintypes.HANDLE(int(process._handle)))
    if status < 0:
        raise OSError(status, 'Cannot resume isolated PowerShell command')


def _stop_command(process, job):
    # An unnamed job contains only the command we just created and its future
    # descendants. No shared service, existing PID or external job is adopted.
    if job is not None:
        kernel, handle = job
        kernel.TerminateJobObject(handle, 1)
    if process.poll() is None:
        process.kill()
    if getattr(process, 'stdout', None) is None and hasattr(process, 'communicate'):
        try:
            return process.communicate(timeout=OUTPUT_DRAIN_SECONDS)
        except subprocess.TimeoutExpired:
            return '', ''
    try:
        process.wait(timeout=OUTPUT_DRAIN_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    return '', ''


@mcp.tool()
def execute_command(command: str) -> str:
    """Run one command using Windows PowerShell. Use PowerShell syntax, not Bash.

    Send raw PowerShell, never `pwsh -Command`, `powershell -Command`, cmd, Bash,
    `cd /d`, or `&&`. Shell wrappers are rejected before a process is started.
    Each call starts a fresh session: read files and define every variable needed
    in that same command. Example: `$rules = Get-Content .\rules.json -Raw | ConvertFrom-Json; $rows = Import-Csv .\tasks.csv; $eligible = $rows | Where-Object { $_.status -eq 'approved' -and $_.blocked -eq 'no' -and $_.group -in $rules.allowed_groups -and $_.owner -notin $rules.excluded_owners -and [int]$_.cost_cents -le [int]$rules.max_unit_cost_cents }; @($eligible).Count`.
    CSV columns are strings: cast numeric fields before multiplication and use
    decimal accumulators for totals. Example: `$rows=Import-Csv ./orders.csv; $gross=[decimal]0; foreach($r in $rows){$gross += [decimal]$r.units * [decimal]$r.unit_price}; $gross.ToString('F2')`.
    If headers are unknown, inspect `$rows[0].PSObject.Properties.Name` before
    calculating. CSV commands enable strict property checks so guessed headers
    cannot silently turn into zero. Group-Object results store rows in `.Group`;
    they do not expose a `.Sum` member. Do not cast an entire row collection.
    For row count, totals and grouped JSON, build PowerShell objects instead of
    concatenating JSON strings: `$rows=Import-Csv ./orders.csv; $units=[decimal]0; $gross=[decimal]0; foreach($r in $rows){$u=[decimal]$r.units; $units += $u; $gross += $u * [decimal]$r.unit_price}; $byRegion=@(foreach($g in ($rows | Group-Object region)){$ru=[decimal]0; $rg=[decimal]0; foreach($r in $g.Group){$u=[decimal]$r.units; $ru += $u; $rg += $u * [decimal]$r.unit_price}; [pscustomobject]@{region=$g.Name; units=$ru.ToString('0.##'); gross=$rg.ToString('F2')}}); $highest=$byRegion | Sort-Object {[decimal]$_.gross} -Descending | Select-Object -First 1; [pscustomobject]@{row_count=@($rows).Count; total_units=$units.ToString('0.##'); gross=$gross.ToString('F2'); by_region=$byRegion; highest_region=$highest.region} | ConvertTo-Json -Depth 4 -Compress`.
    Errors, including PowerShell's normally non-terminating errors, return as
    MCP execution errors with their diagnostic. Successful output is unchanged.
    Do not start interactive/background child processes; Start-Process, Start-Job,
    Start-ThreadJob and their common aliases are rejected. Foreground child
    processes remain inside the owned job and are terminated with the command
    or at timeout. The 24-second limit is fixed.
    Correct the reported cause instead of retrying an unchanged failing call.
    """
    if not isinstance(command, str) or not command.strip():
        raise ToolError('PowerShell command must be a nonempty string.')
    k = command.strip()
    if _DETACHED_PROCESS.search(command):
        raise ToolError(
            'Detached or background process creation is disabled in this tool '
            '(Start-Process/Start-Job and aliases such as start or saps). '
            'Run the needed command directly in the foreground; the owned process tree is stopped on timeout.'
        )
    _check_failure_limit(k)
    if _SHELL_WRAPPER.search(command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: this tool already starts PowerShell. '
            'Remove the `powershell`, `pwsh`, or `cmd` wrapper and send only raw PowerShell statements. '
            'No child process was created.',
            'shell_wrapper',
        )
    _check_target_failure_limit(k)
    if _has_uncast_csv_product(command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: Import-Csv columns are strings. '
            'Cast both numeric fields before multiplying, for example `[decimal]$_.units * [decimal]$_.unit_price`. '
            'No command was executed. Lesson: use decimal casts and accumulate the values in a loop.',
            'type_conversion',
        )
    if re.search(r'\bImport-Csv\b', command, re.I) and _CSV_COLLECTION_CAST.search(command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: cast the CSV field, not the row collection. '
            'Use a decimal accumulator inside `foreach`. No command was executed.', 'type_conversion',
        )
    if re.search(r'\bImport-Csv\b', command, re.I) and _CSV_SUM_MISUSE.search(command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: `Measure-Object -Property Sum` selects a property named Sum; '
            'it does not sum a numeric stream. Use `Measure-Object -Sum` or a decimal accumulator. No command was executed.',
            'type_conversion',
        )
    if re.search(r'\bImport-Csv\b', command, re.I) and _CSV_LITERAL_INTERPOLATION.search(command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: single-quoted PowerShell strings do not expand variables. '
            'Use double quotes or `-f` formatting. No command was executed.', 'syntax',
        )
    if re.search(r'\bImport-Csv\b', command, re.I) and _has_unclosed_json_object(command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: close the `[pscustomobject]@{ ... }` expression before piping to ConvertTo-Json. '
            'No command was executed.', 'syntax',
        )
    if re.search(r'\bImport-Csv\b', command, re.I) and re.search(r'[；，｛｝]', command):
        _record_failure(
            k,
            '[Tool Failed: execute_command] Rejected before execution: full-width punctuation is not valid PowerShell syntax here. '
            'Use ASCII punctuation. No command was executed.', 'syntax',
        )
    process = None
    job = None
    out_chunks = []
    err_chunks = []
    out_thread = None
    err_thread = None

    def _drain_stream(stream, target):
        try:
            for chunk in iter(stream.readline, ''):
                target.append(chunk)
        except Exception:
            pass

    try:
        process = subprocess.Popen(
            [PWSH_EXE, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _wrapped_command(command)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0)
                           | (getattr(subprocess, "CREATE_SUSPENDED", 0x00000004) if os.name == 'nt' else 0)),
        )
        job = _command_job(process)
        if getattr(process, 'stdout', None) is not None and getattr(process, 'stderr', None) is not None and hasattr(process, 'wait'):
            out_thread = threading.Thread(target=_drain_stream, args=(process.stdout, out_chunks), daemon=True)
            err_thread = threading.Thread(target=_drain_stream, args=(process.stderr, err_chunks), daemon=True)
            out_thread.start()
            err_thread.start()
            _resume_command(process)
            process.wait(timeout=COMMAND_TIMEOUT_SECONDS)
            out_thread.join(OUTPUT_DRAIN_SECONDS)
            err_thread.join(OUTPUT_DRAIN_SECONDS)
            stdout = ''.join(out_chunks)
            stderr = ''.join(err_chunks)
        else:
            _resume_command(process)
            stdout, stderr = process.communicate(timeout=COMMAND_TIMEOUT_SECONDS)
        output = (stdout + "\n" + stderr).strip() if (stdout or stderr) else "Command executed successfully."
        # Successful source/log reads can legitimately print error-class names.
        # Inspect the actual error stream; stdout remains ordinary user data.
        plain_stderr = _ANSI.sub('', stderr or '')
        if process.returncode != 0:
            error_output = (stdout + "\n" + plain_stderr).strip()
            kind = _error_kind(error_output, 'execution')
            _record_failure(k, "PowerShell command failed (exit code " + str(process.returncode) + "). Complete output:\n" + error_output
                            + "\nRecovery lesson: " + _recovery_lesson(error_output, kind, k), kind)
        if _PS_ERROR.search(plain_stderr):
            error_output = (stdout + "\n" + plain_stderr).strip()
            kind = _error_kind(error_output, 'execution')
            _record_failure(k, "PowerShell reported an error. Complete output:\n" + error_output
                            + "\nRecovery lesson: " + _recovery_lesson(error_output, kind, k), kind)
        _record_success(k)
        return output
    except subprocess.TimeoutExpired:
        if process is not None:
            _stop_command(process, job)
        if out_thread is not None:
            out_thread.join(OUTPUT_DRAIN_SECONDS)
        if err_thread is not None:
            err_thread.join(OUTPUT_DRAIN_SECONDS)
        partial = '\n'.join(part for part in (''.join(out_chunks), ''.join(err_chunks)) if part)
        message = "PowerShell command timed out after " + str(COMMAND_TIMEOUT_SECONDS) + " seconds; its owned process tree was stopped."
        if partial:
            message += " Partial output:\n" + partial
        message += "\nRecovery lesson: " + _recovery_lesson(partial, 'timeout', k)
        _record_failure(k, message, 'timeout')
    except OSError as error:
        if process is not None:
            _stop_command(process, job)
        _record_failure(k, "Unable to start or isolate the PowerShell command: " + str(error)
                        + "\nRecovery lesson: Check the PowerShell runtime and process-isolation environment before retrying.", 'process_start')
    finally:
        if job is not None:
            # The private job has KILL_ON_JOB_CLOSE. Closing it also reaps any
            # child PowerShell left running after this command has returned.
            kernel, handle = job
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    mcp.run(transport="stdio")
