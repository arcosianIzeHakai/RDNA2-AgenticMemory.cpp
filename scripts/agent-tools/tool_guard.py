#!/usr/bin/env python3
"""Opt-in host-side tool validation and durable observations. Never edits KV state."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from jsonschema import FormatChecker, validators
from referencing import Registry
from referencing.exceptions import NoSuchResource


class GuardError(ValueError):
    pass


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def _deny_remote(uri: str):
    raise NoSuchResource(ref=uri)


def _validator(schema: dict):
    # The host must supply any referenced definitions in this schema itself.
    # Resolving untrusted tool schemas never downloads remote resources.
    def inspect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ('$ref', '$dynamicRef') and isinstance(item, str) and not item.startswith('#'):
                    raise GuardError('External schema references are disabled; supply local $defs')
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
    inspect(schema)
    validator = validators.validator_for(schema)
    validator.check_schema(schema)
    return validator(schema, registry=Registry(retrieve=_deny_remote), format_checker=FormatChecker())


def _tool(definition: dict) -> dict:
    if definition.get('type') == 'function':
        body = definition.get('function', {})
        name, schema = body.get('name'), body.get('parameters', {'type': 'object'})
        output = body.get('outputSchema')
    else:
        name, schema = definition.get('name'), definition.get('inputSchema', {'type': 'object'})
        output = definition.get('outputSchema')
    if not isinstance(name, str) or not name or not isinstance(schema, dict):
        raise GuardError('Tool requires a nonempty name and object input schema')
    _validator(schema)
    if output is not None:
        if not isinstance(output, dict):
            raise GuardError('outputSchema must be an object')
        _validator(output)
    return {'name': name, 'inputSchema': schema, 'outputSchema': output}


def _text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        content = result.get('content', result.get('body'))
        if isinstance(content, list):
            return '\n'.join(x.get('text', '') for x in content if isinstance(x, dict) and isinstance(x.get('text'), str))
        if isinstance(content, dict):
            return _text(content)
        if isinstance(content, str):
            return content
        for key in ('stdout', 'output', 'message'):
            if isinstance(result.get(key), str):
                return result[key]
    return ''


def tool_result_message(call_id: str, result: Any, *, is_error: bool = False,
                        status: int | str | None = None, lesson: str = '') -> dict:
    """Build a correctly paired OpenAI tool message without discarding failure details.

    Hosts pass the complete raw MCP/API result. Successful single-text results
    retain their exact text. Error messages keep status and body, then may add
    the guard's recovery lesson. The lossless raw result remains in the journal.
    """
    if not isinstance(call_id, str) or not call_id:
        raise GuardError('Tool result message requires the original nonempty call ID')

    body = _text(result)

    failed = is_error
    if isinstance(result, dict):
        failed = failed or result.get('isError') is True or result.get('ok') is False or result.get('success') is False
        if status is None:
            status = result.get('http_status', result.get('status_code', result.get('status')))
        metadata = result.get('_meta')
        rdna2_metadata = metadata.get('rdna2') if isinstance(metadata, dict) else None
        if status is None and isinstance(rdna2_metadata, dict):
            status = rdna2_metadata.get('http_status', rdna2_metadata.get('status_code'))
        if not body and result.get('body') is not None:
            raw_body = result['body']
            body = raw_body.decode('utf-8', errors='replace') if isinstance(raw_body, bytes) else str(raw_body)

    if not body:
        body = canonical(result)

    if not failed and isinstance(status, int) and status >= 400:
        failed = True
    if not failed and isinstance(status, str) and status.isdigit() and int(status) >= 400:
        failed = True

    if failed:
        status_text = f' (HTTP {status})' if status is not None else ''
        content = f'[Tool Error{status_text}]\n{body}'
        if lesson:
            content += '\nRecovery lesson: ' + lesson
    else:
        content = body
    return {'role': 'tool', 'tool_call_id': call_id, 'content': content}


def assess_result(tool: dict, arguments: dict, result: Any, require_json: bool = False) -> dict:
    """Classify observed host result fields; never accepts the model's success claim."""
    text = _text(result)
    name = tool['name'].lower()
    powershell_command = 'powershell' in name and 'execute_command' in name
    command = str(arguments.get('command', arguments.get('cmd', '')))
    search = any(word in name for word in ('search', 'grep', 'find')) or bool(re.search(r'(?i)\b(rg|grep|select-string)\b', command))
    failure, reason, evidence = None, '', {}
    explicit_success = False
    objects = []
    def collect(value, depth=0):
        if not isinstance(value, dict) or depth > 3:
            return
        objects.append(value)
        for key in ('data', 'result', 'structuredContent', '_meta', 'rdna2'):
            collect(value.get(key), depth + 1)
    collect(result)
    parsed = None
    structured = result.get('structuredContent') if isinstance(result, dict) else None
    if text.strip():
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            if require_json or (tool.get('outputSchema') is not None and structured is None):
                failure, reason = 'invalid_json', 'Tool output was required to be JSON but did not parse'
        else:
            collect(parsed)
    # The PowerShell MCP server sometimes returns non-terminating shell errors
    # and its own retry blocker with isError:false. Match actual plain-text
    # diagnostic prefixes only at this qualified execution seam. Valid JSON
    # output (including quoted documentation mentioning "Error") remains data.
    if powershell_command and parsed is None:
        if re.search(r'(?im)^\s*CRITICAL LOOP DETECTION\s*:', text):
            failure, reason = 'native_loop_block', 'The native PowerShell server blocked an unchanged repeated command'
        else:
            diagnostic = re.search(
                r'(?im)^\s*(?:Get-Item|Get-ChildItem|Resolve-Path|Wait-Process|Get-Process|'
                r'Sort-Object|Where-Object|ForEach-Object|Measure-Object|Import-Csv|Export-Csv|'
                r'Get-Content|Set-Content|Add-Content|ConvertFrom-Csv|ConvertTo-Csv|'
                r'ConvertFrom-Json|ConvertTo-Json|Select-Object|Sum|ParserError|InvalidOperation|'
                r'MethodInvocationException|ParameterBindingException|CommandNotFoundException|RuntimeException)\s*:\s*[^\r\n]+', text)
            if diagnostic:
                failure, reason = 'powershell_error', diagnostic.group(0).strip()[:300]
    value_for_schema = structured if structured is not None else parsed if parsed is not None else result
    if tool.get('outputSchema') is not None:
        try:
            _validator(tool['outputSchema']).validate(value_for_schema)
        except Exception as error:
            failure, reason = 'output_schema', 'Tool output failed its declared output schema: ' + str(error).splitlines()[0]
        else:
            explicit_success = True
    for obj in objects:
        reported_kind = obj.get('failure_kind')
        if reported_kind in ('execution_error', 'transport_error', 'protocol_error'):
            failure = reported_kind
            reason = str(obj.get('message') or obj.get('reason') or 'Host reported ' + reported_kind)
        if obj.get('isError') is True or obj.get('ok') is False or obj.get('success') is False:
            if failure is None:
                failure, reason = 'execution_error', 'Actual tool result reports an execution failure'
        if obj.get('isError') is False or obj.get('ok') is True or obj.get('success') is True:
            explicit_success = True
        for key in ('exit_code', 'exitCode', 'returncode'):
            code = obj.get(key)
            if isinstance(code, int) and not isinstance(code, bool):
                evidence[key] = code
                if code == 0:
                    explicit_success = True
                elif code == 1 and search and not failure:
                    evidence['search_exit_no_match'] = True
                else:
                    failure, reason = 'exit_code', 'Actual process exit code is ' + str(code)
        status = obj.get('status', obj.get('http_status', obj.get('status_code')))
        if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
            failure = 'transport_error' if status >= 500 else 'protocol_error'
            reason = 'Actual tool HTTP status is ' + str(status)
        if isinstance(status, str) and status.isdigit() and int(status) >= 400:
            numeric_status = int(status)
            failure = 'transport_error' if numeric_status >= 500 else 'protocol_error'
            reason = 'Actual tool HTTP status is ' + status
        if isinstance(status, str) and status.lower() in ('error', 'failed', 'failure', 'timeout', 'timed_out'):
            failure, reason = 'timeout' if 'time' in status.lower() else 'tool_error', 'Actual tool status is ' + status
        if obj.get('timed_out') is True or obj.get('timeout') is True:
            failure, reason = 'timeout', 'Actual tool execution timed out'
        if obj.get('error') not in (None, '', False, [], {}):
            if failure is None:
                failure, reason = 'execution_error', 'Actual tool error: ' + str(obj['error'])[:240]
        if search and any(obj.get(k) is True for k in ('limitReached', 'limit_reached', 'truncated')):
            failure, reason = 'search_limit', 'Search result reports a limit or truncation'
    if search and re.search(r'(?is)(100[,.]?000|entry|entries).{0,100}(limit|maximum)|(?:limit|maximum).{0,100}(100[,.]?000|entries)', text):
        failure, reason = 'search_limit', 'Search reported its entry limit; the result is incomplete'
    if failure not in ('transport_error', 'protocol_error') and failure and ('timed out' in (text + reason).lower() or 'timeout' in (text + reason).lower()):
        failure = 'timeout'
    no_match = result == [] or parsed == []
    for obj in objects:
        no_match |= any(isinstance(obj.get(k), list) and not obj[k] for k in ('matches', 'files', 'results', 'entries'))
        no_match |= any(obj.get(k) == 0 for k in ('match_count', 'matches_count', 'total_matches'))
    if search and not failure and (no_match or evidence.get('search_exit_no_match') or re.fullmatch(r'(?is)\s*(?:no (?:files|matches|results)(?: found)?[.!]?)\s*', text)):
        return {'status': 'no_match', 'reason': 'Search completed with no matches', 'evidence': evidence, 'guidance': ''}
    if failure:
        raw_error = (text + '\n' + reason).lower()
        if re.search(r'(?:cannot find path|path.{0,80}(?:not found|does not exist)|no such file or directory|\b(?:enoent)\b)', raw_error):
            lesson = 'List the parent directory and use the exact returned path; do not guess or silently rewrite it.'
        elif re.search(r'(?:parameter.{0,80}(?:specified|bound).{0,40}more than once|duplicate.{0,40}parameter|parameter.{0,40}duplicate)', raw_error):
            lesson = 'Remove the repeated parameter and pass it once with the value required by the tool schema.'
        elif re.search(r'(?:cannot convert|conversion from .{1,80} to .{1,80}failed|cannot be converted|expected (?:an? )?(?:integer|number|boolean|string))', raw_error):
            lesson = 'Correct the named value to the exact type required by the tool schema, then retry only that operation.'
        elif (failure in ('search_limit', 'timeout') or 'timed out' in raw_error or 'timeout' in raw_error) and search:
            lesson = 'Narrow the directory and exclude irrelevant large subtrees. search_files matches filenames; use an explicit content-search tool for file contents. Do not repeat this unchanged call.'
        else:
            lesson = 'Check the complete error body and correct the reported field, path, or request before retrying.'
        if powershell_command:
            lesson += ' Every PowerShell invocation starts fresh: include all required file reads, rules, and variable setup in that same call. Correct the actual syntax; do not reuse prior-call variables or repeat an unchanged failed command.'
        return {'status': 'failure', 'kind': failure, 'reason': reason, 'evidence': evidence,
                'lesson': lesson,
                'guidance': 'Host verification: FAILURE (' + failure + '). ' + reason + '. ' + lesson}
    return {'status': 'success' if explicit_success else 'completed_unverified',
            'reason': 'Actual result metadata reports successful execution' if explicit_success else 'Result received without an explicit execution-status signal',
            'evidence': evidence, 'guidance': ''}


class ToolGuard:
    def __init__(self, state_dir: str | Path, session_id: str, max_failed_attempts: int = 3,
                 failure_window_seconds: float = 300, *, stall_lesson_repeats: int = 2,
                 max_stalled_repeats: int = 4, clock=None):
        if (not session_id or max_failed_attempts < 1 or failure_window_seconds <= 0 or
                not math.isfinite(failure_window_seconds) or stall_lesson_repeats < 1 or
                max_stalled_repeats < stall_lesson_repeats):
            raise GuardError('A stable session ID and positive failure-attempt/window limits are required')
        self.directory = Path(state_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.namespace = hashlib.sha256(session_id.encode()).hexdigest()[:24]
        self.trace = self.directory / (self.namespace + '.jsonl')
        self.book = self.directory / (self.namespace + '.playbook.json')
        self.max_failed_attempts = max_failed_attempts
        self.failure_window_seconds = failure_window_seconds
        self.stall_lesson_repeats = stall_lesson_repeats
        self.max_stalled_repeats = max_stalled_repeats
        self._clock = clock or time.time
        self.tools, self.pending, self.seen, self.failures = {}, {}, set(), {}
        self.failure_times = {}
        self.failure_kinds, self.stalls = {}, {}
        self.successes, self.lessons = OrderedDict(), OrderedDict()
        self.sequence = 0
        self._lock = (self.directory / (self.namespace + '.lock')).open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                self._lock.seek(0); self._lock.write(b'0'); self._lock.flush(); self._lock.seek(0)
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.close()
            raise GuardError('Another host guard owns this session; use its existing process')
        try:
            self._replay()
        except Exception:
            self._lock.close()
            raise

    def close(self):
        self._lock.close()

    def _replay(self):
        if not self.trace.exists():
            return
        with self.trace.open('r+b') as stream:
            while True:
                offset = stream.tell(); line = stream.readline()
                if not line:
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    if stream.tell() != self.trace.stat().st_size or line.endswith(b'\n'):
                        raise GuardError('Journal corruption before the final incomplete line; trace preserved')
                    # Preserve the incomplete bytes separately; never discard a
                    # complete prior observation after interrupted shutdown.
                    tail = self.trace.with_name(self.trace.name + '.incomplete-' + str(time.time_ns()))
                    tail.write_bytes(line)
                    stream.seek(offset); stream.truncate(); stream.flush(); os.fsync(stream.fileno())
                    break
                self._apply(event)
                if not line.endswith(b'\n'):
                    stream.seek(0, os.SEEK_END); stream.write(b'\n'); stream.flush(); os.fsync(stream.fileno())

    def _apply(self, event):
        self.sequence = max(self.sequence, event.get('sequence', 0))
        kind = event['event']
        if kind == 'tools_registered':
            for tool in event['tools']:
                self.tools[tool['name']] = tool
        elif kind == 'call_admitted':
            call = event['call']; self.seen.add(call['id']); self.pending[call['id']] = event
        elif kind == 'call_rejected':
            if event.get('call_id'):
                self.seen.add(event['call_id'])
        elif kind in ('failure_reset', 'failure_expired'):
            self.failures.pop(event['signature'], None)
            self.failure_times.pop(event['signature'], None)
            self.failure_kinds.pop(event['signature'], None)
            self.stalls.pop(event['signature'], None)
        elif kind == 'stall_expired':
            self.stalls.pop(event['signature'], None)
        elif kind == 'tool_result':
            admitted = self.pending.pop(event['call_id'], None)
            if admitted is None:
                raise GuardError('Journal result has no admitted call')
            key = admitted['signature']; assessment = event['assessment']
            item = {'tool': admitted['tool']['name'], 'arguments': admitted['arguments'],
                    'status': assessment['status'], 'reason': assessment['reason'],
                    'trace_sequence': event['sequence'], 'evidence': assessment.get('evidence', {})}
            if assessment['status'] == 'failure':
                observed = event['utc_unix_ns'] / 1e9
                previous = self.failure_times.get(key)
                failure_kind = assessment.get('kind', 'failure')
                if (previous is None or observed < previous or observed - previous >= self.failure_window_seconds or
                        self.failure_kinds.get(key) not in (None, failure_kind)):
                    self.failures.pop(key, None)
                self.failures[key] = self.failures.get(key, 0) + 1
                self.failure_times[key] = observed
                self.failure_kinds[key] = failure_kind
                self.stalls.pop(key, None)
                item['identical_failed_attempts'] = self.failures[key]
                item['last_failure_unix_seconds'] = observed
                item['lesson'] = assessment['guidance']
                self.lessons[key] = item; self.lessons.move_to_end(key)
            elif assessment['status'] in ('success', 'no_match'):
                self.failures.pop(key, None)
                self.failure_times.pop(key, None)
                self.failure_kinds.pop(key, None)
                if assessment['status'] == 'no_match' and self._is_search_tool(admitted['tool']):
                    observed = event['utc_unix_ns'] / 1e9
                    result_fingerprint = self._no_match_fingerprint(event.get('result'))
                    prior = self.stalls.get(key)
                    if (prior is not None and prior['result_fingerprint'] == result_fingerprint and
                            0 <= observed - prior['last_observed'] < self.failure_window_seconds):
                        repeats = prior['repeats'] + 1
                    else:
                        repeats = 1
                    self.stalls[key] = {'result_fingerprint': result_fingerprint,
                                        'repeats': repeats, 'last_observed': observed}
                    item['identical_no_match_results'] = repeats
                    if repeats >= self.stall_lesson_repeats:
                        item['lesson'] = ('This identical search has returned no matches repeatedly. '
                                          'Change the search scope or query, or report that no matching files were found.')
                        self.lessons[key] = item; self.lessons.move_to_end(key)
                else:
                    self.stalls.pop(key, None)
                self.successes[key] = item; self.successes.move_to_end(key)
            for collection in (self.successes, self.lessons):
                while len(collection) > 64:
                    collection.popitem(last=False)

    def _append(self, event, **fields):
        record = {'sequence': self.sequence + 1, 'utc_unix_ns': int(self._clock() * 1e9), 'event': event, **fields}
        encoded = (canonical(record) + '\n').encode('utf-8')
        with self.trace.open('ab') as stream:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        self._apply(record)
        return record

    def _write_book(self):
        value = {'session_id': self.session_id, 'through_sequence': self.sequence,
                 'verified_executions': list(self.successes.values()), 'failure_lessons': list(self.lessons.values()),
                 'notice': 'Execution-status evidence only; commands are examples, never automatically rerun. Raw trace is authoritative.'}
        temporary = self.book.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, self.book)

    def register(self, definitions: list[dict]):
        tools = [_tool(x) for x in definitions]
        if len({x['name'] for x in tools}) != len(tools):
            raise GuardError('Duplicate tool names in registration; qualify names by server')
        changed = [x for x in tools if self.tools.get(x['name']) != x]
        if changed:
            self._append('tools_registered', tools=changed)
        return {'registered': len(tools), 'changed': len(changed)}

    def message(self, message: dict):
        if not isinstance(message, dict):
            raise GuardError('message must be a JSON object')
        self._append('message', message=message)
        return {'saved': True, 'sequence': self.sequence}

    def request(self, payload: dict):
        if not isinstance(payload, dict):
            raise GuardError('request payload must be an object')
        self._append('request', payload=payload)
        return {'saved': True, 'sequence': self.sequence}

    @staticmethod
    def _is_search_tool(tool: dict) -> bool:
        name = str(tool.get('name', '')).lower()
        unqualified = re.split(r'[:/]', name)[-1]
        try:
            qualified = json.loads(name)
            if isinstance(qualified, list) and qualified:
                unqualified = str(qualified[-1]).lower()
        except (TypeError, ValueError):
            pass
        description = str(tool.get('description', '')).lower()
        known = {'search_files', 'grep', 'ripgrep', 'select-string', 'findstr'}
        return unqualified in known or (
            'search' in name and any(term in description for term in ('file', 'content', 'directory')))

    @staticmethod
    def _no_match_fingerprint(result: Any) -> str:
        obj = result if isinstance(result, dict) else {'value': result}
        return digest({'text': _text(obj), 'structured': obj.get('structuredContent'),
                       'status': obj.get('status'), 'error': obj.get('error')})

    def prepare(self, call: dict, context: Any = None):
        call_id = call.get('id') if isinstance(call, dict) else None
        try:
            if not isinstance(call_id, str) or not call_id:
                raise GuardError('Tool call requires a nonempty ID')
            if call_id in self.seen:
                raise GuardError('Duplicate tool-call ID; no tool was executed')
            function = call.get('function', {})
            name = function.get('name')
            if name not in self.tools:
                raise GuardError('Unknown tool; register its exact host schema first')
            arguments = function.get('arguments', {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise GuardError('Tool arguments must be a JSON object')
            tool = self.tools[name]
            _validator(tool['inputSchema']).validate(arguments)
            key = digest({'tool': tool, 'arguments': arguments, 'context': context})
            attempts = self.failures.get(key, 0)
            previous = self.failure_times.get(key)
            if attempts and previous is not None and (self._clock() < previous or self._clock() - previous >= self.failure_window_seconds):
                self._append('failure_expired', signature=key, reason='Failure cooldown elapsed; external conditions may have changed')
                attempts = 0
            stall = self.stalls.get(key)
            if stall is not None and (self._clock() < stall['last_observed'] or
                                      self._clock() - stall['last_observed'] >= self.failure_window_seconds):
                self._append('stall_expired', signature=key, reason='No-match cooldown elapsed')
                stall = None
            if stall is not None and stall['repeats'] >= self.max_stalled_repeats:
                remaining = max(0, int(self.failure_window_seconds - (self._clock() - stall['last_observed'])) + 1)
                recovery = ('Host guard: BLOCKED this identical no-match search after ' + str(stall['repeats']) +
                            ' unchanged results. Change its scope or query, or report that no matching files were found. '
                            'The temporary block expires in approximately ' + str(remaining) +
                            ' seconds. No new tool execution occurred.')
                self._append('call_rejected', call_id=call_id, call=call, reason='stalled_no_match',
                              guidance=recovery, signature=key)
                return {'allowed': False, 'reason': 'stalled_no_match', 'stalled_repeats': stall['repeats'],
                        'retry_after_seconds': remaining, 'guidance': recovery}
            if attempts >= self.max_failed_attempts:
                remaining = max(0, int(self.failure_window_seconds - (self._clock() - previous)) + 1)
                recovery = ('Host guard: BLOCKED this normalized identical call after ' + str(attempts) +
                            ' observed failures. Change its scope, arguments, or tool; use a content-search tool for contents. '
                            'Report the blocker if recovery is unavailable. The temporary block expires in approximately ' + str(remaining) +
                            ' seconds without another failure. No new tool execution occurred.')
                self._append('call_rejected', call_id=call_id, call=call, reason='identical_failed_call',
                              guidance=recovery, signature=key)
                return {'allowed': False, 'reason': 'identical_failed_call', 'failed_attempts': attempts,
                        'retry_after_seconds': remaining, 'guidance': recovery}
            self._append('call_admitted', call=call, tool=tool, arguments=arguments, context=context, signature=key)
            return {'allowed': True, 'call_id': call_id, 'arguments': arguments}
        except Exception as error:
            reason = str(error).splitlines()[0]
            guidance = 'Host guard: INVALID tool call. ' + reason + '. No tool execution occurred.'
            self._append('call_rejected', call_id=call_id if isinstance(call_id, str) else None,
                         call=call, reason=reason, guidance=guidance)
            return {'allowed': False, 'reason': 'invalid_call', 'guidance': guidance}

    def result(self, call_id: str, result: Any, require_json: bool = False):
        if call_id not in self.pending:
            self._append('protocol_error', call_id=call_id, result=result, reason='No matching pending call or duplicate result')
            raise GuardError('Result has no matching pending call, or is a duplicate')
        admitted = self.pending[call_id]
        assessment = assess_result(admitted['tool'], admitted['arguments'], result, require_json)
        self._append('tool_result', call_id=call_id, result=result, assessment=assessment)
        self._write_book()
        response = {**assessment, 'call_id': call_id}
        if assessment['status'] == 'no_match' and admitted and self._is_search_tool(admitted['tool']):
            stall = self.stalls.get(admitted['signature'])
            repeats = stall['repeats'] if stall else 1
            response['stalled_repeats'] = repeats
            if repeats >= self.stall_lesson_repeats:
                response['guidance'] = ('This identical search has returned no matches repeatedly. '
                                        'Change the search scope or query, or report that no matching files were found.')
        if assessment['status'] == 'failure':
            response['tool_message'] = tool_result_message(
                call_id, result, is_error=True,
                lesson=assessment.get('lesson', 'Check the actual tool error before retrying.'),
            )
        return response

    def reset_failure(self, signature: str, reason: str):
        if not reason.strip():
            raise GuardError('Explicit host reset requires a reason')
        self._append('failure_reset', signature=signature, reason=reason)
        return {'reset': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', required=True)
    parser.add_argument('--session-id', required=True)
    parser.add_argument('--tools-json', type=Path)
    parser.add_argument('--failure-window-seconds', type=float, default=300)
    parser.add_argument('--stall-lesson-repeats', type=int, default=2)
    parser.add_argument('--max-stalled-repeats', type=int, default=4)
    options = parser.parse_args()
    guard = ToolGuard(options.state_dir, options.session_id, failure_window_seconds=options.failure_window_seconds,
                      stall_lesson_repeats=options.stall_lesson_repeats,
                      max_stalled_repeats=options.max_stalled_repeats)
    try:
        if options.tools_json:
            catalog = json.loads(options.tools_json.read_text(encoding='utf-8-sig'))
            guard.register(catalog.get('tools', catalog) if isinstance(catalog, dict) else catalog)
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                kind = event.get('event')
                if kind == 'register': response = guard.register(event['tools'])
                elif kind == 'prepare': response = guard.prepare(event['call'], event.get('context'))
                elif kind == 'result': response = guard.result(event['call_id'], event['result'], event.get('require_json', False))
                elif kind == 'message': response = guard.message(event['message'])
                elif kind == 'request': response = guard.request(event['payload'])
                elif kind == 'reset_failure': response = guard.reset_failure(event['signature'], event['reason'])
                else: raise GuardError('Unknown event')
                print(canonical({'ok': True, **response}), flush=True)
            except Exception as error:
                print(canonical({'ok': False, 'error': str(error).splitlines()[0]}), flush=True)
    finally:
        guard.close()


if __name__ == '__main__':
    main()
