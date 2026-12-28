import type { DoDTask, Mission } from '#lib/types/index.ts';

/** Remove credential fields from tool receipts before creating a portable report. */
function reportReceipt(value: unknown): unknown {
	if (Array.isArray(value)) return value.map(reportReceipt);

	if (value && typeof value === 'object') {
		return Object.fromEntries(Object.entries(value).map(([key, item]) => [key,
			/^(authorization|password|passwd|secret|token|access[_-]?token|refresh[_-]?token|api[_-]?key|system[_-]?prompt|system[_-]?message|credentials)$/i.test(key)
				? '[redacted]' : reportReceipt(item)]));
	}

	if (typeof value === 'string') {
		// Tool arguments and results are sometimes serialized JSON.
		try {
			const parsed: unknown = JSON.parse(value);

			if (parsed && typeof parsed === 'object') return JSON.stringify(reportReceipt(parsed));
		} catch { /* Plain text receipt. */ }

		return value.replace(/\bBearer\s+[A-Za-z0-9._~+/-]+=*/gi, 'Bearer [redacted]');
	}

	return value;
}

/** A local report of the recorded outcome, without runtime configuration. */
export function missionOutcomeText(mission: Mission, task: DoDTask | null): string {
	const table = mission.roundTable;
	const lines = [
		`# Mission ${mission.id}`, '', mission.goal, '',
		`State: ${mission.state}`,
		...(table ? [`Phase: ${table.phase}`] : []),
		...(mission.stopReason ? [`Stop reason: ${mission.stopReason}`] : []),
		...(table?.error ? [`Error: ${table.error}`] : []),
		'', '## Acceptance criteria'
	];

	if (task?.criteria.length) {
		for (const c of task.criteria) lines.push(`- [${c.verdict}] ${c.text}${c.reason ? ` — ${c.reason}` : ''}`);
	} else lines.push('No criteria recorded yet.');

	for (const model of table?.models ?? []) {
		const member = table?.members.find((m) => m.model === model);

		lines.push('', `## ${model}`, '', `Status: ${member?.status || 'pending'}`,
			'', '### Reasoning', '', member?.reasoning || 'No reasoning recorded.',
			'', '### Tool activity', '', member?.toolActivity.length
				? JSON.stringify(reportReceipt(member.toolActivity), null, 2) : 'No tool activity recorded.',
			'', '### Response', '', member?.response || 'No response recorded.');

		if (member?.error) lines.push('', `Error: ${member.error}`);

		if (member?.review) lines.push('', '### Review', '', JSON.stringify(reportReceipt(member.review), null, 2));

		if (member?.reviewReasoning) lines.push('', '### Review reasoning', '', member.reviewReasoning);

		if (member?.reviewToolActivity.length) lines.push('', '### Review tool activity', '',
			JSON.stringify(reportReceipt(member.reviewToolActivity), null, 2));
	}

	return lines.join('\n');
}
