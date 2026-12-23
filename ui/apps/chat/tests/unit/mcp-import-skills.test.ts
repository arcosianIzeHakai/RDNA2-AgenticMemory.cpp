/**
 * Skill folders: a directory with a SKILL.md is a skill, and its
 * frontmatter names and summarizes it. The scan only reads; importing is a
 * separate opt-in step through the runtime's skill authoring op.
 */

import { nodeDetectionFileSystem } from '../helpers/detection-fs';
import {
	parseSkillFrontmatter,
	scanSkillsDirectory,
	skillKey,
	skillNameOf,
	skillSummaryOf,
	toSkillProposal
} from '#lib/extensions/mcp/import/index.ts';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from 'vitest';

const FIXTURES = fileURLToPath(new URL('./fixtures/mcp-detect', import.meta.url));
const SOURCE = { id: 'claude-skills', label: 'Claude skills' };
const created: string[] = [];

afterAll(() => {
	for (const path of created) rmSync(path, { force: true, recursive: true });
});

function temporarySkillsRoot(): string {
	const root = mkdtempSync(join(tmpdir(), 'mcp-skills-'));

	created.push(root);

	return root;
}

describe('parseSkillFrontmatter', () => {
	it('reads name and description from a frontmatter block', () => {
		expect(
			parseSkillFrontmatter('---\nname: pdf\ndescription: "Read PDFs."\n---\n\n# PDF\n')
		).toEqual({ description: 'Read PDFs.', name: 'pdf' });
	});

	it('returns empty fields without a frontmatter block', () => {
		expect(parseSkillFrontmatter('# Title\n\ntext')).toEqual({ description: '', name: '' });
	});

	it('stops at the closing marker', () => {
		expect(parseSkillFrontmatter('---\nname: a\n---\ndescription: not frontmatter')).toEqual({
			description: '',
			name: 'a'
		});
	});

	it('keeps the first value of a repeated key', () => {
		expect(parseSkillFrontmatter('---\nname: first\nname: second\n---\n')).toEqual({
			description: '',
			name: 'first'
		});
	});
});

describe('skillNameOf / skillSummaryOf', () => {
	it('prefers the frontmatter, then falls back', () => {
		expect(skillNameOf('folder', '---\nname: named\n---\n')).toBe('named');
		expect(skillNameOf('folder', '# Heading\n')).toBe('folder');
		expect(skillSummaryOf('---\ndescription: described\n---\n')).toBe('described');
		expect(skillSummaryOf('# Heading\n\nfirst prose\n')).toBe('first prose');
	});

	it('truncates a long first prose line', () => {
		const summary = skillSummaryOf('# H\n\n' + 'x'.repeat(500));

		expect(summary.length).toBeLessThanOrEqual(200);
		expect(summary.endsWith('...')).toBe(true);
	});
});

describe('scanSkillsDirectory', () => {
	it('lists SKILL.md folders and skips everything else', async () => {
		const root = temporarySkillsRoot();

		mkdirSync(join(root, 'kept'));
		writeFileSync(join(root, 'kept', 'SKILL.md'), '---\nname: kept\ndescription: Kept.\n---\n');
		mkdirSync(join(root, 'not-a-skill'));
		writeFileSync(join(root, 'not-a-skill', 'README.md'), 'no skill here');
		writeFileSync(join(root, 'loose.md'), 'a file at the root');

		const skills = await scanSkillsDirectory(nodeDetectionFileSystem(root), '', SOURCE);

		expect(skills).toHaveLength(1);
		expect(skills[0]).toMatchObject({
			name: 'kept',
			sourceId: 'claude-skills',
			sourceLabel: 'Claude skills',
			summary: 'Kept.'
		});
		expect(skills[0]?.path.endsWith('kept') || skills[0]?.path === 'kept').toBe(true);
	});

	it('returns nothing for a missing root', async () => {
		expect(await scanSkillsDirectory(nodeDetectionFileSystem(FIXTURES), 'nope', SOURCE)).toEqual(
			[]
		);
	});

	it('reads the frontmatter of a real skill folder', async () => {
		const skills = await scanSkillsDirectory(
			nodeDetectionFileSystem(FIXTURES),
			'home/.claude/skills',
			SOURCE
		);

		expect(skills.map((skill) => skill.name)).toEqual(['pdf']);
		expect(skills[0]?.instructions).toContain('# PDF');
	});
});

describe('toSkillProposal', () => {
	it('asks for nothing: a scanned skill is untrusted until reviewed', async () => {
		const skills = await scanSkillsDirectory(
			nodeDetectionFileSystem(FIXTURES),
			'home/.claude/skills',
			SOURCE
		);
		const proposal = toSkillProposal(skills[0]!);

		expect(proposal).toMatchObject({
			manifest: {
				allow_network: false,
				allow_script_exec: false,
				allowed_paths: [],
				required_tools: []
			},
			name: 'pdf',
			summary: 'Read and fill PDF forms.'
		});
		expect(proposal.instructions.length).toBeGreaterThan(0);
		expect(skillKey(skills[0]!)).toContain('claude-skills');
	});
});
