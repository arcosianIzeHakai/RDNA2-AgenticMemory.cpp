/**
 * Finding skills on disk.
 *
 * An agent skill is a directory with a `SKILL.md` in it: the body is the
 * instructions, and a small frontmatter block names it and summarizes it.
 * The import UI scans the skill roots of the agents installed on the machine
 * and offers what it finds, one opt-in per skill; nothing is loaded or
 * executed by the scan itself.
 */

import type { DetectionFileSystem } from './detect.ts';

/** One `SKILL.md` folder found under a skill root. */
export interface DetectedSkill {
	name: string;
	summary: string;
	/** The skill folder. */
	path: string;
	skillMdPath: string;
	/** The id of the source root it was found under. */
	sourceId: string;
	sourceLabel: string;
	/** The SKILL.md text, bounded. */
	instructions: string;
}

/** How much of a SKILL.md is kept: the runtime's own authoring limit. */
export const SKILL_MD_MAX_BYTES = 64 * 1024;

interface SkillFrontmatter {
	name: string;
	description: string;
}

function unquote(value: string): string {
	const trimmed = value.trim();

	if (trimmed.length >= 2) {
		const first = trimmed[0];
		const last = trimmed[trimmed.length - 1];

		if ((first === '"' && last === '"') || (first === "'" && last === "'")) {
			return trimmed.slice(1, -1);
		}
	}

	return trimmed;
}

/**
 * Reads the `name` and `description` of a SKILL.md frontmatter block, when it
 * has one. Only the simple `key: value` lines are read: a multi-line block
 * keeps its first line, which is what the list shows.
 */
export function parseSkillFrontmatter(text: string): SkillFrontmatter {
	const lines = text.split(/\r?\n/);

	if (lines[0]?.trim() !== '---') return { description: '', name: '' };

	const out: SkillFrontmatter = { description: '', name: '' };

	for (let i = 1; i < lines.length; i++) {
		const line = lines[i] ?? '';

		if (line.trim() === '---' || line.trim() === '...') break;

		const match = /^(name|description)\s*:\s*(.*)$/.exec(line);

		if (!match) continue;

		const key = match[1] as keyof SkillFrontmatter;

		if (!out[key]) out[key] = unquote(match[2] ?? '');
	}

	return out;
}

/** The first sentence that describes the skill when the frontmatter has none. */
function firstSummaryLine(text: string): string {
	const withoutFrontmatter = text.replace(/^---\r?\n[\s\S]*?\r?\n(---|\.\.\.)\r?\n/, '');

	for (const line of withoutFrontmatter.split(/\r?\n/)) {
		const trimmed = line.trim();

		if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('<!--')) continue;

		return trimmed.length > 200 ? `${trimmed.slice(0, 197)}...` : trimmed;
	}

	return '';
}

/** A skill's display name: its frontmatter name, else its folder's. */
export function skillNameOf(folderName: string, text: string): string {
	const { name } = parseSkillFrontmatter(text);

	return name.trim() || folderName;
}

/** A skill's summary: its frontmatter description, else its first prose line. */
export function skillSummaryOf(text: string): string {
	const { description } = parseSkillFrontmatter(text);

	return description.trim() || firstSummaryLine(text);
}

/** One folder as a skill, or null when it has no readable SKILL.md. */
export async function readSkillFolder(
	fs: DetectionFileSystem,
	path: string,
	folderName: string,
	source: { id: string; label: string }
): Promise<DetectedSkill | null> {
	const skillMdPath = `${path}/SKILL.md`;

	if ((await fs.kind(skillMdPath)) !== 'file') return null;

	let instructions: string;

	try {
		instructions = await fs.readText(skillMdPath, SKILL_MD_MAX_BYTES);
	} catch {
		return null;
	}

	return {
		instructions,
		name: skillNameOf(folderName, instructions),
		path,
		skillMdPath,
		sourceId: source.id,
		sourceLabel: source.label,
		summary: skillSummaryOf(instructions)
	};
}

/**
 * Every `SKILL.md` folder directly under `root`. A missing root is empty, not
 * an error; entries are sorted by name so the list is stable.
 */
export async function scanSkillsDirectory(
	fs: DetectionFileSystem,
	root: string,
	source: { id: string; label: string }
): Promise<DetectedSkill[]> {
	if ((await fs.kind(root)) !== 'dir') return [];

	let entries: { name: string; kind: 'dir' | 'file' }[];

	try {
		entries = await fs.list(root);
	} catch {
		return [];
	}
	const skills: DetectedSkill[] = [];

	for (const entry of entries
		.filter((e) => e.kind === 'dir')
		.sort((a, b) => a.name.localeCompare(b.name))) {
		const skill = await readSkillFolder(fs, `${root}/${entry.name}`, entry.name, source);

		if (skill) skills.push(skill);
	}

	return skills;
}

/** A stable id for one found skill: its source and its folder. */
export function skillKey(skill: DetectedSkill): string {
	return `${skill.sourceId}:${skill.path}`;
}

/** The skill as the runtime's `skills.author` `propose` action reads it. */
export function toSkillProposal(skill: DetectedSkill): {
	name: string;
	summary: string;
	instructions: string;
	manifest: {
		allow_network: boolean;
		allow_script_exec: boolean;
		allowed_paths: string[];
		required_tools: string[];
	};
} {
	return {
		instructions: skill.instructions,
		// Least privilege: a scanned skill is untrusted, so it asks for nothing
		// and the reviewer grants what it needs.
		manifest: {
			allow_network: false,
			allow_script_exec: false,
			allowed_paths: [],
			required_tools: []
		},
		name: skill.name,
		summary: skill.summary || skill.name
	};
}
