export interface MediaAviAudio {
	sampleRate: number;
	channels: number;
	bitsPerSample: number;
	blockAlign: number;
	sampleFrames: number;
	durationSeconds: number;
	pcmBytes: Uint8Array;
}
export interface MediaAvi {
	data: Uint8Array;
	width: number;
	height: number;
	fps: number;
	stride: number;
	frames: { offset: number; size: number }[];
	audio: MediaAviAudio | null;
}
export function readMediaAvi(bytes: ArrayBuffer): MediaAvi;
export function buildMediaAviWav(avi: MediaAvi): ArrayBuffer | null;
export function paintMediaAvi(avi: MediaAvi, frame: number, rgba: Uint8ClampedArray): void;
