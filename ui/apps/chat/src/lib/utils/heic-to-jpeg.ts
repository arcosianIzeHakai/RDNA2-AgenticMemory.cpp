import { IMAGE } from '#lib/constants/index.ts';
import { MimeTypeImage } from '#lib/enums/index.ts';
import { withBase } from './base-path';

// Bundled locally under static/vendor/heic-to/ so HEIC/HEIF conversion works fully offline
// with zero CDN/Internet requests.
export const HEIC_TO_LOCAL_ASSET_PATH = '/vendor/heic-to/heic-to.js';

interface HeicToModule {
	heicTo(args: { blob: Blob; type: string; quality?: number }): Promise<Blob>;
}

let modulePromise: Promise<HeicToModule> | null = null;

/** Resolve the locally bundled heic-to ES module URL relative to the app root. */
export function getHeicToModuleUrl(): string {
	const localPath = withBase(HEIC_TO_LOCAL_ASSET_PATH);

	if (typeof window !== 'undefined' && window.location?.href) {
		return new URL(localPath, window.location.href).href;
	}

	return localPath;
}

/**
 * Lazily load the locally bundled heic-to decoder and cache it
 * @returns Promise resolving to the heic-to module
 */
function getHeicTo(): Promise<HeicToModule> {
	if (!modulePromise) {
		modulePromise = import(/* @vite-ignore */ getHeicToModuleUrl()) as Promise<HeicToModule>;
	}

	return modulePromise;
}

/**
 * Convert a HEIC/HEIF file to a compressed JPEG data URL
 * @param file - The HEIC/HEIF file to convert
 * @returns Promise resolving to JPEG data URL
 */
export async function heicFileToJpegDataUrl(file: File | Blob): Promise<string> {
	const { heicTo } = await getHeicTo();
	const jpegBlob = await heicTo({
		blob: file,
		quality: IMAGE.HEIC_JPEG_QUALITY,
		type: MimeTypeImage.JPEG
	});

	return new Promise((resolve, reject) => {
		const reader = new FileReader();

		reader.onload = () => resolve(reader.result as string);
		reader.onerror = () => reject(reader.error);
		reader.readAsDataURL(jpegBlob);
	});
}

/**
 * Check if a MIME type represents a HEIC/HEIF image
 * @param mimeType - The MIME type to check
 * @returns True if the MIME type is image/heic or image/heif
 */
export function isHeicMimeType(mimeType: string): boolean {
	const normalized = mimeType.trim().toLowerCase();

	return normalized === MimeTypeImage.HEIC || normalized === MimeTypeImage.HEIF;
}
