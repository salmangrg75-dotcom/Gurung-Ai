import fs from 'node:fs/promises';
import { GoogleGenAI } from '@google/genai';
import type { ServerConfig } from '../config.ts';
import { isPlaceholderSecret } from '../config.ts';
import type {
  ImageProbeInfo,
  PhotoToVideoConfig,
  ProviderDiagnosticItem,
} from '../../src/shared/types.ts';
import { validateTrustedUpstreamUrl } from '../utils/fileSecurity.ts';
import {
  ProviderExecutionError,
  type PhotoToVideoExecutionInput,
  type PhotoToVideoProvider,
} from './types.ts';

const GEMINI_OMNI_MODEL = 'gemini-omni-1.2-flash';

export function buildPreservationMotionPrompt(
  config: PhotoToVideoConfig,
  imageProbe: ImageProbeInfo
): string {
  const parts: string[] = [];

  parts.push(`Animate this ${imageProbe.width}x${imageProbe.height} photograph naturally: ${config.prompt}.`);

  const strengthInstructions: Record<PhotoToVideoConfig['motionStrength'], string> = {
    low: 'Keep motion subtle, physically grounded, and restrained with minimal displacement.',
    medium: 'Use balanced, natural real-world motion with smooth temporal continuity.',
    high: 'Use expressive, dynamic natural motion while maintaining frame-to-frame coherence.',
  };
  parts.push(strengthInstructions[config.motionStrength]);

  const styleInstructions: Record<PhotoToVideoConfig['motionStyle'], string> = {
    natural: 'Maintain realistic documentary physics and natural micro-movements.',
    gentle: 'Use soft, calm breathing and atmospheric micro-motion.',
    cinematic: 'Apply deliberate cinematic pacing with stable exposure and depth.',
    static_background:
      'Keep the background completely static and locked in place; animate only the primary foreground subject subtly.',
  };
  parts.push(styleInstructions[config.motionStyle]);

  const cameraInstructions: Record<PhotoToVideoConfig['cameraMovement'], string> = {
    off: 'Keep the camera completely locked on a tripod with zero pan, tilt, or zoom.',
    subtle_pan: 'Apply a very slow, smooth horizontal pan.',
    zoom_in: 'Apply a slow, gentle optical push-in toward the focal subject.',
    zoom_out: 'Apply a slow, gentle optical pull-out revealing the surrounding frame.',
  };
  parts.push(cameraInstructions[config.cameraMovement]);

  if (config.preserveIdentity) {
    parts.push(
      'Strictly preserve the subject face, facial identity, expression, hairstyle, skin tone, clothing details, and body proportions without morphing or distortion.'
    );
  }

  if (config.preserveBackground) {
    parts.push(
      'Preserve all existing objects, architecture, horizon lines, lighting direction, and color palette from the original photograph without adding new objects or changing scenes.'
    );
  }

  if (!config.includeAudio) {
    parts.push('Generate clean visual motion without distracting artificial sound effects.');
  }

  if (config.negativePrompt.trim()) {
    parts.push(`Strictly avoid: ${config.negativePrompt.trim()}.`);
  }

  return parts.join(' ');
}

function classifyGeminiError(err: unknown): ProviderExecutionError {
  if (err instanceof ProviderExecutionError) return err;
  const msg = err instanceof Error ? err.message : String(err);
  const lower = msg.toLowerCase();

  if (lower.includes('abort') || lower.includes('timeout')) {
    return new ProviderExecutionError(
      'GEMINI_TIMEOUT',
      'Gemini Omni video generation timed out before completion.',
      true,
      'Try a shorter duration (5s) or 720p resolution, or increase Request Timeout in Settings.'
    );
  }
  if (lower.includes('403') || lower.includes('permission_denied') || lower.includes('api_key_invalid') || lower.includes('400')) {
    return new ProviderExecutionError(
      'GEMINI_AUTH_ERROR',
      `Gemini API authentication or request configuration rejected: ${msg}`,
      false,
      'Verify GEMINI_API_KEY in AI Studio Settings > Secrets and ensure a paid billing tier is attached.'
    );
  }
  if (lower.includes('429') || lower.includes('resource_exhausted') || lower.includes('quota')) {
    return new ProviderExecutionError(
      'GEMINI_QUOTA_EXCEEDED',
      `Gemini Omni 1.2 Flash requires a paid API key or exceeded quota: ${msg}`,
      true,
      'Select a billing-enabled Gemini API key in Settings > Secrets to use gemini-omni-1.2-flash.'
    );
  }
  if (lower.includes('404') || lower.includes('not_found')) {
    return new ProviderExecutionError(
      'GEMINI_MODEL_UNAVAILABLE',
      `Model ${GEMINI_OMNI_MODEL} was not found on v1beta for this API key: ${msg}`,
      false,
      'Confirm gemini-omni-1.2-flash access on v1beta in AI Studio.'
    );
  }
  return new ProviderExecutionError(
    'GEMINI_UPSTREAM_ERROR',
    `Gemini Omni video generation failed: ${msg}`,
    true
  );
}

export class GeminiOmniProvider implements PhotoToVideoProvider {
  public readonly id = 'gemini-omni';
  private readonly config: ServerConfig;

  constructor(config: ServerConfig) {
    this.config = config;
  }

  private createClient(timeoutMs: number): GoogleGenAI {
    return new GoogleGenAI({
      apiKey: this.config.geminiApiKey,
      apiVersion: 'v1beta',
      httpOptions: {
        timeout: timeoutMs,
        headers: { 'User-Agent': 'aistudio-build' },
      },
    });
  }

  async run(input: PhotoToVideoExecutionInput): Promise<{ warnings: string[] }> {
    if (isPlaceholderSecret(this.config.geminiApiKey)) {
      throw new ProviderExecutionError(
        'MISSING_GEMINI_API_KEY',
        'GEMINI_API_KEY is not configured on the server.',
        false,
        'Configure GEMINI_API_KEY (paid tier required for gemini-omni-1.2-flash) in Settings > Secrets.'
      );
    }

    const warnings: string[] = [];
    const { imagePath, imageProbe, config, outputPath, privacyOptOut, timeoutMs, signal, onProgress } = input;

    if (signal.aborted) {
      throw new ProviderExecutionError('JOB_CANCELLED', 'Job was cancelled before execution.', false);
    }

    onProgress(15, 'Preparing source image & preservation directives');
    const imageBytes = await fs.readFile(imagePath);
    const base64Image = imageBytes.toString('base64');

    const resolvedAspectRatio: '16:9' | '9:16' =
      config.aspectRatio === 'original' ? imageProbe.resolvedVideoAspectRatio : config.aspectRatio;

    if (config.aspectRatio === 'original' && imageProbe.aspectRatio !== resolvedAspectRatio) {
      warnings.push(
        `Original image aspect (${imageProbe.aspectRatio}) mapped to ${resolvedAspectRatio} for Gemini Omni 1.2 Flash output.`
      );
    }

    const promptText = buildPreservationMotionPrompt(config, imageProbe);
    const mediaBetaAi = this.createClient(timeoutMs);

    onProgress(35, 'Generating video via Gemini Omni 1.2 Flash (Interactions API v1beta)');

    try {
      const interaction = await mediaBetaAi.interactions.create(
        {
          model: GEMINI_OMNI_MODEL,
          input: [
            {
              type: 'image',
              mime_type: imageProbe.mimeType,
              data: base64Image,
            },
            {
              type: 'text',
              text: promptText,
            },
          ],
          background: false,
          store: !privacyOptOut,
          stream: false,
          response_format: {
            type: 'video',
            aspect_ratio: resolvedAspectRatio,
            duration: config.duration,
            resolution: config.resolution,
          } as Record<string, unknown>,
        } as unknown as Parameters<typeof mediaBetaAi.interactions.create>[0],
        { timeout: timeoutMs, signal }
      );

      if (signal.aborted) {
        throw new ProviderExecutionError('JOB_CANCELLED', 'Job cancelled by user.', false);
      }

      onProgress(82, 'Extracting generated video payload');

      const typedInteraction = interaction as unknown as {
        status?: string;
        output_video?: { data?: string; uri?: string; mime_type?: string };
      };
      const videoPart = typedInteraction.output_video;

      let videoBuffer: Buffer;
      if (videoPart?.data) {
        videoBuffer = Buffer.from(videoPart.data, 'base64');
      } else if (videoPart?.uri) {
        const parsedUri = validateTrustedUpstreamUrl(videoPart.uri, ['generativelanguage.googleapis.com']);
        const upstream = await fetch(parsedUri, {
          headers: { 'x-goog-api-key': this.config.geminiApiKey },
          signal,
        });
        if (!upstream.ok) {
          throw new ProviderExecutionError(
            'GEMINI_VIDEO_DOWNLOAD_FAILED',
            `Failed to download video from Gemini URI (HTTP ${upstream.status}).`,
            true
          );
        }
        videoBuffer = Buffer.from(await upstream.arrayBuffer());
      } else {
        throw new ProviderExecutionError(
          'GEMINI_EMPTY_VIDEO',
          `Gemini Omni returned no video output (status: ${typedInteraction.status ?? 'unknown'}).`,
          true
        );
      }

      await fs.writeFile(outputPath, videoBuffer);
      onProgress(95, 'Finalizing output media');
      return { warnings };
    } catch (err) {
      throw classifyGeminiError(err);
    }
  }

  async diagnose(): Promise<ProviderDiagnosticItem> {
    const start = Date.now();
    const checkedAt = new Date().toISOString();

    if (isPlaceholderSecret(this.config.geminiApiKey)) {
      return {
        id: 'gemini-omni',
        name: 'Gemini Omni 1.2 Flash (Interactions API)',
        category: 'photo_to_video',
        status: 'missing',
        configuredEnvVars: [],
        missingEnvVars: ['GEMINI_API_KEY'],
        modelId: GEMINI_OMNI_MODEL,
        checkedAt,
        latencyMs: Date.now() - start,
        message: 'GEMINI_API_KEY is missing or still set to a placeholder value.',
        details: 'Set GEMINI_API_KEY (paid tier required for gemini-omni-1.2-flash) in Secrets.',
      };
    }

    try {
      const res = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_OMNI_MODEL}`,
        {
          method: 'GET',
          headers: {
            'x-goog-api-key': this.config.geminiApiKey,
            'User-Agent': 'aistudio-build',
          },
          signal: AbortSignal.timeout(8000),
        }
      );

      const latencyMs = Date.now() - start;

      if (res.ok) {
        return {
          id: 'gemini-omni',
          name: 'Gemini Omni 1.2 Flash (Interactions API)',
          category: 'photo_to_video',
          status: 'configured',
          configuredEnvVars: ['GEMINI_API_KEY'],
          missingEnvVars: [],
          modelId: GEMINI_OMNI_MODEL,
          checkedAt,
          latencyMs,
          message: `Authenticated against v1beta and verified ${GEMINI_OMNI_MODEL} model metadata (no paid generation triggered).`,
        };
      }

      const bodyText = await res.text().catch(() => '');
      if (res.status === 404) {
        return {
          id: 'gemini-omni',
          name: 'Gemini Omni 1.2 Flash (Interactions API)',
          category: 'photo_to_video',
          status: 'unavailable',
          configuredEnvVars: ['GEMINI_API_KEY'],
          missingEnvVars: [],
          modelId: GEMINI_OMNI_MODEL,
          checkedAt,
          latencyMs,
          message: `GEMINI_API_KEY is present, but ${GEMINI_OMNI_MODEL} returned HTTP 404 on v1beta models metadata.`,
          details: bodyText.slice(0, 220),
        };
      }

      return {
        id: 'gemini-omni',
        name: 'Gemini Omni 1.2 Flash (Interactions API)',
        category: 'photo_to_video',
        status: 'failed',
        configuredEnvVars: ['GEMINI_API_KEY'],
        missingEnvVars: [],
        modelId: GEMINI_OMNI_MODEL,
        checkedAt,
        latencyMs,
        message: `Gemini API authentication check failed with HTTP ${res.status}.`,
        details: bodyText.slice(0, 220),
      };
    } catch (err) {
      return {
        id: 'gemini-omni',
        name: 'Gemini Omni 1.2 Flash (Interactions API)',
        category: 'photo_to_video',
        status: 'failed',
        configuredEnvVars: ['GEMINI_API_KEY'],
        missingEnvVars: [],
        modelId: GEMINI_OMNI_MODEL,
        checkedAt,
        latencyMs: Date.now() - start,
        message: `Network error checking Gemini API: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }
}
