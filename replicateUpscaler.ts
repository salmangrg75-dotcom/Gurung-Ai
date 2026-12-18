import fs from 'node:fs/promises';
import path from 'node:path';
import Replicate from 'replicate';
import type { ServerConfig } from '../config.ts';
import { isPlaceholderSecret } from '../config.ts';
import type { ProviderDiagnosticItem, VideoProviderId } from '../../src/shared/types.ts';
import { postProcessEnhancedVideo } from '../utils/ffmpeg.ts';
import { validateTrustedUpstreamUrl } from '../utils/fileSecurity.ts';
import {
  ProviderExecutionError,
  type VideoEnhancerExecutionInput,
  type VideoEnhancerProvider,
} from './types.ts';

const REPLICATE_ALLOWED_DELIVERY_HOSTS = [
  'replicate.delivery',
  'pbxt.replicate.delivery',
  'api.replicate.com',
];

const MODEL_MAP: Record<VideoProviderId, { owner: string; name: string; full: string }> = {
  'replicate-topaz': {
    owner: 'topazlabs',
    name: 'video-upscale',
    full: 'topazlabs/video-upscale',
  },
  'replicate-esrgan': {
    owner: 'lucataco',
    name: 'real-esrgan-video',
    full: 'lucataco/real-esrgan-video',
  },
};

function extractOutputUrl(output: unknown): string | null {
  if (typeof output === 'string') return output;
  if (Array.isArray(output) && output.length > 0) {
    const first = output[0];
    if (typeof first === 'string') return first;
  }
  if (output && typeof output === 'object') {
    const rec = output as Record<string, unknown>;
    if (typeof rec.url === 'string') return rec.url;
    if (typeof rec.video === 'string') return rec.video;
    if (typeof rec.output === 'string') return rec.output;
  }
  return null;
}

export class ReplicateVideoEnhancerProvider implements VideoEnhancerProvider {
  public readonly id: VideoProviderId;
  private readonly config: ServerConfig;

  constructor(id: VideoProviderId, config: ServerConfig) {
    this.id = id;
    this.config = config;
  }

  async run(input: VideoEnhancerExecutionInput): Promise<{ warnings: string[] }> {
    if (isPlaceholderSecret(this.config.replicateApiToken)) {
      throw new ProviderExecutionError(
        'MISSING_REPLICATE_API_TOKEN',
        'REPLICATE_API_TOKEN is not configured on the server.',
        false,
        'Add REPLICATE_API_TOKEN in AI Studio Settings > Secrets to enable AI video upscaling.'
      );
    }

    const { videoPath, videoProbe, config, outputPath, tempWorkDir, timeoutMs, signal, onProgress } =
      input;
    const warnings: string[] = [];
    const modelMeta = MODEL_MAP[this.id];
    const replicate = new Replicate({ auth: this.config.replicateApiToken });

    if (signal.aborted) {
      throw new ProviderExecutionError('JOB_CANCELLED', 'Job cancelled before upload.', false);
    }

    onProgress(15, `Uploading source video to Replicate Files API (${modelMeta.full})`);
    const fileBuffer = await fs.readFile(videoPath);
    const mimeType =
      videoProbe.originalName.toLowerCase().endsWith('.mov') ? 'video/quicktime' : 'video/mp4';

    let uploadedFileUrl: string;
    try {
      const uploaded = await replicate.files.create(fileBuffer, {
        contentType: mimeType,
        filename: path.basename(videoProbe.originalName || 'source.mp4'),
      });
      uploadedFileUrl = uploaded.urls.get;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new ProviderExecutionError(
        'REPLICATE_FILE_UPLOAD_FAILED',
        `Failed to upload video to Replicate Files API: ${msg}`,
        true,
        'Check REPLICATE_API_TOKEN permissions and ensure file size is <= 100 MiB.'
      );
    }

    if (signal.aborted) {
      throw new ProviderExecutionError('JOB_CANCELLED', 'Job cancelled by user.', false);
    }

    onProgress(30, `Submitting prediction to ${modelMeta.full}`);

    let predictionInput: Record<string, unknown>;
    let predictionModelArg: { model?: string; version?: string };

    if (this.id === 'replicate-topaz') {
      const clampedFps = Math.max(
        15,
        Math.min(60, Math.round(videoProbe.fps || 30))
      );
      predictionInput = {
        video: uploadedFileUrl,
        target_resolution: config.targetResolution,
        ...(config.preserveOriginalFps ? { target_fps: clampedFps } : {}),
      };
      predictionModelArg = { model: modelMeta.full };
    } else {
      const modelInfo = await replicate.models.get(modelMeta.owner, modelMeta.name);
      const latestVersion = modelInfo.latest_version?.id;
      if (!latestVersion) {
        throw new ProviderExecutionError(
          'REPLICATE_MODEL_VERSION_MISSING',
          `Could not resolve latest version for ${modelMeta.full}.`,
          false
        );
      }
      const scale = config.targetResolution === '4k' && videoProbe.height < 1080 ? 4 : 2;
      predictionInput = {
        video_path: uploadedFileUrl,
        scale,
      };
      predictionModelArg = { version: latestVersion };
    }

    let prediction = await replicate.predictions.create({
      ...predictionModelArg,
      input: predictionInput,
    } as Parameters<typeof replicate.predictions.create>[0]);

    const deadline = Date.now() + timeoutMs;
    let pollProgress = 38;

    while (
      prediction.status === 'starting' ||
      prediction.status === 'processing'
    ) {
      if (signal.aborted) {
        await replicate.predictions.cancel(prediction.id).catch(() => undefined);
        throw new ProviderExecutionError('JOB_CANCELLED', 'Job cancelled by user.', false);
      }
      if (Date.now() > deadline) {
        await replicate.predictions.cancel(prediction.id).catch(() => undefined);
        throw new ProviderExecutionError(
          'REPLICATE_TIMEOUT',
          'Replicate video upscaling prediction timed out.',
          true
        );
      }

      await new Promise((r) => setTimeout(r, 4000));
      prediction = await replicate.predictions.get(prediction.id);
      pollProgress = Math.min(78, pollProgress + 4);
      onProgress(pollProgress, `AI upscaling in progress (${prediction.status})`);
    }

    if (prediction.status !== 'succeeded') {
      throw new ProviderExecutionError(
        'REPLICATE_PREDICTION_FAILED',
        `Replicate prediction ended with status "${prediction.status}": ${prediction.error ? String(prediction.error) : 'No error detail returned.'}`,
        prediction.status === 'failed'
      );
    }

    const outputUrl = extractOutputUrl(prediction.output);
    if (!outputUrl) {
      throw new ProviderExecutionError(
        'REPLICATE_EMPTY_OUTPUT',
        'Replicate prediction succeeded but returned no downloadable video URL.',
        false
      );
    }

    onProgress(82, 'Downloading upscaled video from Replicate delivery');
    const trustedUrl = validateTrustedUpstreamUrl(outputUrl, REPLICATE_ALLOWED_DELIVERY_HOSTS);
    const dlRes = await fetch(trustedUrl, { signal });
    if (!dlRes.ok) {
      throw new ProviderExecutionError(
        'REPLICATE_DOWNLOAD_FAILED',
        `Failed to download upscaled output (HTTP ${dlRes.status}).`,
        true
      );
    }

    const rawUpscaledPath = path.join(tempWorkDir, `raw-upscaled-${Date.now()}.mp4`);
    await fs.writeFile(rawUpscaledPath, Buffer.from(await dlRes.arrayBuffer()));

    onProgress(90, 'Preserving audio, FPS, color metadata & applying FFmpeg filters');
    try {
      await postProcessEnhancedVideo({
        upscaledVideoPath: rawUpscaledPath,
        originalSourcePath: videoPath,
        outputPath,
        sourceProbe: videoProbe,
        preserveOriginalFps: config.preserveOriginalFps,
        preserveAudio: config.preserveAudio,
        preserveColor: config.preserveColor,
        noiseReduction: config.noiseReduction,
        sharpening: config.sharpening,
        detailEnhancement: config.detailEnhancement,
      });
    } finally {
      await fs.rm(rawUpscaledPath, { force: true }).catch(() => undefined);
    }

    onProgress(98, 'Verifying output container & stream integrity');
    return { warnings };
  }

  async diagnose(): Promise<ProviderDiagnosticItem> {
    const start = Date.now();
    const checkedAt = new Date().toISOString();
    const modelMeta = MODEL_MAP[this.id];

    if (isPlaceholderSecret(this.config.replicateApiToken)) {
      return {
        id: this.id,
        name:
          this.id === 'replicate-topaz'
            ? 'Replicate Topaz Video Upscale'
            : 'Replicate Real-ESRGAN Video',
        category: 'video_enhancer',
        status: 'missing',
        configuredEnvVars: [],
        missingEnvVars: ['REPLICATE_API_TOKEN'],
        modelId: modelMeta.full,
        checkedAt,
        latencyMs: Date.now() - start,
        message: 'REPLICATE_API_TOKEN is missing on the server.',
        details: 'Configure REPLICATE_API_TOKEN in Settings > Secrets for real AI video upscaling.',
      };
    }

    try {
      const headers = {
        Authorization: `Bearer ${this.config.replicateApiToken}`,
      };
      const [accountRes, modelRes] = await Promise.all([
        fetch('https://api.replicate.com/v1/account', {
          headers,
          signal: AbortSignal.timeout(8000),
        }),
        fetch(`https://api.replicate.com/v1/models/${modelMeta.owner}/${modelMeta.name}`, {
          headers,
          signal: AbortSignal.timeout(8000),
        }),
      ]);

      const latencyMs = Date.now() - start;

      if (!accountRes.ok) {
        return {
          id: this.id,
          name:
            this.id === 'replicate-topaz'
              ? 'Replicate Topaz Video Upscale'
              : 'Replicate Real-ESRGAN Video',
          category: 'video_enhancer',
          status: 'failed',
          configuredEnvVars: ['REPLICATE_API_TOKEN'],
          missingEnvVars: [],
          modelId: modelMeta.full,
          checkedAt,
          latencyMs,
          message: `Replicate authentication check failed (HTTP ${accountRes.status}).`,
        };
      }

      if (!modelRes.ok) {
        return {
          id: this.id,
          name:
            this.id === 'replicate-topaz'
              ? 'Replicate Topaz Video Upscale'
              : 'Replicate Real-ESRGAN Video',
          category: 'video_enhancer',
          status: 'unavailable',
          configuredEnvVars: ['REPLICATE_API_TOKEN'],
          missingEnvVars: [],
          modelId: modelMeta.full,
          checkedAt,
          latencyMs,
          message: `Authenticated with Replicate, but model ${modelMeta.full} returned HTTP ${modelRes.status}.`,
        };
      }

      return {
        id: this.id,
        name:
          this.id === 'replicate-topaz'
            ? 'Replicate Topaz Video Upscale'
            : 'Replicate Real-ESRGAN Video',
        category: 'video_enhancer',
        status: 'configured',
        configuredEnvVars: ['REPLICATE_API_TOKEN'],
        missingEnvVars: [],
        modelId: modelMeta.full,
        checkedAt,
        latencyMs,
        message: `Authenticated with Replicate and verified ${modelMeta.full} availability (no paid prediction triggered).`,
      };
    } catch (err) {
      return {
        id: this.id,
        name:
          this.id === 'replicate-topaz'
            ? 'Replicate Topaz Video Upscale'
            : 'Replicate Real-ESRGAN Video',
        category: 'video_enhancer',
        status: 'failed',
        configuredEnvVars: ['REPLICATE_API_TOKEN'],
        missingEnvVars: [],
        modelId: modelMeta.full,
        checkedAt,
        latencyMs: Date.now() - start,
        message: `Network error checking Replicate API: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }
}
