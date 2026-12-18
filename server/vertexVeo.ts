import fs from 'node:fs/promises';
import { GoogleAuth } from 'google-auth-library';
import type { ServerConfig } from '../config.ts';
import { isDiscontinuedGeminiVeoModel, isPlaceholderSecret } from '../config.ts';
import type { ProviderDiagnosticItem } from '../../src/shared/types.ts';
import { buildPreservationMotionPrompt } from './geminiOmni.ts';
import {
  ProviderExecutionError,
  type PhotoToVideoExecutionInput,
  type PhotoToVideoProvider,
} from './types.ts';

export class VertexVeoEnterpriseProvider implements PhotoToVideoProvider {
  public readonly id = 'vertex-veo-enterprise';
  private readonly config: ServerConfig;

  constructor(config: ServerConfig) {
    this.config = config;
  }

  private getMissingEnvVars(): string[] {
    const missing: string[] = [];
    if (isPlaceholderSecret(this.config.googleCloudProjectId)) {
      missing.push('GOOGLE_CLOUD_PROJECT_ID');
    }
    if (isPlaceholderSecret(this.config.googleApplicationCredentialsJson)) {
      missing.push('GOOGLE_APPLICATION_CREDENTIALS_JSON');
    }
    return missing;
  }

  private async getAccessToken(): Promise<string> {
    let credentials: Record<string, unknown>;
    try {
      credentials = JSON.parse(this.config.googleApplicationCredentialsJson) as Record<string, unknown>;
    } catch {
      throw new ProviderExecutionError(
        'VERTEX_INVALID_CREDENTIALS_JSON',
        'GOOGLE_APPLICATION_CREDENTIALS_JSON is not valid JSON.',
        false
      );
    }

    const auth = new GoogleAuth({
      credentials,
      scopes: ['https://www.googleapis.com/auth/cloud-platform'],
    });
    const client = await auth.getClient();
    const tokenResponse = await client.getAccessToken();
    const token = typeof tokenResponse === 'string' ? tokenResponse : tokenResponse?.token;
    if (!token) {
      throw new ProviderExecutionError(
        'VERTEX_TOKEN_FAILED',
        'Failed to acquire Google Cloud OAuth2 access token.',
        false
      );
    }
    return token;
  }

  async run(input: PhotoToVideoExecutionInput): Promise<{ warnings: string[] }> {
    const missing = this.getMissingEnvVars();
    if (missing.length > 0) {
      throw new ProviderExecutionError(
        'MISSING_VERTEX_CREDENTIALS',
        `Google Cloud Enterprise Veo is not configured. Missing: ${missing.join(', ')}.`,
        false,
        'Switch provider to Gemini Omni 1.2 Flash or configure Vertex AI Enterprise credentials on the server.'
      );
    }

    const modelId = this.config.veoModel || 'veo-3.1-generate-001';
    if (isDiscontinuedGeminiVeoModel(modelId)) {
      throw new ProviderExecutionError(
        'UNSUPPORTED_DISCONTINUED_MODEL',
        `Model "${modelId}" is a discontinued Gemini Developer API Veo model ID and is blocked.`,
        false,
        'Set VEO_MODEL to veo-3.1-generate-001 or veo-3.1-fast-generate-001.'
      );
    }

    const { imagePath, imageProbe, config, outputPath, timeoutMs, signal, onProgress } = input;
    const warnings: string[] = [];

    onProgress(15, 'Acquiring Google Cloud OAuth2 access token');
    const accessToken = await this.getAccessToken();

    const location = this.config.googleCloudLocation || 'us-central1';
    const projectId = this.config.googleCloudProjectId;
    const endpoint = `https://${location}-aiplatform.googleapis.com/v1/projects/${encodeURIComponent(
      projectId
    )}/locations/${encodeURIComponent(location)}/publishers/google/models/${encodeURIComponent(
      modelId
    )}:predictLongRunning`;

    const imageBuffer = await fs.readFile(imagePath);
    const resolvedAspectRatio: '16:9' | '9:16' =
      config.aspectRatio === 'original' ? imageProbe.resolvedVideoAspectRatio : config.aspectRatio;
    const durationSeconds = Number(config.duration.replace('s', '')) || 6;

    const payload = {
      instances: [
        {
          prompt: buildPreservationMotionPrompt(config, imageProbe),
          image: {
            bytesBase64Encoded: imageBuffer.toString('base64'),
            mimeType: imageProbe.mimeType,
          },
        },
      ],
      parameters: {
        sampleCount: 1,
        aspectRatio: resolvedAspectRatio,
        durationSeconds,
        resolution: config.resolution,
        generateAudio: config.includeAudio,
        ...(config.negativePrompt.trim() ? { negativePrompt: config.negativePrompt.trim() } : {}),
      },
    };

    onProgress(35, `Submitting long-running operation to Vertex AI (${modelId})`);

    const lroRes = await fetch(endpoint, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      signal,
    });

    if (!lroRes.ok) {
      const errText = await lroRes.text().catch(() => '');
      throw new ProviderExecutionError(
        'VERTEX_LRO_SUBMIT_FAILED',
        `Vertex AI Veo returned HTTP ${lroRes.status}: ${errText.slice(0, 300)}`,
        lroRes.status >= 500 || lroRes.status === 429
      );
    }

    const lroJson = (await lroRes.json()) as { name?: string };
    if (!lroJson.name) {
      throw new ProviderExecutionError(
        'VERTEX_MISSING_OPERATION_NAME',
        'Vertex AI did not return an operation name.',
        true
      );
    }

    const pollEndpoint = `https://${location}-aiplatform.googleapis.com/v1/projects/${encodeURIComponent(
      projectId
    )}/locations/${encodeURIComponent(location)}/publishers/google/models/${encodeURIComponent(
      modelId
    )}:fetchPredictOperation`;

    const deadline = Date.now() + timeoutMs;
    let pollProgress = 45;

    while (Date.now() < deadline) {
      if (signal.aborted) {
        throw new ProviderExecutionError('JOB_CANCELLED', 'Job cancelled by user.', false);
      }

      await new Promise((r) => setTimeout(r, 5000));
      pollProgress = Math.min(85, pollProgress + 5);
      onProgress(pollProgress, 'Polling Vertex AI Veo operation');

      const opRes = await fetch(pollEndpoint, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ operationName: lroJson.name }),
        signal,
      });

      if (!opRes.ok) {
        const errText = await opRes.text().catch(() => '');
        throw new ProviderExecutionError(
          'VERTEX_POLL_FAILED',
          `Vertex AI operation poll failed (HTTP ${opRes.status}): ${errText.slice(0, 250)}`,
          opRes.status >= 500
        );
      }

      const opData = (await opRes.json()) as {
        done?: boolean;
        error?: { message?: string; code?: number };
        response?: {
          videos?: Array<{ bytesBase64Encoded?: string; gcsUri?: string }>;
          predictions?: Array<{ bytesBase64Encoded?: string }>;
        };
      };

      if (opData.done) {
        if (opData.error) {
          throw new ProviderExecutionError(
            'VERTEX_OPERATION_ERROR',
            opData.error.message || 'Vertex AI Veo operation failed.',
            false
          );
        }

        const videoBase64 =
          opData.response?.videos?.[0]?.bytesBase64Encoded ||
          opData.response?.predictions?.[0]?.bytesBase64Encoded;

        if (!videoBase64) {
          throw new ProviderExecutionError(
            'VERTEX_EMPTY_OUTPUT',
            'Vertex AI Veo completed without inline video bytes (GCS output requires bucket download configuration).',
            false
          );
        }

        await fs.writeFile(outputPath, Buffer.from(videoBase64, 'base64'));
        onProgress(95, 'Finalizing Vertex AI Veo output');
        return { warnings };
      }
    }

    throw new ProviderExecutionError(
      'VERTEX_TIMEOUT',
      'Vertex AI Veo operation timed out before completion.',
      true
    );
  }

  async diagnose(): Promise<ProviderDiagnosticItem> {
    const start = Date.now();
    const checkedAt = new Date().toISOString();
    const modelId = this.config.veoModel || 'veo-3.1-generate-001';
    const configured: string[] = [];
    const missing = this.getMissingEnvVars();

    if (!isPlaceholderSecret(this.config.googleCloudProjectId)) {
      configured.push('GOOGLE_CLOUD_PROJECT_ID');
    }
    if (!isPlaceholderSecret(this.config.googleApplicationCredentialsJson)) {
      configured.push('GOOGLE_APPLICATION_CREDENTIALS_JSON');
    }
    if (this.config.veoModel) {
      configured.push('VEO_MODEL');
    }

    if (isDiscontinuedGeminiVeoModel(modelId)) {
      return {
        id: 'vertex-veo-enterprise',
        name: 'Google Cloud Vertex AI Veo 3.1 (Enterprise)',
        category: 'photo_to_video',
        status: 'unavailable',
        configuredEnvVars: configured,
        missingEnvVars: missing,
        modelId,
        checkedAt,
        latencyMs: Date.now() - start,
        message: `Configured VEO_MODEL "${modelId}" is a discontinued Gemini Developer API model and is blocked.`,
        details: 'Use veo-3.1-generate-001 or veo-3.1-fast-generate-001 on Vertex AI.',
      };
    }

    if (missing.length > 0) {
      return {
        id: 'vertex-veo-enterprise',
        name: 'Google Cloud Vertex AI Veo 3.1 (Enterprise)',
        category: 'photo_to_video',
        status: 'missing',
        configuredEnvVars: configured,
        missingEnvVars: missing,
        modelId,
        checkedAt,
        latencyMs: Date.now() - start,
        message: `Optional Enterprise Vertex AI adapter is not configured (missing: ${missing.join(', ')}).`,
        details: 'Primary Photo-to-Video uses Gemini Omni 1.2 Flash unless Vertex AI Enterprise credentials are provided.',
      };
    }

    try {
      await this.getAccessToken();
      return {
        id: 'vertex-veo-enterprise',
        name: 'Google Cloud Vertex AI Veo 3.1 (Enterprise)',
        category: 'photo_to_video',
        status: 'configured',
        configuredEnvVars: configured,
        missingEnvVars: [],
        modelId,
        checkedAt,
        latencyMs: Date.now() - start,
        message: `Verified Google Cloud OAuth2 service account token acquisition for ${this.config.googleCloudProjectId} (${this.config.googleCloudLocation}).`,
      };
    } catch (err) {
      return {
        id: 'vertex-veo-enterprise',
        name: 'Google Cloud Vertex AI Veo 3.1 (Enterprise)',
        category: 'photo_to_video',
        status: 'failed',
        configuredEnvVars: configured,
        missingEnvVars: [],
        modelId,
        checkedAt,
        latencyMs: Date.now() - start,
        message: `Vertex AI credential check failed: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }
}
