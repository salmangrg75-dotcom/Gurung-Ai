import type {
  ImageProbeInfo,
  PhotoToVideoConfig,
  ProviderDiagnosticItem,
  VideoEnhancerConfig,
  VideoProbeInfo,
} from '../../src/shared/types.ts';

export class ProviderExecutionError extends Error {
  public readonly code: string;
  public readonly retryable: boolean;
  public readonly hint?: string;

  constructor(code: string, message: string, retryable = false, hint?: string) {
    super(message);
    this.name = 'ProviderExecutionError';
    this.code = code;
    this.retryable = retryable;
    this.hint = hint;
  }
}

export interface PhotoToVideoExecutionInput {
  imagePath: string;
  imageProbe: ImageProbeInfo;
  config: PhotoToVideoConfig;
  outputPath: string;
  privacyOptOut: boolean;
  timeoutMs: number;
  signal: AbortSignal;
  onProgress: (progress: number, stageLabel: string) => void;
}

export interface VideoEnhancerExecutionInput {
  videoPath: string;
  videoProbe: VideoProbeInfo;
  config: VideoEnhancerConfig;
  outputPath: string;
  tempWorkDir: string;
  timeoutMs: number;
  signal: AbortSignal;
  onProgress: (progress: number, stageLabel: string) => void;
}

export interface PhotoToVideoProvider {
  id: string;
  run(input: PhotoToVideoExecutionInput): Promise<{ warnings: string[] }>;
  diagnose(): Promise<ProviderDiagnosticItem>;
}

export interface VideoEnhancerProvider {
  id: string;
  run(input: VideoEnhancerExecutionInput): Promise<{ warnings: string[] }>;
  diagnose(): Promise<ProviderDiagnosticItem>;
}
