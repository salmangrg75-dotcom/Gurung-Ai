import 'dotenv/config';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { loadServerConfig, type ServerConfig } from './server/config.ts';
import { logInfo } from './server/logger.ts';
import { createApiRouter } from './server/routes/api.ts';
import { DiagnosticsService } from './server/services/diagnostics.ts';
import { JobManager } from './server/services/jobManager.ts';
import { TempStorageManager } from './server/utils/tempStorage.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export async function createServerApp(overrideConfig?: Partial<ServerConfig>) {
  const config: ServerConfig = { ...loadServerConfig(), ...overrideConfig };
  const storage = new TempStorageManager(config);
  await storage.init();

  const jobManager = new JobManager(config, storage);
  const diagnostics = new DiagnosticsService(config, storage);

  const app = express();
  app.set('trust proxy', 1);
  app.disable('x-powered-by');
  app.use(express.json({ limit: '1mb' }));

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  app.use('/api', createApiRouter(config, storage, jobManager, diagnostics));

  return { app, config, storage, jobManager, diagnostics };
}

async function startServer() {
  const { app, config } = await createServerApp();

  if (config.nodeEnv !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(config.port, '0.0.0.0', () => {
    logInfo('Server', `GURUNG AI listening on http://0.0.0.0:${config.port} (${config.nodeEnv})`);
  });
}

const isEntrypoint = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isEntrypoint) {
  startServer().catch((err) => {
    console.error('Fatal server startup error:', err);
    process.exit(1);
  });
}
