import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const DOCS_DIR = path.join(__dirname, 'docs');

export function createApp() {
  const app = express();

  app.use(
    express.static(DOCS_DIR, {
      extensions: ['html'],
      index: 'index.html',
    }),
  );

  app.use((req, res) => {
    if (req.method === 'GET' && !path.extname(req.path)) {
      return res.sendFile(path.join(DOCS_DIR, 'index.html'));
    }
    return res.status(404).send('Not Found');
  });

  return app;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === __filename;

if (isMain) {
  const port = Number(process.env.PORT) || 3000;
  const host = '0.0.0.0';
  const app = createApp();
  app.listen(port, host, () => {
    console.log(`vkcascade interactive book listening on http://${host}:${port}`);
  });
}
