import express from 'express';
import { execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';
import { validateNumericBound } from './src/lib/mkbMath.ts';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = 3000;

app.use(express.json({ limit: '1mb' }));

const MKB_BIN = path.join(__dirname, 'core', 'target', 'release', 'mkb_core');
const NEURAL_BIN = path.join(__dirname, 'core', 'target', 'release', 'neural_lab');
const LM_BIN = path.join(__dirname, 'core', 'target', 'release', 'mkb_lm');
const LM_CKPT = path.join(__dirname, 'data', 'checkpoints', 'hybrid_mkb_lm.bin');
const LM_TRAIN_LOG = path.join(__dirname, 'data', 'lm_train_r2.json');
const DATA_PATH = path.join(__dirname, 'data', 'lab_results.json');
const DOCS_ALLOWLIST: Record<string, string> = {
  blueprint: path.join(__dirname, 'docs', 'RESEARCH_BLUEPRINT.md'),
  protocol: path.join(__dirname, 'docs', 'BENCHMARK_PROTOCOL.md'),
  progress: path.join(__dirname, 'docs', 'PROGRESS_LOG.md'),
  roadmap: path.join(__dirname, 'docs', 'ROADMAP_FLUENCY.md'),
};

// Return persisted real Rust benchmark & ablation results
app.get('/api/lab/latest', (_req, res) => {
  try {
    if (!fs.existsSync(DATA_PATH)) {
      res.status(404).json({ error: 'Belum ada hasil benchmark di data/lab_results.json.' });
      return;
    }
    const raw = fs.readFileSync(DATA_PATH, 'utf-8');
    res.json(JSON.parse(raw));
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca hasil lab.' });
  }
});

// Return allowlisted anchor research docs
app.get('/api/lab/docs', (_req, res) => {
  try {
    const out: Record<string, string> = {};
    for (const [key, filePath] of Object.entries(DOCS_ALLOWLIST)) {
      out[key] = fs.existsSync(filePath) ? fs.readFileSync(filePath, 'utf-8') : '';
    }
    res.json(out);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca dokumen riset.' });
  }
});

// Return trained local Hybrid+MKB LM checkpoint status & training history
app.get('/api/lab/lm-status', async (_req, res) => {
  if (!fs.existsSync(LM_BIN) || !fs.existsSync(LM_CKPT)) {
    res.json({ exists: false });
    return;
  }
  try {
    const { stdout } = await execFileAsync(LM_BIN, ['--mode', 'status', '--ckpt', LM_CKPT], {
      timeout: 5000,
    });
    const status = JSON.parse(stdout);
    const trainLog = fs.existsSync(LM_TRAIN_LOG) ? JSON.parse(fs.readFileSync(LM_TRAIN_LOG, 'utf-8')) : null;
    res.json({ ...status, history: trainLog?.history ?? [] });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca checkpoint.' });
  }
});

// Live autoregressive chat inference using the real trained Rust Hybrid+MKB checkpoint
app.post('/api/lab/chat', async (req, res) => {
  if (!fs.existsSync(LM_BIN) || !fs.existsSync(LM_CKPT)) {
    res.status(503).json({ error: 'Checkpoint Rust hybrid_mkb_lm.bin belum tersedia.' });
    return;
  }
  const rawMessages = Array.isArray(req.body?.messages) ? req.body.messages : [];
  const cleanTurns = rawMessages
    .slice(-6)
    .map((m: unknown) => {
      const obj = m as { role?: unknown; text?: unknown };
      const role = obj?.role === 'bot' ? 'bot' : 'usr';
      const text = String(obj?.text ?? '').replace(/[<>]/g, '').trim().slice(0, 200);
      return { role, text };
    })
    .filter((m: { text: string }) => m.text.length > 0);

  if (cleanTurns.length === 0) {
    res.status(400).json({ error: 'Pesan tidak boleh kosong.' });
    return;
  }

  const prompt = cleanTurns.map((t: { role: string; text: string }) => `<${t.role}> ${t.text}`).join(' ') + ' <bot>';
  const tempNum = Number(req.body?.temp);
  const temp = Number.isFinite(tempNum) ? Math.max(0, Math.min(1.5, tempNum)) : 0.25;
  const topK = validateNumericBound(req.body?.topK, 1, 15, 5);
  const maxTokens = validateNumericBound(req.body?.maxTokens, 8, 64, 40);
  const seed = validateNumericBound(req.body?.seed, 1, 999999, Math.floor(Math.random() * 100000) + 1);

  try {
    const { stdout } = await execFileAsync(
      LM_BIN,
      [
        '--mode', 'chat',
        '--ckpt', LM_CKPT,
        '--prompt', prompt,
        '--temp', temp.toFixed(2),
        '--top-k', String(topK),
        '--max-tokens', String(maxTokens),
        '--seed', String(seed),
      ],
      { timeout: 10000, maxBuffer: 2 * 1024 * 1024 }
    );
    res.json(JSON.parse(stdout));
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Inferensi mkb_lm gagal.' });
  }
});

// Execute compiled Rust MKB SIMD core live with validated parameters
app.post('/api/lab/run-mkb', async (req, res) => {
  if (!fs.existsSync(MKB_BIN)) {
    res.status(503).json({ error: 'Binary Rust mkb_core belum dikompilasi.' });
    return;
  }
  const rawDim = validateNumericBound(req.body?.dim, 256, 4096, 2048);
  const dim = Math.max(256, Math.round(rawDim / 64) * 64);
  const seed = validateNumericBound(req.body?.seed, 1, 999999, 42);
  const trials = validateNumericBound(req.body?.trials, 10, 120, 40);
  const vocab = validateNumericBound(req.body?.vocab, 16, 256, 128);

  try {
    const { stdout } = await execFileAsync(
      MKB_BIN,
      ['--dim', String(dim), '--seed', String(seed), '--trials', String(trials), '--vocab', String(vocab)],
      { timeout: 20000, maxBuffer: 4 * 1024 * 1024 }
    );
    const parsed = JSON.parse(stdout);
    res.json(parsed);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Eksekusi mkb_core gagal.' });
  }
});

// Execute compiled Rust Neural Ablation engine live with validated parameters
app.post('/api/lab/run-ablation', async (req, res) => {
  if (!fs.existsSync(NEURAL_BIN)) {
    res.status(503).json({ error: 'Binary Rust neural_lab belum dikompilasi.' });
    return;
  }
  const taskInput = String(req.body?.task ?? 'mqar');
  const task = ['mqar', 'parity', 'lm'].includes(taskInput) ? taskInput : 'mqar';
  const initInput = String(req.body?.initMode ?? 'refined');
  const initMode = initInput === 'naive' ? 'naive' : 'refined';
  const steps = validateNumericBound(req.body?.steps, 40, 450, 220);
  const seed = validateNumericBound(req.body?.seed, 1, 999999, 42);
  const dModel = validateNumericBound(req.body?.dModel, 12, 28, 20);

  try {
    const { stdout } = await execFileAsync(
      NEURAL_BIN,
      ['--task', task, '--steps', String(steps), '--seed', String(seed), '--dim', String(dModel), '--init', initMode],
      { timeout: 45000, maxBuffer: 4 * 1024 * 1024 }
    );
    const parsed = JSON.parse(stdout);
    res.json(parsed);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Eksekusi neural_lab gagal.' });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`MKB Research Lab running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
