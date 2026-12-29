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
const BPE_BIN = path.join(__dirname, 'core', 'target', 'release', 'mkb_bpe_lm');
const BPE_CKPT = path.join(__dirname, 'data', 'checkpoints', 'hybrid_mkb_bpe.bin');
const BPE_TRAIN_LOG = path.join(__dirname, 'data', 'bpe_train_combined.json');
const RQ_BIN = path.join(__dirname, 'core', 'target', 'release', 'red_queen_lm');
const RQ_CKPT = path.join(__dirname, 'data', 'checkpoints', 'red_queen_v3.bin');
const RQ_FACTS = path.join(__dirname, 'data', 'rq_mkb_v3.bin');
const RQ_LOG = path.join(__dirname, 'data', 'rq_v3_train_combined.json');
const RQ_EVAL = path.join(__dirname, 'data', 'rq_v3_eval_best.json');
const RQ_BENCH = path.join(__dirname, 'data', 'red_queen_bench_r4.json');
const RQ_TAU_H = '0.670';
const RQ_TAU_IDF = '0.550';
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

// Return Red Queen vs Transformer ablation & grounded zero-leakage evaluation JSON
app.get('/api/lab/red-queen-bench', (_req, res) => {
  try {
    const bench = fs.existsSync(RQ_BENCH) ? JSON.parse(fs.readFileSync(RQ_BENCH, 'utf-8')) : null;
    const evalBest = fs.existsSync(RQ_EVAL) ? JSON.parse(fs.readFileSync(RQ_EVAL, 'utf-8')) : null;
    res.json({ bench, evalBest });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca hasil benchmark Red Queen.' });
  }
});

// Return trained local Red Queen / Hybrid+MKB LM checkpoint status & training history
app.get('/api/lab/lm-status', async (req, res) => {
  const reqModel = String(req.query?.model ?? 'rq');
  const modelKey = reqModel === 'word' ? 'word' : reqModel === 'bpe' ? 'bpe' : 'rq';

  if (modelKey === 'rq' && fs.existsSync(RQ_BIN) && fs.existsSync(RQ_CKPT)) {
    try {
      const { stdout } = await execFileAsync(
        RQ_BIN,
        ['--mode', 'status', '--ckpt', RQ_CKPT, '--facts', RQ_FACTS],
        { timeout: 5000 }
      );
      const status = JSON.parse(stdout);
      const logData = fs.existsSync(RQ_LOG) ? JSON.parse(fs.readFileSync(RQ_LOG, 'utf-8')) : null;
      const evalData = fs.existsSync(RQ_EVAL) ? JSON.parse(fs.readFileSync(RQ_EVAL, 'utf-8')) : null;
      res.json({
        exists: true,
        modelId: 'rq',
        tokenizer: 'byte-bpe-digits',
        vocab: status.vocab,
        dModel: status.dModel,
        nLayers: status.nLayers,
        nHeads: status.nHeads,
        mkbDim: status.mkbDim,
        decodeStateBytes: status.decodeStateBytes,
        mkbFacts: status.mkbFacts,
        mkbIndexBytes: status.mkbIndexBytes,
        params: status.params,
        ckptBytes: status.ckptBytes,
        q4EstBytes: status.q4EstBytes,
        totalSteps: status.totalSteps,
        totalTokensSeen: status.totalTokensSeen,
        trainLoss: status.trainLoss,
        valLoss: status.bestValLoss,
        valPpl: status.bestValPpl,
        bestValLoss: status.bestValLoss,
        bestValPpl: status.bestValPpl,
        trainTokPerSec: status.trainTokPerSec,
        mkbBalance: status.mkbBalance,
        tauHamming: Number(RQ_TAU_H),
        tauIdf: Number(RQ_TAU_IDF),
        evalSummary: evalData,
        history: logData?.history ?? [],
        rqAvailable: true,
        bpeAvailable: fs.existsSync(BPE_BIN) && fs.existsSync(BPE_CKPT),
        wordAvailable: fs.existsSync(LM_BIN) && fs.existsSync(LM_CKPT),
      });
      return;
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca checkpoint Red Queen.' });
      return;
    }
  }

  if (modelKey === 'bpe' && fs.existsSync(BPE_BIN) && fs.existsSync(BPE_CKPT)) {
    try {
      const { stdout } = await execFileAsync(BPE_BIN, ['--mode', 'status', '--ckpt', BPE_CKPT], {
        timeout: 5000,
      });
      const status = JSON.parse(stdout);
      const logData = fs.existsSync(BPE_TRAIN_LOG) ? JSON.parse(fs.readFileSync(BPE_TRAIN_LOG, 'utf-8')) : null;
      res.json({
        exists: true,
        modelId: 'bpe',
        tokenizer: 'byte-bpe',
        vocab: status.vocabSize,
        dModel: status.dModel,
        nLayers: status.nLayers,
        nHeads: status.nHeads,
        mkbDim: status.mkbDim,
        seqLen: status.seqLen,
        params: status.params,
        ckptBytes: status.ckptBytes,
        q4EstBytes: status.estInt4Bytes,
        totalSteps: status.totalSteps,
        totalTokensSeen: status.totalTokensSeen,
        trainLoss: status.trainLoss,
        valLoss: logData?.eval48ValLoss ?? status.bestValLoss,
        valPpl: logData?.eval48ValPpl ?? status.bestValPpl,
        bestValLoss: status.bestValLoss,
        bestValPpl: status.bestValPpl,
        bpb: logData?.eval48Bpb ?? null,
        valIdFormalLoss: logData?.eval48IdFormalLoss ?? status.valIdFormal,
        valIdFormalPpl: logData?.eval48IdFormalPpl ?? null,
        valIdSlangLoss: logData?.eval48IdSlangLoss ?? status.valIdSlang,
        valIdSlangPpl: logData?.eval48IdSlangPpl ?? null,
        valEnLoss: logData?.eval48EnLoss ?? status.valEn,
        valEnPpl: logData?.eval48EnPpl ?? null,
        trainCorpusBytes: logData?.trainCorpusBytes ?? null,
        trainCorpusLines: logData?.trainCorpusLines ?? null,
        trainTokPerSec: status.trainTokPerSec,
        mkbBalance: status.mkbBalance,
        unkRate: 0,
        history: logData?.history ?? [],
        rqAvailable: fs.existsSync(RQ_BIN) && fs.existsSync(RQ_CKPT),
        bpeAvailable: true,
        wordAvailable: fs.existsSync(LM_BIN) && fs.existsSync(LM_CKPT),
      });
      return;
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca checkpoint BPE.' });
      return;
    }
  }

  if (!fs.existsSync(LM_BIN) || !fs.existsSync(LM_CKPT)) {
    res.json({ exists: false, bpeAvailable: false, wordAvailable: false });
    return;
  }
  try {
    const { stdout } = await execFileAsync(LM_BIN, ['--mode', 'status', '--ckpt', LM_CKPT], {
      timeout: 5000,
    });
    const status = JSON.parse(stdout);
    const trainLog = fs.existsSync(LM_TRAIN_LOG) ? JSON.parse(fs.readFileSync(LM_TRAIN_LOG, 'utf-8')) : null;
    res.json({
      ...status,
      modelId: 'word',
      tokenizer: 'word',
      history: trainLog?.history ?? [],
      bpeAvailable: fs.existsSync(BPE_BIN) && fs.existsSync(BPE_CKPT),
      wordAvailable: true,
    });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Gagal membaca checkpoint.' });
  }
});

// Live autoregressive chat inference using real trained Rust Red Queen / Hybrid+MKB checkpoints
app.post('/api/lab/chat', async (req, res) => {
  const reqModel = String(req.body?.model ?? 'rq');
  const modelKey = reqModel === 'word' ? 'word' : reqModel === 'bpe' ? 'bpe' : 'rq';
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

  const tempNum = Number(req.body?.temp);
  const temp = Number.isFinite(tempNum) ? Math.max(0, Math.min(1.5, tempNum)) : 0.15;
  const topK = validateNumericBound(req.body?.topK, 1, 32, 12);
  const maxTokens = validateNumericBound(req.body?.maxTokens, 16, 224, 160);
  const seed = validateNumericBound(req.body?.seed, 1, 999999, Math.floor(Math.random() * 100000) + 1);

  if (modelKey === 'rq') {
    if (!fs.existsSync(RQ_BIN) || !fs.existsSync(RQ_CKPT)) {
      res.status(503).json({ error: 'Checkpoint Rust red_queen_v3.bin belum tersedia.' });
      return;
    }
    const lastUsr = cleanTurns[cleanTurns.length - 1];
    const prior = cleanTurns.slice(0, -1).map((t: { role: string; text: string }) => `<${t.role}> ${t.text}`);
    const rqArgs = [
      '--mode', 'chat',
      '--ckpt', RQ_CKPT,
      '--facts', RQ_FACTS,
      '--tau-h', RQ_TAU_H,
      '--tau-idf', RQ_TAU_IDF,
      '--prompt', lastUsr.text,
      '--temp', temp.toFixed(2),
      '--top-k', String(topK),
      '--max-new', String(maxTokens),
      '--rep', '1.12',
      '--seed', String(seed),
    ];
    const includeHistory = req.body?.includeHistory === true;
    if (includeHistory && prior.length > 0) {
      rqArgs.push('--history', prior.join('|||'));
    }
    const t0 = performance.now();
    try {
      const { stdout } = await execFileAsync(RQ_BIN, rqArgs, { timeout: 10000, maxBuffer: 2 * 1024 * 1024 });
      const latencyMs = performance.now() - t0;
      const parsed = JSON.parse(stdout);
      res.json({
        modelId: 'rq',
        reply: parsed.reply ?? '',
        abstained: Boolean(parsed.abstained),
        thinkTrace: parsed.thinkTrace ?? '',
        meanCopyGate: parsed.meanCopyGate ?? 0,
        mkbHit: Boolean(parsed.mkbHit),
        mkbDomain: parsed.mkbDomain ?? '',
        mkbSim: parsed.mkbSim ?? 0,
        mkbZ: parsed.mkbZ ?? 0,
        mkbIdf: parsed.mkbIdf ?? 0,
        mkbFactQ: parsed.mkbFactQ ?? '',
        mkbFactA: parsed.mkbFactA ?? '',
        meanEntropy: parsed.meanEntropy ?? 0,
        decodeStateBytes: parsed.decodeStateBytes ?? 444032,
        latencyMs,
        tokPerSec: parsed.decodeTokPerSec ?? 0,
        unknownInputTokens: 0,
        mkbSignature64: parsed.mkbBits ?? '',
        mkbHex: parsed.mkbHex ?? '',
        promptTokens: parsed.promptTokens ?? [],
        top5FirstToken: parsed.topNext ?? [],
      });
      return;
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Inferensi red_queen_lm gagal.' });
      return;
    }
  }

  if (modelKey === 'bpe') {
    if (!fs.existsSync(BPE_BIN) || !fs.existsSync(BPE_CKPT)) {
      res.status(503).json({ error: 'Checkpoint Rust hybrid_mkb_bpe.bin belum tersedia.' });
      return;
    }
    const lastUsr = cleanTurns[cleanTurns.length - 1];
    const prior = cleanTurns.slice(0, -1).map((t: { role: string; text: string }) => `<${t.role}> ${t.text}`);
    const t0 = performance.now();
    try {
      const { stdout } = await execFileAsync(
        BPE_BIN,
        [
          '--mode', 'chat',
          '--ckpt', BPE_CKPT,
          '--prompt', lastUsr.text,
          '--history', prior.join('|||'),
          '--temp', temp.toFixed(2),
          '--top-k', String(topK),
          '--max-new', String(maxTokens),
          '--rep', '1.15',
          '--seed', String(seed),
        ],
        { timeout: 10000, maxBuffer: 2 * 1024 * 1024 }
      );
      const latencyMs = performance.now() - t0;
      const parsed = JSON.parse(stdout);
      res.json({
        modelId: 'bpe',
        reply: parsed.reply ?? '',
        latencyMs,
        tokPerSec: parsed.decodeTokPerSec ?? 0,
        unknownInputTokens: 0,
        mkbSignature64: parsed.mkbBits ?? '',
        mkbHex: parsed.mkbHex ?? '',
        promptTokens: parsed.promptTokens ?? [],
        top5FirstToken: parsed.topNext ?? [],
      });
      return;
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Inferensi mkb_bpe_lm gagal.' });
      return;
    }
  }

  if (!fs.existsSync(LM_BIN) || !fs.existsSync(LM_CKPT)) {
    res.status(503).json({ error: 'Checkpoint Rust hybrid_mkb_lm.bin belum tersedia.' });
    return;
  }
  const prompt = cleanTurns.map((t: { role: string; text: string }) => `<${t.role}> ${t.text}`).join(' ') + ' <bot>';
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
    const parsed = JSON.parse(stdout);
    res.json({ ...parsed, modelId: 'word', promptTokens: [] });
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
