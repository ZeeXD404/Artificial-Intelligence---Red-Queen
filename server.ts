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

app.disable('x-powered-by');
app.use(express.json({ limit: '256kb' }));

// Security headers (preserve iframe embedding inside AI Studio preview)
app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  const origin = req.headers.origin;
  if (origin && (req.headers.host || req.headers['x-forwarded-host'])) {
    try {
      const parsed = new URL(origin);
      const forwardedHost = String(req.headers['x-forwarded-host'] || '')
        .split(',')[0]
        .trim();
      const allowedHosts = new Set(
        [req.headers.host, forwardedHost].filter((h): h is string => Boolean(h))
      );
      if (!allowedHosts.has(parsed.host)) {
        res.status(403).json({ error: 'Origin tidak diizinkan.' });
        return;
      }
    } catch {
      res.status(403).json({ error: 'Origin tidak valid.' });
      return;
    }
  }
  next();
});

// Lightweight per-IP sliding-window rate limiter & subprocess semaphore for expensive Rust endpoints
const RATE_WINDOW_MS = 60_000;
const RATE_MAX_REQ = 40;
const MAX_CONCURRENT_PROCS = 2;
const rateBuckets = new Map<string, number[]>();
let activeProcs = 0;

function acquireSubprocessGate(req: express.Request, res: express.Response): (() => void) | null {
  const ip = String(req.ip || req.socket.remoteAddress || 'local');
  const now = Date.now();
  const prev = (rateBuckets.get(ip) ?? []).filter((ts) => now - ts < RATE_WINDOW_MS);
  if (prev.length >= RATE_MAX_REQ) {
    res.status(429).json({ error: 'Terlalu banyak permintaan. Coba beberapa detik lagi.' });
    return null;
  }
  if (activeProcs >= MAX_CONCURRENT_PROCS) {
    res.status(503).json({ error: 'Mesin inferensi sedang sibuk. Silakan coba sesaat lagi.' });
    return null;
  }
  prev.push(now);
  rateBuckets.set(ip, prev);
  activeProcs += 1;
  let released = false;
  return () => {
    if (!released) {
      released = true;
      activeProcs = Math.max(0, activeProcs - 1);
    }
  };
}

function sanitizePromptText(raw: unknown, maxLen: number): string {
  return String(raw ?? '')
    .replace(/[\x00-\x1f\x7f]/g, ' ')
    .replace(/[<>]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

function safeReadJson(filePath: string): unknown {
  if (!fs.existsSync(filePath)) return null;
  return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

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
const RQ_FACTS_JSONL = path.join(__dirname, 'data', 'rq_mkb_facts_v3.jsonl');
const RQ_LOG = path.join(__dirname, 'data', 'rq_v3_train_combined.json');
const RQ_EVAL = path.join(__dirname, 'data', 'rq_v3_eval_best.json');
const RQ_BENCH = path.join(__dirname, 'data', 'red_queen_bench_r4.json');
const RQ4_BIN = path.join(__dirname, 'core', 'target', 'release', 'red_queen_v4');
const RQ4_CKPT = path.join(__dirname, 'data', 'checkpoints', 'red_queen_v4.bin');
const RQ4_CMKB = path.join(__dirname, 'data', 'v4_corpus', 'v4_curated_knowledge.cmkb');
const RQ4_REG = path.join(__dirname, 'data', 'checkpoints', 'registry.json');
const RQ5_BIN = path.join(__dirname, 'core', 'target', 'release', 'rq_v5');
const RQ5_CKPT = path.join(__dirname, 'data', 'checkpoints', 'rq_v05.bin');
const RQ_TAU_H = '0.670';
const RQ_TAU_IDF = '0.600';
const DATA_PATH = path.join(__dirname, 'data', 'lab_results.json');

// Imported Rust ELF binaries can lose their +x mode bit; restore it automatically at boot
function ensureExecutable(binPath: string): void {
  if (!fs.existsSync(binPath)) return;
  try {
    fs.accessSync(binPath, fs.constants.X_OK);
  } catch {
    try {
      fs.chmodSync(binPath, 0o755);
    } catch (err) {
      console.warn(`[boot] Could not chmod +x ${binPath}:`, err);
    }
  }
}

for (const bin of [RQ5_BIN, MKB_BIN, NEURAL_BIN, LM_BIN, BPE_BIN, RQ_BIN, RQ4_BIN, path.join(__dirname, 'core', 'target', 'release', 'red_queen_bench')]) {
  ensureExecutable(bin);
}

let rqFactsPromise: Promise<void> | null = null;
function ensureRqFactsIndex(): Promise<void> {
  if (fs.existsSync(RQ_FACTS) || !fs.existsSync(RQ_BIN) || !fs.existsSync(RQ_FACTS_JSONL)) {
    return Promise.resolve();
  }
  if (!rqFactsPromise) {
    rqFactsPromise = execFileAsync(
      RQ_BIN,
      ['--mode', 'build-mkb', '--facts', RQ_FACTS_JSONL, '--out', RQ_FACTS],
      { timeout: 30000 }
    )
      .then(() => {
        console.log('[boot] Rebuilt missing data/rq_mkb_v3.bin from JSONL facts.');
      })
      .catch((err) => {
        console.warn('[boot] Failed to rebuild data/rq_mkb_v3.bin:', err);
        rqFactsPromise = null;
      });
  }
  return rqFactsPromise;
}
const DOCS_ALLOWLIST: Record<string, string> = {
  blueprint: path.join(__dirname, 'docs', 'RESEARCH_BLUEPRINT.md'),
  protocol: path.join(__dirname, 'docs', 'BENCHMARK_PROTOCOL.md'),
  progress: path.join(__dirname, 'docs', 'PROGRESS_LOG.md'),
  roadmap: path.join(__dirname, 'docs', 'ROADMAP_FLUENCY.md'),
  v4_arch: path.join(__dirname, 'docs', 'V4_ARCHITECTURE.md'),
  v4_mkb: path.join(__dirname, 'docs', 'V4_MKB_RESEARCH.md'),
  v4_train: path.join(__dirname, 'docs', 'V4_TRAINING_REPORT.md'),
  v4_bench: path.join(__dirname, 'docs', 'V4_BENCHMARK_REPORT.md'),
  v4_security: path.join(__dirname, 'docs', 'V4_SECURITY_AUDIT.md'),
  v4_audit: path.join(__dirname, 'docs', 'V4_ARCHITECTURE_AUDIT.md'),
  v4_regression: path.join(__dirname, 'docs', 'V4_REGRESSION_REPORT.md'),
  v4_log: path.join(__dirname, 'docs', 'V4_EXPERIMENT_LOG.md'),
  v4_ds_audit: path.join(__dirname, 'docs', 'V4_DATASET_AUDIT.md'),
  v4_ds_sources: path.join(__dirname, 'docs', 'V4_DATASET_SOURCES.md'),
  v4_ds_arch: path.join(__dirname, 'docs', 'V4_DATASET_ARCHITECTURE.md'),
  v4_ds_pipeline: path.join(__dirname, 'docs', 'V4_DATASET_PIPELINE.md'),
  v4_ds_quality: path.join(__dirname, 'docs', 'V4_DATASET_QUALITY_REPORT.md'),
  v4_ds_stats: path.join(__dirname, 'docs', 'V4_DATASET_STATISTICS.md'),
  v4_ds_cmkb: path.join(__dirname, 'docs', 'V4_MKB_KNOWLEDGE_INGESTION.md'),
  v4_ds_bench: path.join(__dirname, 'docs', 'V4_DATASET_BENCHMARK.md'),
  v4_ds_regression: path.join(__dirname, 'docs', 'V4_DATASET_REGRESSION_REPORT.md'),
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
    console.error('[lab/latest]', err);
    res.status(500).json({ error: 'Gagal membaca hasil lab.' });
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
    console.error('[lab/docs]', err);
    res.status(500).json({ error: 'Gagal membaca dokumen riset.' });
  }
});

// Return Red Queen vs Transformer ablation & grounded zero-leakage evaluation JSON
app.get('/api/lab/red-queen-bench', (_req, res) => {
  try {
    const bench = safeReadJson(RQ_BENCH);
    const evalBest = safeReadJson(RQ_EVAL);
    res.json({ bench, evalBest });
  } catch (err) {
    console.error('[lab/red-queen-bench]', err);
    res.status(500).json({ error: 'Gagal membaca hasil benchmark Red Queen.' });
  }
});

// Return Red Queen v4 Cognitive MKB, 4-way ablation, continual learning, autonomous loop & checkpoint registry
app.get('/api/lab/v4-status', (_req, res) => {
  try {
    res.json({
      available: fs.existsSync(RQ4_BIN) && fs.existsSync(RQ4_CKPT) && fs.existsSync(RQ4_CMKB),
      registry: safeReadJson(RQ4_REG),
      migrate: safeReadJson(path.join(__dirname, 'data', 'rq_v4_migrate.json')),
      mkbBench: safeReadJson(path.join(__dirname, 'data', 'rq_v4_mkb_bench.json')),
      ablation: safeReadJson(path.join(__dirname, 'data', 'rq_v4_ablation.json')),
      continual: safeReadJson(path.join(__dirname, 'data', 'rq_v4_continual.json')),
      autonomous: safeReadJson(path.join(__dirname, 'data', 'rq_v4_autonomous.json')),
      trainR1: safeReadJson(path.join(__dirname, 'data', 'rq_v4_train_r1.json')),
      trainR2: safeReadJson(path.join(__dirname, 'data', 'rq_v4_train_r2.json')),
      trainR3: safeReadJson(path.join(__dirname, 'data', 'rq_v4_train_r3.json')),
      trainR4: safeReadJson(path.join(__dirname, 'data', 'rq_v4_train_r4.json')),
      trainR5: safeReadJson(path.join(__dirname, 'data', 'rq_v4_train_r5.json')),
      evalLatest: safeReadJson(path.join(__dirname, 'data', 'rq_v4_eval_r5.json')),
      datasetManifest: safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'manifests', 'dataset_manifest.json')),
      datasetAblation: safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'reports', 'v4_dataset_ablation.json')),
      cmkbIngestion: safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'reports', 'cmkb_ingestion_report.json')),
      cmkbEval: safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'reports', 'v4_cmkb_eval.json')),
    });
  } catch (err) {
    console.error('[lab/v4-status]', err);
    res.status(500).json({ error: 'Gagal membaca status eksperimen Red Queen v4.' });
  }
});

// Return trained local Rq-V.0.5 (11.00M hybrid) checkpoint status & training history
app.get('/api/lab/lm-status', async (_req, res) => {
  if (fs.existsSync(RQ5_BIN) && fs.existsSync(RQ5_CKPT)) {
    try {
      const { stdout } = await execFileAsync(RQ5_BIN, ['--mode', 'status', '--ckpt', RQ5_CKPT], { timeout: 10000 });
      const st = JSON.parse(stdout);
      const rq5Dir = path.join(__dirname, 'data', 'rq_v05');
      const stepMap = new Map<number, { step: number; train_loss: number; val_loss: number; ppl: number }>();
      if (fs.existsSync(rq5Dir)) {
        const trainFiles = fs.readdirSync(rq5Dir).filter((f) => /^train_.*\.json$/.test(f)).sort();
        for (const tf of trainFiles) {
          const parsedTrain = safeReadJson(path.join(rq5Dir, tf)) as {
            curve?: Array<{ step: number; train_loss: number; val_loss: number; ppl: number }>;
          } | null;
          for (const pt of parsedTrain?.curve ?? []) {
            if (typeof pt?.step === 'number') {
              stepMap.set(pt.step, pt);
            }
          }
        }
      }
      const history = Array.from(stepMap.values())
        .sort((a, b) => a.step - b.step)
        .map((pt) => ({
          totalStep: pt.step,
          trainLoss: pt.train_loss,
          valLoss: pt.val_loss,
          valPpl: pt.ppl,
        }));

      let rq5Eval: unknown = null;
      if (fs.existsSync(rq5Dir)) {
        const evalFiles = fs
          .readdirSync(rq5Dir)
          .filter((f) => /^eval_.*\.json$/.test(f))
          .map((f) => ({ f, mtime: fs.statSync(path.join(rq5Dir, f)).mtimeMs }))
          .sort((a, b) => b.mtime - a.mtime);
        if (evalFiles.length > 0) {
          rq5Eval = safeReadJson(path.join(rq5Dir, evalFiles[0].f));
        }
      }

      const ing = safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'reports', 'cmkb_ingestion_report.json')) as { facts_ingested?: number; dst_bytes?: number } | null;
      res.json({
        exists: true,
        modelId: 'rq5',
        name: 'Rq-V.0.5',
        tokenizer: 'id-byte-bpe-4k',
        vocab: st.vocab,
        dModel: st.dModel,
        nLayers: st.nLayers,
        nHeads: st.nHeads,
        loopPasses: st.loopPasses,
        engramBuckets: st.engramBuckets,
        engramDim: st.engramDim,
        nExperts: st.nExperts,
        topK: st.topK,
        seqLen: st.seqLen,
        mkbDim: 1024,
        mkbFacts: ing?.facts_ingested ?? 1318,
        mkbIndexBytes: ing?.dst_bytes ?? 1626318,
        decodeStateBytes: st.decodeStateBytes,
        params: st.params,
        embParams: st.embParams,
        engramParams: st.engramParams,
        mixerParams: st.mixerParams,
        moeBridgeParams: st.moeBridgeParams,
        ckptBytes: st.ckptBytes,
        q4EstBytes: Math.round(st.params * 0.55),
        totalSteps: st.totalSteps,
        totalTokensSeen: st.totalTokensSeen,
        trainLoss: st.trainLoss,
        valLoss: st.valLoss,
        valPpl: st.valPpl,
        bestValPpl: st.valPpl,
        trainTokPerSec: st.trainTokPerSec,
        rq5Eval,
        history,
      });
      return;
    } catch (err) {
      console.error('[lab/lm-status:rq5]', err);
      res.status(500).json({ error: 'Gagal membaca checkpoint Rq-V.0.5.' });
      return;
    }
  }
  res.json({ exists: false, modelId: 'rq5' });
});

interface WikiSummaryResult {
  title: string;
  snippet: string;
  url: string;
}

const TRIVIAL_GREETING_RE = /^(halo|hai|hi|hey|tes|test|p|yo|oi|ok|oke|makasih|thanks|terima kasih|apa kabar)[!?. ]*$/i;
const SLANG_QUERY_RE = /\b(bahasa gaul|slang|arti kata gaul|maksudnya .* apa sih|spill)\b/i;
const ID_STOPWORDS = new Set([
  'apa', 'siapa', 'kapan', 'dimana', 'mana', 'berapa', 'bagaimana', 'kenapa', 'mengapa',
  'yang', 'dan', 'atau', 'dari', 'untuk', 'pada', 'dengan', 'dalam', 'adalah', 'itu',
  'ini', 'akan', 'bisa', 'dapat', 'kata', 'arti', 'tolong', 'jelaskan', 'sebutkan',
  'penemu', 'pencipta', 'presiden', 'ibukota', 'kota', 'negara', 'tahun', 'tentang',
]);

async function fetchWikipediaIdSummary(rawQuery: string): Promise<WikiSummaryResult | null> {
  if (SLANG_QUERY_RE.test(rawQuery)) return null;
  const cleaned = rawQuery
    .replace(/^(apa itu|siapa|apa arti kata|arti kata|jelaskan|sebutkan|di mana|kapan|berapa|tolong jelaskan)\s+/i, '')
    .replace(/\b(dalam bahasa gaul|dalam bahasa indonesia|secara singkat|dong|nih|ya|sih)\b/gi, ' ')
    .replace(/[?!.,;:]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);
  if (cleaned.length < 3) return null;
  const keywords = cleaned
    .toLowerCase()
    .split(/\s+/)
    .filter((w) => w.length >= 3 && !ID_STOPWORDS.has(w));
  const headers = { 'User-Agent': 'RedQueenLab/5.0 (educational research)' };
  try {
    const searchUrl = `https://id.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(cleaned)}&srlimit=4&format=json`;
    const srRes = await fetch(searchUrl, { headers, signal: AbortSignal.timeout(3500) });
    if (!srRes.ok) return null;
    const srJson = (await srRes.json()) as { query?: { search?: Array<{ title?: string; snippet?: string }> } };
    const rawCandidates = srJson.query?.search ?? [];
    const candidates = [...rawCandidates].sort((a, b) => {
      const ta = String(a.title ?? '').toLowerCase();
      const tb = String(b.title ?? '').toLowerCase();
      const scoreTitle = (t: string) => {
        if (keywords.length === 0) return 0;
        const hits = keywords.filter((kw) => t.includes(kw)).length;
        const exactMatch = keywords.some((kw) => t === kw) ? 2 : 0;
        const extraPenalty = t.split(/\s+/).length > keywords.length ? -0.25 : 0;
        return hits + exactMatch + extraPenalty;
      };
      return scoreTitle(tb) - scoreTitle(ta);
    });
    for (const cand of candidates) {
      const topTitle = cand.title?.trim();
      if (!topTitle) continue;
      const sumUrl = `https://id.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(topTitle.replace(/ /g, '_'))}`;
      const sumRes = await fetch(sumUrl, { headers, signal: AbortSignal.timeout(3500) });
      if (!sumRes.ok) continue;
      const sumJson = (await sumRes.json()) as {
        title?: string;
        extract?: string;
        type?: string;
        content_urls?: { desktop?: { page?: string } };
      };
      if (sumJson.type === 'disambiguation') continue;
      const extract = String(sumJson.extract ?? '').replace(/\s+/g, ' ').trim();
      if (extract.length < 25) continue;
      // Reject off-topic TV shows / homonyms when none of the query's content keywords match title/lead extract
      const leadCheck = `${topTitle} ${extract.slice(0, 180)}`.toLowerCase();
      if (keywords.length > 0 && !keywords.some((kw) => leadCheck.includes(kw))) {
        continue;
      }
      let snippet = extract.slice(0, 360);
      if (extract.length > 360) {
        const lastPeriod = snippet.lastIndexOf('. ');
        if (lastPeriod >= 140) {
          snippet = snippet.slice(0, lastPeriod + 1);
        } else {
          const lastSpace = snippet.lastIndexOf(' ');
          if (lastSpace >= 120) snippet = snippet.slice(0, lastSpace);
        }
      }
      const rawPageUrl = String(sumJson.content_urls?.desktop?.page ?? '');
      const safeUrl = rawPageUrl.startsWith('https://id.wikipedia.org/')
        ? rawPageUrl
        : `https://id.wikipedia.org/wiki/${encodeURIComponent(topTitle.replace(/ /g, '_'))}`;
      return {
        title: String(sumJson.title ?? topTitle).slice(0, 120),
        snippet,
        url: safeUrl,
      };
    }
    return null;
  } catch {
    return null;
  }
}

// Live autoregressive chat inference using Rq-V.0.5 (11.00M hybrid Rust engine)
app.post('/api/lab/chat', async (req, res) => {
  const release = acquireSubprocessGate(req, res);
  if (!release) return;
  try {
  const rawMessages = Array.isArray(req.body?.messages) ? req.body.messages : [];
  const cleanTurns = rawMessages
    .slice(-6)
    .map((m: unknown) => {
      const obj = m as { role?: unknown; text?: unknown };
      const role = obj?.role === 'bot' ? 'bot' : 'usr';
      const text = sanitizePromptText(obj?.text, 200);
      return { role, text };
    })
    .filter((m: { text: string }) => m.text.length > 0);

  if (cleanTurns.length === 0) {
    res.status(400).json({ error: 'Pesan tidak boleh kosong.' });
    return;
  }

  const tempNum = Number(req.body?.temp);
  const temp = Number.isFinite(tempNum) ? Math.max(0, Math.min(1.5, tempNum)) : 0.35;
  const topK = validateNumericBound(req.body?.topK, 1, 32, 16);
  const maxTokens = validateNumericBound(req.body?.maxTokens, 16, 128, 72);
  const seed = validateNumericBound(req.body?.seed, 1, 999999, Math.floor(Math.random() * 100000) + 1);
  const rawThinking = String(req.body?.thinking ?? 'auto');
  const thinkingMode = ['auto', 'on', 'off'].includes(rawThinking) ? rawThinking : 'auto';

  if (!fs.existsSync(RQ5_BIN) || !fs.existsSync(RQ5_CKPT) || !fs.existsSync(RQ4_CMKB)) {
    res.status(503).json({ error: 'Checkpoint Rq-V.0.5 belum tersedia.' });
    return;
  }
  const lastUsr = cleanTurns[cleanTurns.length - 1];
  const historyCtx = cleanTurns.length > 1
    ? cleanTurns
        .slice(0, -1)
        .slice(-4)
        .map((m: { role: string; text: string }) => `${m.role === 'usr' ? 'U' : 'B'}: ${m.text.slice(0, 75)}`)
        .join(' | ')
        .slice(0, 180)
    : '';
  const t0 = performance.now();
  try {
    const baseArgs = [
      '--mode', 'chat',
      '--ckpt', RQ5_CKPT,
      '--cmkb', RQ4_CMKB,
      '--prompt', lastUsr.text,
      '--thinking', thinkingMode,
      '--temp', temp.toFixed(2),
      '--top-k', String(topK),
      '--seed', String(seed),
      '--max-new', String(Math.min(maxTokens, 96)),
    ];
    if (historyCtx) {
      baseArgs.push('--history', historyCtx);
    }
    const { stdout } = await execFileAsync(RQ5_BIN, baseArgs, {
      timeout: 30000,
      maxBuffer: 2 * 1024 * 1024,
    });
    let parsed = JSON.parse(stdout);
    let wikiInfo: WikiSummaryResult | null = null;
    if (parsed.abstained && lastUsr.text.trim().length >= 4 && !TRIVIAL_GREETING_RE.test(lastUsr.text.trim())) {
      wikiInfo = await fetchWikipediaIdSummary(lastUsr.text);
      if (wikiInfo) {
        const retryArgs = [
          '--mode', 'chat',
          '--ckpt', RQ5_CKPT,
          '--cmkb', RQ4_CMKB,
          '--prompt', lastUsr.text,
          '--thinking', 'auto',
          '--temp', Math.min(temp, 0.25).toFixed(2),
          '--top-k', String(topK),
          '--seed', String(seed),
          '--max-new', String(Math.min(maxTokens, 96)),
          '--mem', wikiInfo.snippet.length > 280
            ? wikiInfo.snippet.slice(0, 280).replace(/\s+\S*$/, '')
            : wikiInfo.snippet,
        ];
        const retryRes = await execFileAsync(
          RQ5_BIN,
          retryArgs,
          { timeout: 30000, maxBuffer: 2 * 1024 * 1024 }
        );
        parsed = JSON.parse(retryRes.stdout);
      }
    }
    const latencyMs = performance.now() - t0;
    res.json({
      modelId: 'rq5',
      reply: parsed.reply ?? '',
      abstained: Boolean(parsed.abstained),
      thinkTrace: parsed.thinkTrace ?? '',
      meanCopyGate: parsed.meanCopyGate ?? 0,
      mkbHit: parsed.mkbProvenance !== 'empty',
      mkbProvenance: parsed.mkbProvenance ?? 'empty',
      mkbConfidence: parsed.mkbConfidence ?? 0,
      mkbTrace: parsed.mkbTrace ?? '',
      mkbDomain: parsed.mkbProvenance ?? '',
      mkbSim: parsed.mkbConfidence ?? 0,
      mkbZ: 0,
      mkbIdf: 0,
      mkbFactQ: '',
      mkbFactA: parsed.mkbTrace ?? '',
      webGrounded: Boolean(wikiInfo),
      webSourceTitle: wikiInfo?.title ?? '',
      webSourceUrl: wikiInfo?.url ?? '',
      webSnippet: wikiInfo?.snippet ?? '',
      decodeStateBytes: parsed.decodeStateBytes ?? 1067016,
      latencyMs,
      tokPerSec: parsed.decodeTokPerSec ?? 0,
      unknownInputTokens: 0,
      mkbSignature64: '',
      promptTokens: [],
      top5FirstToken: [],
    });
    return;
  } catch (err) {
    console.error('[lab/chat:rq5]', err);
    res.status(500).json({ error: 'Inferensi Rq-V.0.5 gagal.' });
    return;
  }
  } finally {
    release();
  }
});

// Execute compiled Rust MKB SIMD core live with validated parameters
app.post('/api/lab/run-mkb', async (req, res) => {
  if (!fs.existsSync(MKB_BIN)) {
    res.status(503).json({ error: 'Binary Rust mkb_core belum dikompilasi.' });
    return;
  }
  const release = acquireSubprocessGate(req, res);
  if (!release) return;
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
    console.error('[lab/run-mkb]', err);
    res.status(500).json({ error: 'Eksekusi mkb_core gagal.' });
  } finally {
    release();
  }
});

// Execute compiled Rust Neural Ablation engine live with validated parameters
app.post('/api/lab/run-ablation', async (req, res) => {
  if (!fs.existsSync(NEURAL_BIN)) {
    res.status(503).json({ error: 'Binary Rust neural_lab belum dikompilasi.' });
    return;
  }
  const release = acquireSubprocessGate(req, res);
  if (!release) return;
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
    console.error('[lab/run-ablation]', err);
    res.status(500).json({ error: 'Eksekusi neural_lab gagal.' });
  } finally {
    release();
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
    void ensureRqFactsIndex();
  });
}

startServer();
