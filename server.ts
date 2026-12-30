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
  if (origin && req.headers.host) {
    try {
      const parsed = new URL(origin);
      if (parsed.host !== req.headers.host) {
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
const RQ_LOG = path.join(__dirname, 'data', 'rq_v3_train_combined.json');
const RQ_EVAL = path.join(__dirname, 'data', 'rq_v3_eval_best.json');
const RQ_BENCH = path.join(__dirname, 'data', 'red_queen_bench_r4.json');
const RQ4_BIN = path.join(__dirname, 'core', 'target', 'release', 'red_queen_v4');
const RQ4_CKPT = path.join(__dirname, 'data', 'checkpoints', 'red_queen_v4.bin');
const RQ4_CMKB = path.join(__dirname, 'data', 'v4_corpus', 'v4_curated_knowledge.cmkb');
const RQ4_REG = path.join(__dirname, 'data', 'checkpoints', 'registry.json');
const RQ_TAU_H = '0.670';
const RQ_TAU_IDF = '0.600';
const DATA_PATH = path.join(__dirname, 'data', 'lab_results.json');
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
  v4_arch_speed: path.join(__dirname, 'docs', 'V4_ARCH_SPEED_AUDIT.md'),
  v4_iter_train: path.join(__dirname, 'docs', 'V4_ITERATIVE_TRAINING_REPORT.md'),
  v4_2_id_brain: path.join(__dirname, 'docs', 'V4_2_ID_BRAIN_REPORT.md'),
};

interface WebSource {
  title: string;
  url: string;
  extract: string;
}

const FACT_QUERY_RE = /\b(siapa|apa\s+itu|apa\s+arti|dimana|di\s+mana|kapan|mengapa|kenapa|bagaimana|berapa\s+luas|berapa\s+tinggi|berapa\s+jumlah|ibu\s+kota|penemu|presiden|sejarah|pengertian|definisi|jelaskan|ceritakan)\b/i;

async function fetchWikipediaIdSummary(rawQuery: string): Promise<WebSource | null> {
  const cleaned = rawQuery
    .replace(/[?!.,;:()"]/g, ' ')
    .replace(/\b(siapa|apa\s+itu|apa\s+arti|apa|itu|adalah|sih|dong|ya|bre|bro|gan|tolong|jelaskan|ceritakan|dong|yang|dimaksud|dengan|pengertian|definisi|di|ke|dari|menurut|kamus|wikipedia)\b/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);
  if (cleaned.length < 3 || /^\d[\d\s+\-*/]*$/.test(cleaned)) return null;

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 4000);
  try {
    const searchUrl = new URL('https://id.wikipedia.org/w/api.php');
    searchUrl.searchParams.set('action', 'query');
    searchUrl.searchParams.set('list', 'search');
    searchUrl.searchParams.set('srsearch', cleaned);
    searchUrl.searchParams.set('srlimit', '1');
    searchUrl.searchParams.set('format', 'json');
    const sResp = await fetch(searchUrl.toString(), {
      signal: ctrl.signal,
      headers: { 'User-Agent': 'RedQueenResearchLab/4.2 (local research app)' },
    });
    if (!sResp.ok) return null;
    const sJson = (await sResp.json()) as { query?: { search?: Array<{ title?: string }> } };
    const title = sJson?.query?.search?.[0]?.title?.trim();
    if (!title) return null;

    const sumUrl = `https://id.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title.replace(/\s+/g, '_'))}`;
    const sumResp = await fetch(sumUrl, {
      signal: ctrl.signal,
      headers: { 'User-Agent': 'RedQueenResearchLab/4.2 (local research app)' },
    });
    if (!sumResp.ok) return null;
    const sumJson = (await sumResp.json()) as {
      title?: string;
      extract?: string;
      content_urls?: { desktop?: { page?: string } };
    };
    const extract = String(sumJson?.extract ?? '')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 280);
    if (extract.length < 20) return null;
    const pageUrl = sumJson?.content_urls?.desktop?.page;
    const safeUrl =
      typeof pageUrl === 'string' && pageUrl.startsWith('https://id.wikipedia.org/')
        ? pageUrl
        : `https://id.wikipedia.org/wiki/${encodeURIComponent(title.replace(/\s+/g, '_'))}`;
    return {
      title: String(sumJson?.title ?? title),
      url: safeUrl,
      extract,
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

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
      evalLatest: safeReadJson(path.join(__dirname, 'data', 'rq_v4_eval.json')) ?? safeReadJson(path.join(__dirname, 'data', 'rq_v4_eval_r5.json')),
      iterMleR1_3: safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_mle_iter.json')),
      iterMleR4_6: safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_mle_iter_r4_6.json')),
      iterMleR7_9: safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_mle_iter_r7_9.json')),
      iter2mR1_3: safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_2m_iter_r1_3.json')),
      v42AblatePce0: safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_ablate_pce0.json')),
      v42AblatePce2: safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_ablate_pce2.json')),
      v42PceR3_7: safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_pce_r3to7.json')),
      v42PceR8_10: safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_pce_r8to10.json')),
      v42CurriculumManifest: safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'manifests', 'v4_2_id_curriculum_manifest.json')),
      curriculumManifest: safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'manifests', 'v4_1_curriculum_manifest.json')),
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

// Return trained local Red Queen / Hybrid+MKB LM checkpoint status & training history
app.get('/api/lab/lm-status', async (req, res) => {
  const reqModel = String(req.query?.model ?? 'rq');
  const modelKey = reqModel === 'word' ? 'word' : reqModel === 'bpe' ? 'bpe' : reqModel === 'rq4' ? 'rq4' : 'rq';

  if (modelKey === 'rq4' && fs.existsSync(RQ4_CKPT)) {
    try {
      const reg = safeReadJson(RQ4_REG) as {
        active_v4?: {
          experiment_id?: string;
          params?: number;
          pce_steps?: number;
          bytes?: number;
          q4_est_bytes?: number;
          decode_state_bytes?: number;
          steps?: number;
          total_tokens?: number;
          best_val_loss?: number;
          best_ppl?: number;
          val_lm_ppl?: number;
          grounded_f1?: number;
          train_tok_per_sec?: number;
        };
      } | null;
      type IterRound = { step: number; total_tokens: number; train_loss: number; val_books_loss: number; val_books_ppl: number; train_tok_per_sec?: number };
      type IterLog = { rounds?: IterRound[]; decode_state_bytes?: number };
      const isV42 = String(reg?.active_v4?.experiment_id ?? '').startsWith('rq4.2');
      const iterLogs = isV42
        ? [
            safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_ablate_pce2.json')) as IterLog | null,
            safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_pce_r3to7.json')) as IterLog | null,
            safeReadJson(path.join(__dirname, 'data', 'rq_v4_2_pce_r8to10.json')) as IterLog | null,
          ]
        : [
            safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_mle_iter.json')) as IterLog | null,
            safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_mle_iter_r4_6.json')) as IterLog | null,
            safeReadJson(path.join(__dirname, 'data', 'rq_v4_1_mle_iter_r7_9.json')) as IterLog | null,
          ];
      const iterRounds = iterLogs.flatMap((l) => l?.rounds ?? []);
      const lastRound = iterRounds[iterRounds.length - 1];
      const ing = safeReadJson(path.join(__dirname, 'data', 'v4_corpus', 'reports', 'cmkb_ingestion_report.json')) as { facts_ingested?: number; dst_bytes?: number } | null;
      const evalLatest = safeReadJson(path.join(__dirname, 'data', 'rq_v4_eval.json')) ?? safeReadJson(path.join(__dirname, 'data', 'rq_v4_eval_r5.json'));
      const history = iterRounds.map((pt) => ({
        totalStep: pt.step,
        trainLoss: pt.train_loss,
        valLoss: pt.val_books_loss,
        valPpl: pt.val_books_ppl,
      }));
      const activeParams = reg?.active_v4?.params ?? 701913;
      res.json({
        exists: true,
        modelId: 'rq4',
        experimentId: reg?.active_v4?.experiment_id ?? 'rq4.2-pce-702k',
        pceSteps: reg?.active_v4?.pce_steps ?? 0,
        tokenizer: 'byte-bpe-digits',
        vocab: 1024,
        dModel: 128,
        nLayers: 3,
        nHeads: 4,
        mkbDim: 1024,
        decodeStateBytes: reg?.active_v4?.decode_state_bytes ?? iterLogs[0]?.decode_state_bytes ?? 218432,
        mkbFacts: ing?.facts_ingested ?? 1318,
        mkbIndexBytes: ing?.dst_bytes ?? 1626318,
        params: activeParams,
        ckptBytes: reg?.active_v4?.bytes ?? 2810841,
        q4EstBytes: reg?.active_v4?.q4_est_bytes ?? Math.round(activeParams * 0.55),
        totalSteps: reg?.active_v4?.steps ?? lastRound?.step ?? 3000,
        totalTokensSeen: reg?.active_v4?.total_tokens ?? lastRound?.total_tokens ?? 2272451,
        valLoss: reg?.active_v4?.best_val_loss ?? lastRound?.val_books_loss ?? 3.3336,
        valPpl: reg?.active_v4?.best_ppl ?? lastRound?.val_books_ppl ?? 28.04,
        bestValLoss: reg?.active_v4?.best_val_loss ?? lastRound?.val_books_loss ?? 3.3336,
        bestValPpl: reg?.active_v4?.best_ppl ?? lastRound?.val_books_ppl ?? 28.04,
        valLmPpl: reg?.active_v4?.val_lm_ppl ?? null,
        groundedF1: reg?.active_v4?.grounded_f1 ?? null,
        trainTokPerSec: reg?.active_v4?.train_tok_per_sec ?? lastRound?.train_tok_per_sec ?? 3504.6,
        tauHamming: Number(RQ_TAU_H),
        tauIdf: Number(RQ_TAU_IDF),
        v4Eval: evalLatest,
        history,
        rq4Available: true,
        rqAvailable: fs.existsSync(RQ_BIN) && fs.existsSync(RQ_CKPT),
        bpeAvailable: fs.existsSync(BPE_BIN) && fs.existsSync(BPE_CKPT),
        wordAvailable: fs.existsSync(LM_BIN) && fs.existsSync(LM_CKPT),
      });
      return;
    } catch (err) {
      console.error('[lab/lm-status:rq4]', err);
      res.status(500).json({ error: 'Gagal membaca checkpoint Red Queen v4.' });
      return;
    }
  }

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
  const release = acquireSubprocessGate(req, res);
  if (!release) return;
  try {
  const reqModel = String(req.body?.model ?? 'rq');
  const modelKey = reqModel === 'word' ? 'word' : reqModel === 'bpe' ? 'bpe' : reqModel === 'rq4' ? 'rq4' : 'rq';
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
  const temp = Number.isFinite(tempNum) ? Math.max(0, Math.min(1.5, tempNum)) : 0.15;
  const topK = validateNumericBound(req.body?.topK, 1, 32, 12);
  const maxTokens = validateNumericBound(req.body?.maxTokens, 16, 224, 160);
  const seed = validateNumericBound(req.body?.seed, 1, 999999, Math.floor(Math.random() * 100000) + 1);

  if (modelKey === 'rq4') {
    if (!fs.existsSync(RQ4_BIN) || !fs.existsSync(RQ4_CKPT) || !fs.existsSync(RQ4_CMKB)) {
      res.status(503).json({ error: 'Checkpoint Red Queen v4 belum tersedia.' });
      return;
    }
    const lastUsr = cleanTurns[cleanTurns.length - 1];
    const webSearchEnabled = req.body?.webSearch !== false;
    const t0 = performance.now();
    try {
      const { stdout } = await execFileAsync(
        RQ4_BIN,
        ['--mode', 'chat', '--ckpt', RQ4_CKPT, '--cmkb', RQ4_CMKB, '--prompt', lastUsr.text, '--max-new', String(Math.min(maxTokens, 96))],
        { timeout: 15000, maxBuffer: 2 * 1024 * 1024 }
      );
      let parsed = JSON.parse(stdout);
      let webSource: WebSource | null = null;
      if (webSearchEnabled && parsed.mkbProvenance === 'empty' && FACT_QUERY_RE.test(lastUsr.text)) {
        webSource = await fetchWikipediaIdSummary(lastUsr.text);
        if (webSource) {
          const { stdout: webStdout } = await execFileAsync(
            RQ4_BIN,
            [
              '--mode', 'chat',
              '--ckpt', RQ4_CKPT,
              '--cmkb', RQ4_CMKB,
              '--prompt', lastUsr.text,
              '--mem-override', webSource.extract,
              '--max-new', String(Math.min(maxTokens, 96)),
            ],
            { timeout: 15000, maxBuffer: 2 * 1024 * 1024 }
          );
          parsed = JSON.parse(webStdout);
        }
      }
      const latencyMs = performance.now() - t0;
      res.json({
        modelId: 'rq4',
        reply: parsed.reply ?? '',
        abstained: Boolean(parsed.abstained),
        thinkTrace: parsed.thinkTrace ?? '',
        meanCopyGate: parsed.meanCopyGate ?? 0,
        pceSteps: parsed.pceSteps ?? 0,
        mkbHit: parsed.mkbProvenance !== 'empty',
        mkbProvenance: parsed.mkbProvenance ?? 'empty',
        mkbConfidence: parsed.mkbConfidence ?? 0,
        mkbTrace: parsed.mkbTrace ?? (webSource ? webSource.extract : ''),
        mkbDomain: parsed.mkbProvenance ?? '',
        mkbSim: parsed.mkbConfidence ?? 0,
        mkbZ: 0,
        mkbIdf: 0,
        mkbFactQ: webSource ? webSource.title : '',
        mkbFactA: parsed.mkbTrace || (webSource ? webSource.extract : ''),
        webSource,
        decodeStateBytes: parsed.decodeStateBytes ?? 218432,
        latencyMs,
        tokPerSec: parsed.decodeTokPerSec ?? 0,
        unknownInputTokens: 0,
        mkbSignature64: '',
        promptTokens: [],
        top5FirstToken: [],
      });
      return;
    } catch (err) {
      console.error('[lab/chat:rq4]', err);
      res.status(500).json({ error: 'Inferensi Red Queen v4 gagal.' });
      return;
    }
  }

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
      console.error('[lab/chat:rq]', err);
      res.status(500).json({ error: 'Inferensi Red Queen v3 gagal.' });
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
      console.error('[lab/chat:bpe]', err);
      res.status(500).json({ error: 'Inferensi model Byte-BPE gagal.' });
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
    console.error('[lab/chat:word]', err);
    res.status(500).json({ error: 'Inferensi model Word gagal.' });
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
  });
}

startServer();
