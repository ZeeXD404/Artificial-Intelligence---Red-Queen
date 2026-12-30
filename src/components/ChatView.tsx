import { useEffect, useState } from 'react';

type ModelKey = 'rq4' | 'rq' | 'bpe' | 'word';

interface ChatMessage {
  role: 'usr' | 'bot';
  text: string;
  modelId?: ModelKey;
  meta?: {
    latencyMs: number;
    tokPerSec: number;
    unknownInputTokens: number;
    mkbSignature64: string;
    promptTokens?: string[];
    top5FirstToken: Array<{ token: string; prob: number }>;
    abstained?: boolean;
    thinkTrace?: string;
    mkbHit?: boolean;
    mkbDomain?: string;
    mkbSim?: number;
    mkbZ?: number;
    mkbIdf?: number;
    mkbFactQ?: string;
    mkbFactA?: string;
    decodeStateBytes?: number;
    meanEntropy?: number;
    meanCopyGate?: number;
    mkbProvenance?: string;
    mkbConfidence?: number;
    mkbTrace?: string;
    pceSteps?: number;
    webSource?: { title: string; url: string; extract: string } | null;
  };
}

interface HistoryPoint {
  totalStep?: number;
  epoch?: number;
  trainLoss: number;
  valLoss: number;
  valPpl?: number;
  valIdFormal?: number;
  valIdSlang?: number;
  valEn?: number;
}

interface RqEvalSummary {
  zeroLeakage?: boolean;
  auditNote?: string;
  answerableF1: number;
  answerableExact?: number;
  answerableFalseAbstain: number;
  meanCopyGateOnAns?: number;
  emptyMemAbstain: number;
  wrongMemAbstain: number;
  unanswerableAbstain: number;
  overallHallucRate: number;
  mkbTrapFalsePositive: number;
  reasoningCotExact: number;
  cotBreakdown?: Record<string, number | string>;
}

interface RqBenchData {
  bench: {
    stepsR1: number;
    memoryScaling: Array<{ arch: string; points: Array<{ ctx: number; stateBytes: number }> }>;
    multihopReasoning: Array<{
      arch: string;
      params: number;
      acc1Hop: number;
      acc2Hop: number;
      acc2HopCot: number;
      cotAbstain: number;
      hallucRate: number;
    }>;
    parityOod: Array<{
      arch: string;
      params: number;
      accLen10: number;
      accLen20: number;
      accLen32: number;
    }>;
    mkbAbstention: Array<{
      dim: number;
      bytesPerSlot: number;
      optimalTau: number;
      factRecall: number;
      ungatedHallucRate: number;
      gatedHallucRate: number;
    }>;
  } | null;
  evalBest: RqEvalSummary | null;
}

interface LmStatus {
  exists: boolean;
  modelId?: ModelKey;
  tokenizer?: string;
  vocab?: number;
  dModel?: number;
  nLayers?: number;
  nHeads?: number;
  mkbDim?: number;
  seqLen?: number;
  decodeStateBytes?: number;
  mkbFacts?: number;
  mkbIndexBytes?: number;
  params?: number;
  ckptBytes?: number;
  q4EstBytes?: number;
  totalSteps?: number;
  totalTokensSeen?: number;
  trainLoss?: number;
  valLoss?: number;
  valPpl?: number;
  bestValPpl?: number;
  bpb?: number | null;
  valIdFormalLoss?: number;
  valIdFormalPpl?: number | null;
  valIdSlangLoss?: number;
  valIdSlangPpl?: number | null;
  valEnLoss?: number;
  valEnPpl?: number | null;
  trainCorpusBytes?: number | null;
  trainCorpusLines?: number | null;
  trainTokPerSec?: number;
  mkbBalance?: number;
  tauHamming?: number;
  tauIdf?: number;
  evalSummary?: RqEvalSummary | null;
  history?: HistoryPoint[];
}

const SAMPLE_PROMPTS_RQ4 = [
  'apakah penguin bisa terbang?',
  'apa itu red queen?',
  'dengan apa kucing bernapas?',
  'apa dampak hujan pada jalan?',
  'berapa 24 + 19?',
];

const SAMPLE_PROMPTS_RQ = [
  'apa itu mkb?',
  'apa arti kata gaul donx?',
  'berapa 86 + 50?',
  'berapa 17 + 19?',
  'semua mamalia pasti bernapas dengan paru-paru. paus termasuk mamalia. apakah paus bernapas dengan paru-paru?',
  'siapa presiden mars tahun 2099?',
  'Halo',
  'apa kabar?',
];

const SAMPLE_PROMPTS_BPE = [
  'Halo, apa kabar?',
  'Jelaskan apa itu kecerdasan buatan.',
  'bro gw capek banget hari ini, saran dong',
  'apa arti kata gaul bgt?',
  'kamu suka makan pisang goreng tidak?',
  'Hello, what is artificial intelligence?',
];

const SAMPLE_PROMPTS_WORD = [
  'halo apa kabar ?',
  'apa itu mkb ?',
  'jelaskan tentang kucing',
  'apa bedanya transformer dan deltanet ?',
  'kamu suka makan pisang goreng tidak ?',
];

function LossCurveSvg({ history }: { history: HistoryPoint[] }) {
  if (!history || history.length < 2) return null;
  const w = 680;
  const h = 160;
  const padL = 42;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const xs = history.map((p, i) => p.totalStep ?? p.epoch ?? i);
  const minX = xs[0];
  const maxX = Math.max(xs[xs.length - 1], minX + 1);
  const ysAll = history.flatMap((p) => [p.trainLoss, p.valLoss]);
  const minY = Math.max(0, Math.floor((Math.min(...ysAll) - 0.3) * 2) / 2);
  const maxY = Math.ceil((Math.max(...ysAll) + 0.3) * 2) / 2;

  const sx = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const sy = (y: number) => padT + (1 - (y - minY) / Math.max(0.5, maxY - minY)) * plotH;

  const valPath = history
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(xs[i]).toFixed(1)},${sy(p.valLoss).toFixed(1)}`)
    .join(' ');
  const trPath = history
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(xs[i]).toFixed(1)},${sy(p.trainLoss).toFixed(1)}`)
    .join(' ');

  const yTicks = [minY, (minY + maxY) / 2, maxY];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-auto w-full" role="img" aria-label="Kurva train dan validation loss">
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={padL} x2={w - padR} y1={sy(t)} y2={sy(t)} stroke="#e2e8f0" strokeWidth={1} />
          <text x={padL - 6} y={sy(t) + 3.5} textAnchor="end" className="fill-slate-500 font-mono text-[10px]">
            {t.toFixed(1)}
          </text>
        </g>
      ))}
      <line x1={padL} x2={w - padR} y1={h - padB} y2={h - padB} stroke="#cbd5e1" strokeWidth={1} />
      <text x={padL} y={h - 8} className="fill-slate-500 font-mono text-[10px]">
        step {minX}
      </text>
      <text x={w - padR} y={h - 8} textAnchor="end" className="fill-slate-500 font-mono text-[10px]">
        step {maxX}
      </text>
      <path d={trPath} fill="none" stroke="#94a3b8" strokeWidth={1.75} strokeDasharray="4 3" />
      <path d={valPath} fill="none" stroke="#2563eb" strokeWidth={2.25} />
    </svg>
  );
}

const ARCH_LABEL: Record<string, string> = {
  transformer: 'Transformer (O(T) KV)',
  hybrid_full: 'Hybrid Full (O(T) KV)',
  rq_window: 'RQ Window W=8 (O(1))',
  rq_pure_linear: 'Red Queen Linear (O(1))',
};

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MiB`;
  return `${(b / 1024).toFixed(1)} KiB`;
}

function fmtTokenLabel(tok: string): string {
  if (tok === ' ') return '␣ (spasi)';
  if (tok === '\n') return '↵ (baris)';
  if (tok === '\t') return '⇥ (tab)';
  if (!tok) return '∅';
  return tok;
}

export function ChatView() {
  const [modelKey, setModelKey] = useState<ModelKey>('rq');
  const [status, setStatus] = useState<LmStatus | null>(null);
  const [rqBench, setRqBench] = useState<RqBenchData | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [temp, setTemp] = useState(0.0);
  const [topK, setTopK] = useState(8);
  const [maxTokens, setMaxTokens] = useState(160);
  const [includeHistory, setIncludeHistory] = useState(false);
  const [webSearch, setWebSearch] = useState(true);
  const [isSending, setIsSending] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<ChatMessage['meta'] | null>(null);

  useEffect(() => {
    let active = true;
    setStatus(null);
    fetch(`/api/lab/lm-status?model=${modelKey}`)
      .then((res) => res.json() as Promise<LmStatus>)
      .then((data) => {
        if (active) setStatus(data);
      })
      .catch(() => {
        if (active) setStatus({ exists: false });
      });
    return () => {
      active = false;
    };
  }, [modelKey]);

  useEffect(() => {
    let active = true;
    fetch('/api/lab/red-queen-bench')
      .then((res) => res.json() as Promise<RqBenchData>)
      .then((data) => {
        if (active) setRqBench(data);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  function switchModel(next: ModelKey) {
    if (next === modelKey) return;
    setModelKey(next);
    setMessages([]);
    setLastMeta(null);
    setErrorMsg(null);
    if (next === 'rq4') {
      setTemp(0.0);
      setTopK(1);
    } else if (next === 'rq') {
      setTemp(0.0);
      setTopK(8);
    } else if (next === 'bpe') {
      setTemp(0.65);
      setTopK(20);
    } else {
      setTemp(0.15);
      setTopK(5);
    }
  }

  async function sendPrompt(overrideText?: string) {
    const text = (overrideText ?? input).trim();
    if (!text || isSending) return;
    setErrorMsg(null);
    const nextHistory: ChatMessage[] = [...messages, { role: 'usr', text }];
    setMessages(nextHistory);
    if (!overrideText) setInput('');
    setIsSending(true);

    try {
      const res = await fetch('/api/lab/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: modelKey,
          messages: nextHistory.map((m) => ({ role: m.role, text: m.text })),
          temp,
          topK,
          maxTokens,
          includeHistory,
          webSearch,
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json?.error || `HTTP ${res.status}`);
      const meta: ChatMessage['meta'] = {
        latencyMs: json.latencyMs,
        tokPerSec: json.tokPerSec,
        unknownInputTokens: json.unknownInputTokens ?? 0,
        mkbSignature64: json.mkbSignature64 ?? '',
        promptTokens: json.promptTokens ?? [],
        top5FirstToken: json.top5FirstToken ?? [],
        abstained: json.abstained,
        thinkTrace: json.thinkTrace,
        mkbHit: json.mkbHit,
        mkbDomain: json.mkbDomain,
        mkbSim: json.mkbSim,
        mkbZ: json.mkbZ,
        mkbIdf: json.mkbIdf,
        mkbFactQ: json.mkbFactQ,
        mkbFactA: json.mkbFactA,
        decodeStateBytes: json.decodeStateBytes,
        meanEntropy: json.meanEntropy,
        meanCopyGate: json.meanCopyGate,
        mkbProvenance: json.mkbProvenance,
        mkbConfidence: json.mkbConfidence,
        mkbTrace: json.mkbTrace,
        pceSteps: json.pceSteps,
        webSource: json.webSource ?? null,
      };
      setMessages([...nextHistory, { role: 'bot', text: json.reply || '(kosong)', modelId: modelKey, meta }]);
      setLastMeta(meta);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menjalankan inferensi lokal.');
    } finally {
      setIsSending(false);
    }
  }

  const samples =
    modelKey === 'rq4'
      ? SAMPLE_PROMPTS_RQ4
      : modelKey === 'rq'
      ? SAMPLE_PROMPTS_RQ
      : modelKey === 'bpe'
      ? SAMPLE_PROMPTS_BPE
      : SAMPLE_PROMPTS_WORD;

  return (
    <div className="space-y-8">
      {/* Model Selector + Honest Architecture Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex flex-wrap border border-slate-300 bg-white">
          <button
            type="button"
            onClick={() => switchModel('rq')}
            className={`whitespace-nowrap px-4 py-2 text-xs font-medium transition-colors ${
              modelKey === 'rq' ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-50'
            }`}
          >
            Red Queen v3 (O(1) + MKB 32.4K)
          </button>
          <button
            type="button"
            onClick={() => switchModel('rq4')}
            className={`whitespace-nowrap border-l border-slate-300 px-4 py-2 text-xs font-medium transition-colors ${
              modelKey === 'rq4' ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-50'
            }`}
          >
            Red Queen v4 (CMKB 1024b · 652K)
          </button>
          <button
            type="button"
            onClick={() => switchModel('bpe')}
            className={`whitespace-nowrap border-l border-slate-300 px-4 py-2 text-xs font-medium transition-colors ${
              modelKey === 'bpe' ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-50'
            }`}
          >
            v2 Byte-BPE (364K)
          </button>
          <button
            type="button"
            onClick={() => switchModel('word')}
            className={`whitespace-nowrap border-l border-slate-300 px-4 py-2 text-xs font-medium transition-colors ${
              modelKey === 'word' ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-50'
            }`}
          >
            v1 Word (101K)
          </button>
        </div>
        <p className="font-mono text-xs text-slate-600">
          {modelKey === 'rq4'
            ? `3L 3:1 Hybrid + Live Bidirectional CMKB 1024b (FiLM + STE) · 213.3 KiB O(1) state · Eksperimental (${((status?.totalSteps ?? 2400) / 1000).toFixed(1)}K step)`
            : modelKey === 'rq'
            ? '4L 3:1 Householder DeltaNet + RoPE Win W=256 + Copy-Pointer · 433.6 KiB O(1) RAM'
            : modelKey === 'bpe'
            ? '3 Layer: DeltaNet + RoPE Attn + DeltaNet · MKB 64-bit STE · 0 <unk>'
            : '2 Layer: DeltaNet + Causal Attn · MKB 64-bit STE · Pembanding v1'}
        </p>
      </div>

      {/* KPI Strip */}
      <section className="grid grid-cols-1 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Checkpoint Aktif</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.params ? status.params.toLocaleString('id-ID') : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">params</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {status?.ckptBytes
              ? `${(status.ckptBytes / 1024).toFixed(0)} KiB FP32 · ${(Number(status.q4EstBytes) / 1024).toFixed(0)} KiB Q4`
              : 'Memuat...'}
          </p>
        </div>

        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">
            {modelKey === 'rq4'
              ? 'Memori State O(1) & CMKB v1'
              : modelKey === 'rq'
              ? 'Memori State Decode O(1) & MKB'
              : 'Kosakata & Korpus'}
          </p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {modelKey === 'rq4' || modelKey === 'rq'
              ? status?.decodeStateBytes
                ? `${(status.decodeStateBytes / 1024).toFixed(1)} KiB`
                : modelKey === 'rq4'
                ? '213.3 KiB'
                : '433.6 KiB'
              : status?.vocab
              ? status.vocab.toLocaleString('id-ID')
              : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">
              {modelKey === 'rq4' || modelKey === 'rq' ? 'tetap di T∞' : modelKey === 'bpe' ? 'byte-BPE' : 'kata'}
            </span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {modelKey === 'rq4'
              ? `${status?.mkbFacts?.toLocaleString('id-ID') ?? '1.318'} fakta + 1.759 edge CMKB · ${fmtBytes(status?.mkbIndexBytes ?? 1626318)}`
              : modelKey === 'rq'
              ? `${status?.mkbFacts?.toLocaleString('id-ID') ?? '32.403'} fakta MKB · ${fmtBytes(status?.mkbIndexBytes ?? 4147584)}`
              : modelKey === 'bpe' && status?.trainCorpusBytes
              ? `${(status.trainCorpusBytes / (1024 * 1024)).toFixed(2)} MiB · ${status.trainCorpusLines?.toLocaleString('id-ID')} baris`
              : '164 dialog kurasi lokal'}
          </p>
        </div>

        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">
            {modelKey === 'rq4'
              ? 'Validasi Disjoint (Eksperimental)'
              : modelKey === 'rq'
              ? 'Validasi Disjoint (Zero-Leakage)'
              : modelKey === 'bpe'
              ? 'Validasi (48-win, Disjoint)'
              : 'Validasi (Held-out)'}
          </p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.valLoss !== undefined ? status.valLoss.toFixed(3) : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">
              PPL {status?.valPpl ? status.valPpl.toFixed(1) : '—'}
            </span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-amber-700">
            {modelKey === 'rq4'
              ? `${(status?.totalSteps ?? 2400).toLocaleString('id-ID')} step (${Math.round((status?.totalTokensSeen ?? 604188) / 1000)}K tok) · CMKB holdout 11/11 · LM belum fasih`
              : modelKey === 'rq' && status?.evalSummary
              ? `MKB trap FP ${(status.evalSummary.mkbTrapFalsePositive * 100).toFixed(0)}% · Halusinasi ${(status.evalSummary.overallHallucRate * 100).toFixed(1)}%`
              : modelKey === 'bpe' && status?.bpb
              ? `${status.bpb.toFixed(3)} bits/byte · belum fasih faktual`
              : 'Train loss 0.53 (overfit korpus kecil)'}
          </p>
        </div>

        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Throughput CPU</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {lastMeta
              ? lastMeta.tokPerSec.toFixed(0)
              : status?.trainTokPerSec
              ? status.trainTokPerSec.toFixed(0)
              : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">tok/s</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {lastMeta
              ? `Decode ${lastMeta.latencyMs.toFixed(1)} ms · ${lastMeta.unknownInputTokens} <unk>`
              : status?.totalTokensSeen
              ? `Latih ${((status.totalTokensSeen ?? 0) / 1_000).toFixed(0)}K token`
              : 'Belum ada inferensi'}
          </p>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-8 xl:grid-cols-12">
        {/* Chat Column */}
        <section className="flex flex-col border border-slate-200 bg-white xl:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Uji Obrolan Langsung — Bobot Neural Lokal (Tanpa Template / Tanpa API)
              </h2>
              <p className="text-xs text-slate-500">
                Checkpoint:{' '}
                <span className="font-mono">
                  {modelKey === 'rq4'
                    ? 'red_queen_v4.bin + v4_curated_knowledge.cmkb'
                    : modelKey === 'rq'
                    ? 'red_queen_v3.bin'
                    : modelKey === 'bpe'
                    ? 'hybrid_mkb_bpe.bin'
                    : 'hybrid_mkb_lm.bin'}
                </span>
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setMessages([]);
                setLastMeta(null);
                setErrorMsg(null);
              }}
              className="whitespace-nowrap border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Reset Percakapan
            </button>
          </div>

          <div className="min-h-[340px] max-h-[480px] flex-1 space-y-4 overflow-y-auto p-5">
            {messages.length === 0 && (
              <div className="space-y-4 py-4">
                <p className="text-sm leading-relaxed text-slate-600">
                  {modelKey === 'rq4' ? (
                    <>
                      <strong>Red Queen V4.2 (RQV5 · PCE 702K)</strong> menambahkan loop penalaran kortikal{' '}
                      <strong>Predictive Coding Equilibrium (K=2)</strong> dan korpus bahasa Indonesia murni + slang/gaul + KBBI tanpa{' '}
                      <span className="font-mono">&lt;idk&gt;</span> (3.000 step, <span className="font-mono">vb_ppl=28,04</span>,{' '}
                      <span className="font-mono">gF1=0,415</span>, decode <strong>~2.377 tok/s</strong>, state konstan 213,3 KiB).
                      Jika opsi Wikipedia ID aktif dan CMKB kosong pada pertanyaan faktual, ringkasan dari{' '}
                      <span className="font-mono">id.wikipedia.org</span> diteruskan lewat{' '}
                      <span className="font-mono">--mem-override</span> langsung ke model neural (tanpa LLM eksternal).
                    </>
                  ) : modelKey === 'rq' ? (
                    <>
                      <strong>Red Queen v3</strong> berjalan 100% di CPU Rust dengan{' '}
                      <strong>4-Layer 3:1 Householder Gated DeltaNet + Bounded RoPE Window (W=256) + Neural Copy-Pointer</strong>{' '}
                      (RAM decode konstan <strong>433.6 KiB</strong> di panjang konteks berapa pun) dan indeks biner{' '}
                      <strong>MKBI 1024-bit ({status?.mkbFacts?.toLocaleString('id-ID') ?? '32.403'} fakta = 3.96 MiB)</strong>. Output neural mentah (
                      <span className="font-mono">&lt;think&gt;</span>, <span className="font-mono">&lt;idk&gt;</span>) tetap dipisahkan secara jujur dari catatan bukti MKB.
                    </>
                  ) : modelKey === 'bpe' ? (
                    <>
                      Model <strong>v2 Byte-BPE</strong> dilatih di 4 vCPU Rust pada <strong>10.22 MiB</strong> korpus terbuka (Bahasa Indonesia formal, bahasa gaul/slang, dan Inggris) dengan <strong>0 kata &lt;unk&gt;</strong>.
                    </>
                  ) : (
                    <>
                      Model pembanding <strong>v1 Word</strong> (101K parameter, 164 dialog). Coba kalimat asing seperti <em>pisang goreng</em> untuk melihat token <span className="font-mono">&lt;unk&gt;</span>.
                    </>
                  )}
                </p>
                <div className="flex flex-wrap gap-2">
                  {samples.map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => sendPrompt(p)}
                      className="border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 transition-colors hover:border-blue-400 hover:bg-blue-50 hover:text-blue-900"
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m, i) => (
              <div
                key={i}
                className={`flex flex-col ${m.role === 'usr' ? 'items-end' : 'items-start'}`}
              >
                <span className="mb-1 text-[11px] font-medium text-slate-500">
                  {m.role === 'usr'
                    ? 'Pengguna'
                    : m.modelId === 'rq4'
                    ? 'Red Queen V4.2 (PCE 702K · CMKB 1024b)'
                    : m.modelId === 'rq'
                    ? 'Red Queen v3 (O(1) Linear + MKB 1024b)'
                    : m.modelId === 'bpe'
                    ? 'Hybrid+MKB v2 (Byte-BPE)'
                    : 'Hybrid+MKB v1 (Word)'}
                </span>

                {m.role === 'bot' && m.meta?.mkbHit && (
                  <div className="mb-1.5 max-w-[88%] border border-blue-200 bg-blue-50/70 px-3.5 py-2 text-xs text-slate-800">
                    <div className="mb-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-blue-800 tabular-nums">
                      <span>
                        {m.modelId === 'rq4'
                          ? `CMKB [${m.meta.mkbProvenance || m.meta.mkbDomain}]`
                          : `MKB HIT [${m.meta.mkbDomain}]`}
                      </span>
                      {m.modelId === 'rq4' ? (
                        <span>conf={(m.meta.mkbConfidence ?? m.meta.mkbSim ?? 0).toFixed(3)}</span>
                      ) : (
                        <>
                          <span>sim={m.meta.mkbSim?.toFixed(3)}</span>
                          <span>z={m.meta.mkbZ?.toFixed(1)}</span>
                          <span>idf={m.meta.mkbIdf?.toFixed(3)}</span>
                        </>
                      )}
                    </div>
                    {m.meta.mkbFactA && (
                      <p className="leading-relaxed text-slate-900">{m.meta.mkbFactA}</p>
                    )}
                    {m.meta.webSource && (
                      <a
                        href={m.meta.webSource.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="mt-1 inline-block font-mono text-[10px] text-blue-700 underline hover:text-blue-900"
                      >
                        Sumber Wikipedia ID: {m.meta.webSource.title}
                      </a>
                    )}
                  </div>
                )}

                {m.role === 'bot' && m.meta?.thinkTrace && (
                  <div className="mb-1.5 max-w-[88%] border border-slate-300 bg-slate-100 px-3.5 py-1.5 font-mono text-xs text-slate-700">
                    <span className="text-slate-500">&lt;think&gt;</span> {m.meta.thinkTrace}{' '}
                    <span className="text-slate-500">&lt;/think&gt;</span>
                  </div>
                )}

                <div
                  className={`max-w-[88%] border px-4 py-2.5 text-sm leading-relaxed ${
                    m.role === 'usr'
                      ? 'border-blue-600 bg-blue-600 text-white'
                      : m.meta?.abstained
                      ? 'border-amber-300 bg-amber-50 font-mono text-amber-900'
                      : 'border-slate-200 bg-slate-50 text-slate-900'
                  }`}
                >
                  {m.meta?.abstained
                    ? '<idk> — model neural memilih menahan jawaban (tidak mengarang fakta)'
                    : m.text}
                </div>

                {m.role === 'bot' && m.meta && (
                  <p className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
                    {m.meta.latencyMs.toFixed(1)} ms · {m.meta.tokPerSec.toFixed(0)} tok/s · {m.meta.unknownInputTokens} &lt;unk&gt;
                    {m.meta.meanCopyGate !== undefined ? ` · p_copy=${m.meta.meanCopyGate.toFixed(2)}` : ''}
                    {m.meta.decodeStateBytes ? ` · state ${(m.meta.decodeStateBytes / 1024).toFixed(1)} KiB` : ''}
                  </p>
                )}
              </div>
            ))}

            {isSending && (
              <p className="font-mono text-xs text-slate-500">Menjalankan forward decode di Rust CPU...</p>
            )}
          </div>

          {errorMsg && (
            <div className="border-t border-rose-200 bg-rose-50 px-5 py-2.5 text-xs text-rose-700">
              {errorMsg}
            </div>
          )}

          <form
            className="flex flex-col gap-3 border-t border-slate-200 p-4 sm:flex-row"
            onSubmit={(e) => {
              e.preventDefault();
              sendPrompt();
            }}
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Uji fakta MKB, hitungan matematika, atau jebakan halusinasi..."
              aria-label="Pesan untuk model lokal"
              className="flex-1 border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
            />
            <button
              type="submit"
              disabled={isSending || !input.trim()}
              className="whitespace-nowrap bg-blue-600 px-5 py-2 text-sm font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-50"
            >
              Kirim
            </button>
          </form>
        </section>

        {/* Inspector Column */}
        <aside className="space-y-6 xl:col-span-4">
          <div className="border border-slate-200 bg-white p-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-900">Parameter Sampling</h3>
            {modelKey === 'rq4' && (
              <label className="flex items-start gap-2.5 border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={webSearch}
                  onChange={(e) => setWebSearch(e.target.checked)}
                  className="mt-0.5 accent-blue-600"
                />
                <span>
                  <span className="font-medium text-slate-900">Cari Fakta Web (Wikipedia ID)</span>
                  <br />
                  <span className="text-[11px] text-slate-500">
                    Saat CMKB kosong pada pertanyaan faktual, ambil ringkasan id.wikipedia.org ke <span className="font-mono">--mem-override</span> (tanpa LLM luar).
                  </span>
                </span>
              </label>
            )}
            <label className="block space-y-1.5 text-xs">
              <div className="flex justify-between font-mono text-slate-600">
                <span>Temperature</span>
                <span className="font-semibold text-slate-900">{temp.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1.2}
                step={0.05}
                value={temp}
                onChange={(e) => setTemp(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
            </label>
            <label className="block space-y-1.5 text-xs">
              <div className="flex justify-between font-mono text-slate-600">
                <span>Top-K Kandidat</span>
                <span className="font-semibold text-slate-900">{topK}</span>
              </div>
              <input
                type="range"
                min={1}
                max={32}
                step={1}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
            </label>
            <label className="block space-y-1.5 text-xs">
              <div className="flex justify-between font-mono text-slate-600">
                <span>Batas Token Jawab</span>
                <span className="font-semibold text-slate-900">{maxTokens}</span>
              </div>
              <input
                type="range"
                min={48}
                max={224}
                step={16}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
            </label>
            {modelKey === 'rq' && (
              <label className="flex items-start gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeHistory}
                  onChange={(e) => setIncludeHistory(e.target.checked)}
                  className="mt-0.5 accent-blue-600"
                />
                <span>
                  Sertakan riwayat giliran ke konteks{' '}
                  <span className="text-slate-400">(eksperimental; default nonaktif agar sesuai audit S₀=0)</span>
                </span>
              </label>
            )}
          </div>

          {modelKey === 'rq' && status?.evalSummary && (
            <div className="border border-slate-200 bg-white p-5 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">
                Audit Anti-Halusinasi &amp; Penalaran (Zero-Leakage)
              </h3>
              <div className="space-y-2 font-mono text-xs tabular-nums">
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">MKB Trap False-Pos</span>
                  <span className="font-semibold text-emerald-700">
                    {(status.evalSummary.mkbTrapFalsePositive * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">Empty-Mem Abstain</span>
                  <span className="font-semibold text-slate-900">
                    {(status.evalSummary.emptyMemAbstain * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">Unanswerable Abstain</span>
                  <span className="font-semibold text-slate-900">
                    {(status.evalSummary.unanswerableAbstain * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">Wrong-Mem Abstain</span>
                  <span className="font-semibold text-slate-900">
                    {(status.evalSummary.wrongMemAbstain * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">Neural Copy F1</span>
                  <span className="font-semibold text-emerald-700">
                    {status.evalSummary.answerableF1.toFixed(3)}
                  </span>
                </div>
                {status.evalSummary.answerableExact !== undefined && (
                  <div className="flex justify-between border-b border-slate-100 pb-1.5">
                    <span className="text-slate-600">Neural Copy Exact</span>
                    <span className="font-semibold text-emerald-700">
                      {(status.evalSummary.answerableExact * 100).toFixed(1)}%
                    </span>
                  </div>
                )}
                <div className="flex justify-between">
                  <span className="text-slate-600">CoT Exact (Zero-Leak)</span>
                  <span className="font-semibold text-blue-700">
                    {(status.evalSummary.reasoningCotExact * 100).toFixed(1)}%
                  </span>
                </div>
                {status.evalSummary.cotBreakdown && (
                  <div className="flex flex-wrap gap-x-2 gap-y-0.5 border-t border-slate-100 pt-1.5 text-[11px] text-slate-600">
                    {Object.entries(status.evalSummary.cotBreakdown).map(([k, v]) => (
                      <span key={k} className="whitespace-nowrap">
                        {k} {(Number(v) * 100).toFixed(0)}%
                      </span>
                    ))}
                  </div>
                )}
              </div>
              {status.evalSummary.auditNote && (
                <p className="border-t border-slate-100 pt-2 text-[11px] leading-relaxed text-slate-500">
                  {status.evalSummary.auditNote}
                </p>
              )}
            </div>
          )}

          {modelKey === 'bpe' && (
            <div className="border border-slate-200 bg-white p-5 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">Evaluasi Terstratifikasi (Held-out)</h3>
              <div className="space-y-2 font-mono text-xs tabular-nums">
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">Indonesia Formal</span>
                  <span className="font-semibold text-slate-900">
                    {status?.valIdFormalLoss?.toFixed(3) ?? '—'} (PPL {status?.valIdFormalPpl?.toFixed(1) ?? '—'})
                  </span>
                </div>
                <div className="flex justify-between border-b border-slate-100 pb-1.5">
                  <span className="text-slate-600">Indonesia Gaul/Slang</span>
                  <span className="font-semibold text-slate-900">
                    {status?.valIdSlangLoss?.toFixed(3) ?? '—'} (PPL {status?.valIdSlangPpl?.toFixed(1) ?? '—'})
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Inggris (EN)</span>
                  <span className="font-semibold text-slate-900">
                    {status?.valEnLoss?.toFixed(3) ?? '—'} (PPL {status?.valEnPpl?.toFixed(1) ?? '—'})
                  </span>
                </div>
              </div>
            </div>
          )}

          {lastMeta?.promptTokens && lastMeta.promptTokens.length > 0 && (
            <div className="border border-slate-200 bg-white p-5 space-y-2.5">
              <h3 className="text-sm font-semibold text-slate-900">
                Tokenisasi Subword {modelKey === 'rq' ? '(Atomic Digits · 0 <unk>)' : 'Byte-BPE (0 <unk>)'}
              </h3>
              <div className="flex flex-wrap gap-1 font-mono text-[11px]">
                {lastMeta.promptTokens.map((t, idx) => (
                  <span
                    key={`${t}-${idx}`}
                    className="border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-slate-800 whitespace-pre"
                  >
                    {t}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="border border-slate-200 bg-white p-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-900">Inspektor Probabilitas Token Pertama</h3>
            {!lastMeta ? (
              <p className="text-xs text-slate-500">
                Kirim pesan untuk melihat 5 kandidat token tertinggi dari lapisan output.
              </p>
            ) : lastMeta.top5FirstToken.length === 0 ? (
              <p className="text-xs text-slate-500">
                Mode v4 menampilkan jejak penalaran CMKB v1 langsung di kotak obrolan; ekspor logits top-5 belum diaktifkan pada runner v4.
              </p>
            ) : (
              <div className="space-y-2.5">
                {lastMeta.top5FirstToken.map((cand, idx) => (
                  <div key={`${cand.token}-${idx}`} className="space-y-1">
                    <div className="flex justify-between font-mono text-xs tabular-nums">
                      <span className="font-medium text-slate-900 whitespace-pre">{fmtTokenLabel(cand.token)}</span>
                      <span className="text-slate-600">{(cand.prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-2 w-full bg-slate-100">
                      <div
                        className="h-full bg-blue-600"
                        style={{ width: `${Math.max(2, cand.prob * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="border border-slate-200 bg-white p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">Sidik Kode Biner MKB (64-bit Aktif)</h3>
            {!lastMeta ? (
              <p className="text-xs text-slate-500">
                Menampilkan pola 64-bit bipolar dari bottleneck STE saat giliran dimulai.
              </p>
            ) : !lastMeta.mkbSignature64 ? (
              <p className="text-xs text-slate-500">
                Mode v4 memakai representasi CMKB 1024-bit (4 sub-ruang) dengan provenans & kepercayaan Beta-Bernoulli di setiap balasan.
              </p>
            ) : (
              <div className="space-y-2">
                <div className="flex flex-wrap gap-px" aria-label="Pola kode biner MKB aktif">
                  {lastMeta.mkbSignature64.split('').map((b, i) => (
                    <span
                      key={i}
                      className={`inline-block h-4 w-1.5 ${b === '1' ? 'bg-slate-900' : 'bg-slate-200'}`}
                    />
                  ))}
                </div>
                <p className="break-all font-mono text-[10px] text-slate-500">{lastMeta.mkbSignature64}</p>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Scientific Ablation Strip: Red Queen O(1) vs Transformer O(T) */}
      {modelKey === 'rq' && rqBench?.bench && (
        <section className="border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Bukti Ilmiah Ablasi: Red Queen O(1) vs Transformer O(T) (R4, Rust Release)
              </h3>
              <p className="text-xs text-slate-500">
                Householder Gated DeltaNet (β ∈ (0,2)) mengeliminasi Softmax Attention dan KV cache kuadratik.
              </p>
            </div>
            <span className="font-mono text-[11px] text-slate-500">
              grad check: 4.95e-9 .. 2.85e-8
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] border-collapse text-left font-mono text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                  <th className="py-2 pr-4 font-medium">Arsitektur</th>
                  <th className="py-2 pr-4 font-medium">RAM @ T=16K</th>
                  <th className="py-2 pr-4 font-medium">Parity OOD (L=32)</th>
                  <th className="py-2 pr-4 font-medium">1-Hop QA</th>
                  <th className="py-2 pr-4 font-medium">CoT 2-Hop</th>
                  <th className="py-2 font-medium">Halluc Rate</th>
                </tr>
              </thead>
              <tbody>
                {rqBench.bench.multihopReasoning.map((row) => {
                  const mem = rqBench.bench?.memoryScaling.find((m) => m.arch === row.arch);
                  const mem16k = mem?.points.find((p) => p.ctx === 16384)?.stateBytes ?? 0;
                  const par = rqBench.bench?.parityOod.find((p) => p.arch === row.arch);
                  const isRq = row.arch === 'rq_pure_linear';
                  return (
                    <tr
                      key={row.arch}
                      className={`border-b border-slate-100 ${isRq ? 'bg-blue-50/50 font-semibold text-slate-900' : 'text-slate-700'}`}
                    >
                      <td className="py-2 pr-4">{ARCH_LABEL[row.arch] ?? row.arch}</td>
                      <td className="py-2 pr-4">{fmtBytes(mem16k)}</td>
                      <td className={`py-2 pr-4 ${par && par.accLen32 >= 0.99 ? 'text-emerald-700' : ''}`}>
                        {par ? par.accLen32.toFixed(3) : '—'}
                      </td>
                      <td className="py-2 pr-4">{row.acc1Hop.toFixed(3)}</td>
                      <td className="py-2 pr-4">{row.acc2HopCot.toFixed(3)}</td>
                      <td className="py-2">{row.hallucRate.toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Real Empirical Training Curve */}
      {status?.history && status.history.length >= 2 && (
        <section className="border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Kurva Pelatihan Nyata —{' '}
                {modelKey === 'rq4'
                  ? `Red Queen v4 (3L Hybrid + CMKB v1, ${status.totalSteps?.toLocaleString('id-ID')} step)`
                  : modelKey === 'rq'
                  ? `Red Queen v3 (4L 3:1 Hybrid O(1), ${status.totalSteps?.toLocaleString('id-ID')} step, zero-leakage)`
                  : modelKey === 'bpe'
                  ? 'v2 Byte-BPE (3.500 step, 1.79M token)'
                  : 'v1 Word (45 epoch)'}
              </h3>
              <p className="text-xs text-slate-500">
                Garis biru solid: validation loss (disjoint). Garis abu putus-putus: train loss.
              </p>
            </div>
            {(modelKey === 'rq4' || modelKey === 'rq' || modelKey === 'bpe') && (
              <p className="font-mono text-xs tabular-nums text-slate-700">
                PPL:{' '}
                {modelKey === 'rq4' ? '76.5' : modelKey === 'rq' ? '209.7' : '1038.4'} →{' '}
                <span className="font-semibold text-blue-700">{status.bestValPpl?.toFixed(1) ?? '—'}</span>
              </p>
            )}
          </div>
          <LossCurveSvg history={status.history} />
        </section>
      )}
    </div>
  );
}
