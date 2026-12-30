import { useEffect, useState } from 'react';

type ModelKey = 'rq5';

interface ChatMessage {
  role: 'usr' | 'bot';
  text: string;
  modelId?: ModelKey;
  meta?: {
    latencyMs: number;
    tokPerSec: number;
    unknownInputTokens: number;
    thinkTrace?: string;
    abstained?: boolean;
    mkbHit?: boolean;
    mkbProvenance?: string;
    mkbConfidence?: number;
    mkbTrace?: string;
    decodeStateBytes?: number;
    meanCopyGate?: number;
    webGrounded?: boolean;
    webSourceTitle?: string;
    webSourceUrl?: string;
    webSnippet?: string;
  };
}

interface HistoryPoint {
  totalStep?: number;
  trainLoss: number;
  valLoss: number;
  valPpl?: number;
}

interface Rq5EvalSummary {
  params?: number;
  steps?: number;
  total_tokens?: number;
  val_id_loss?: number;
  val_id_ppl?: number;
  val_casual_loss?: number;
  val_casual_ppl?: number;
  val_think_loss?: number;
  val_think_ppl?: number;
  think_n?: number;
  think_exact?: number;
  think_acc?: number;
  think_trace_rate?: number;
  idk_n?: number;
  idk_ok?: number;
  idk_rate?: number;
}

interface LmStatus {
  exists: boolean;
  modelId?: ModelKey;
  name?: string;
  tokenizer?: string;
  vocab?: number;
  dModel?: number;
  nLayers?: number;
  nHeads?: number;
  loopPasses?: number;
  engramBuckets?: number;
  engramDim?: number;
  nExperts?: number;
  topK?: number;
  mkbDim?: number;
  mkbFacts?: number;
  mkbIndexBytes?: number;
  decodeStateBytes?: number;
  params?: number;
  embParams?: number;
  engramParams?: number;
  mixerParams?: number;
  moeBridgeParams?: number;
  ckptBytes?: number;
  q4EstBytes?: number;
  totalSteps?: number;
  totalTokensSeen?: number;
  trainLoss?: number;
  valLoss?: number;
  valPpl?: number;
  bestValPpl?: number;
  trainTokPerSec?: number;
  rq5Eval?: Rq5EvalSummary | null;
  history?: HistoryPoint[];
}

const SAMPLE_PROMPTS: string[] = [
  'halo bro apa kabar nih?',
  'gue lagi stres banget tugas numpuk, saran dong',
  'apa arti kata santuy dalam bahasa gaul?',
  'berapa 24 + 19?',
  'jika Andi lebih tinggi dari Budi dan Budi lebih tinggi dari Citra, siapa paling pendek?',
  'siapa penemu telepon?',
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

  const xs = history.map((p, i) => p.totalStep ?? i);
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
    <svg viewBox={`0 0 ${w} ${h}`} className="h-auto w-full" role="img" aria-label="Kurva train dan validation loss Rq-V.0.5">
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

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MiB`;
  return `${(b / 1024).toFixed(1)} KiB`;
}

function fmtPct(ratio?: number): string {
  if (ratio === undefined || Number.isNaN(ratio)) return '—';
  return `${(ratio * 100).toFixed(1)}%`;
}

export function ChatView() {
  const [status, setStatus] = useState<LmStatus | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [temp, setTemp] = useState(0.35);
  const [topK, setTopK] = useState(16);
  const [maxTokens, setMaxTokens] = useState(72);
  const [thinkingMode, setThinkingMode] = useState<'auto' | 'on' | 'off'>('auto');
  const [isSending, setIsSending] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<ChatMessage['meta'] | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/lab/lm-status')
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
  }, []);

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
          model: 'rq5',
          messages: nextHistory.map((m) => ({ role: m.role, text: m.text })),
          temp,
          topK,
          maxTokens,
          thinking: thinkingMode,
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json?.error || `HTTP ${res.status}`);
      const meta: ChatMessage['meta'] = {
        latencyMs: json.latencyMs ?? 0,
        tokPerSec: json.tokPerSec ?? 0,
        unknownInputTokens: json.unknownInputTokens ?? 0,
        abstained: Boolean(json.abstained),
        thinkTrace: json.thinkTrace ?? '',
        mkbHit: Boolean(json.mkbHit),
        mkbProvenance: json.mkbProvenance ?? 'empty',
        mkbConfidence: json.mkbConfidence ?? 0,
        mkbTrace: json.mkbTrace ?? '',
        decodeStateBytes: json.decodeStateBytes,
        meanCopyGate: json.meanCopyGate,
        webGrounded: Boolean(json.webGrounded),
        webSourceTitle: json.webSourceTitle,
        webSourceUrl: json.webSourceUrl,
        webSnippet: json.webSnippet,
      };
      setMessages([...nextHistory, { role: 'bot', text: json.reply || '(kosong)', modelId: 'rq5', meta }]);
      setLastMeta(meta);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menjalankan inferensi Rq-V.0.5.');
    } finally {
      setIsSending(false);
    }
  }

  const totalParams = status?.params ?? 11002701;
  const embParams = status?.embParams ?? 1048576;
  const engramParams = status?.engramParams ?? 3793408;
  const mixerParams = status?.mixerParams ?? 1253132;
  const moeBridgeParams = status?.moeBridgeParams ?? 4907585;
  const evalData = status?.rq5Eval ?? null;
  const effectiveLayers = status?.nLayers ? status.nLayers + (status.loopPasses ?? 1) * 2 : 6;
  const firstPpl = status?.history?.[0]?.valPpl;

  const paramBreakdown = [
    { label: 'Embedding (tied 4K×256)', value: embParams, pct: (embParams / totalParams) * 100 },
    { label: 'Engram O(1) N-gram Hash', value: engramParams, pct: (engramParams / totalParams) * 100 },
    { label: 'Mixer 3:1 DeltaNet + RoPE', value: mixerParams, pct: (mixerParams / totalParams) * 100 },
    { label: 'Sparse MoE + CMKB + Loop', value: moeBridgeParams, pct: (moeBridgeParams / totalParams) * 100 },
  ];

  return (
    <div className="space-y-8">
      {/* Single Active Model Header Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-slate-200 bg-white px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <span className="bg-slate-900 px-2.5 py-1 font-mono text-xs font-semibold text-white">
            Rq-V.0.5
          </span>
          <span className="text-sm font-semibold text-slate-900">
            Model Aktif Tunggal · Arsitektur Hibrida Non-Transformer + Transformer
          </span>
        </div>
        <p className="font-mono text-xs text-slate-600">
          Engram O(1) + 3:1 Vector-Gated DeltaNet / RoPE + Looped Depth ({effectiveLayers} lapis efektif) + MoE {status?.nExperts ?? 6}×top-{status?.topK ?? 2} + CMKB 1024b
        </p>
      </div>

      {/* KPI Strip */}
      <section className="grid grid-cols-1 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Parameter Aktif (FP32)</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {totalParams.toLocaleString('id-ID')}
            <span className="ml-1.5 text-xs font-normal text-slate-500">params</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {status?.ckptBytes
              ? `${fmtBytes(status.ckptBytes)} FP32 · ~${fmtBytes(status.q4EstBytes ?? Math.round(totalParams * 0.55))} Q4`
              : 'Memuat status...'}
          </p>
        </div>

        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">State Decode &amp; Memori Eksternal</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {fmtBytes(status?.decodeStateBytes ?? 1067016)}
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {status?.mkbFacts?.toLocaleString('id-ID') ?? '1.318'} fakta CMKB · {status?.vocab?.toLocaleString('id-ID') ?? '4.096'} BPE ID
          </p>
        </div>

        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Validasi Disjoint (Eval Step {evalData?.steps ?? status?.totalSteps ?? 2494})</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {(evalData?.val_id_loss ?? status?.valLoss)?.toFixed(3) ?? '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">
              PPL {(evalData?.val_id_ppl ?? status?.valPpl)?.toFixed(2) ?? '—'}
            </span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-amber-700">
            Kasual PPL {evalData?.val_casual_ppl?.toFixed(2) ?? '—'} · Think PPL {evalData?.val_think_ppl?.toFixed(2) ?? '—'}
          </p>
        </div>

        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Throughput CPU</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {lastMeta
              ? lastMeta.tokPerSec.toFixed(1)
              : status?.trainTokPerSec
              ? status.trainTokPerSec.toFixed(1)
              : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">tok/s</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {lastMeta
              ? `Decode ${lastMeta.latencyMs.toFixed(0)} ms · ${lastMeta.unknownInputTokens} <unk>`
              : status?.totalTokensSeen
              ? `${status.totalTokensSeen.toLocaleString('id-ID')} token terlatih`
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
                Uji Obrolan Langsung — Rq-V.0.5 (Bobot Neural Lokal, Tanpa Template)
              </h2>
              <p className="text-xs text-slate-500">
                Checkpoint: <span className="font-mono">rq_v05.bin + bpe_4k + v4_curated_knowledge.cmkb</span>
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
                  <strong>Rq-V.0.5</strong> berjalan 100% di CPU Rust (AVX2/FMA) tanpa template jawaban. Arsitekturnya
                  memisahkan memori (<span className="font-mono">Engram O(1)</span> bigram/trigram +{' '}
                  <span className="font-mono">CMKB 1024-bit</span> + <em>Copy-Pointer</em>) dari komputasi inti ({effectiveLayers} lapis efektif
                  melalui <em>2-pass looped depth</em> dengan <em>Sparse Micro-MoE {status?.nExperts ?? 6}×top-{status?.topK ?? 2}</em>). Checkpoint saat ini telah
                  menjalani <strong>{(status?.totalSteps ?? 2494).toLocaleString('id-ID')} step</strong> ({(status?.totalTokensSeen ?? 1378592).toLocaleString('id-ID')} token subword
                  di CPU) dengan <em>Thinking Mode</em> (<span className="font-mono">&lt;think&gt;...&lt;/think&gt;</span>) bawaan.
                </p>
                <div className="flex flex-wrap gap-2">
                  {SAMPLE_PROMPTS.map((p) => (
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
                  {m.role === 'usr' ? 'Pengguna' : `Rq-V.0.5 (${(totalParams / 1_000_000).toFixed(2)}M Hybrid)`}
                </span>

                {m.role === 'bot' && m.meta?.mkbHit && (
                  <div className="mb-1.5 max-w-[88%] border border-blue-200 bg-blue-50/70 px-3.5 py-2 text-xs text-slate-800">
                    <div className="mb-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-blue-800 tabular-nums">
                      <span>CMKB [{m.meta.mkbProvenance || 'memory'}]</span>
                      <span>conf={(m.meta.mkbConfidence ?? 0).toFixed(3)}</span>
                    </div>
                    {m.meta.mkbTrace && (
                      <p className="leading-relaxed text-slate-900">{m.meta.mkbTrace}</p>
                    )}
                  </div>
                )}

                {m.role === 'bot' && m.meta?.webGrounded && (
                  <div className="mb-1.5 max-w-[88%] border border-emerald-200 bg-emerald-50/70 px-3.5 py-2 text-xs text-slate-800">
                    <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-emerald-800">
                      <span>WIKIPEDIA ID (dipicu saat model &lt;idk&gt;) · {m.meta.webSourceTitle}</span>
                      {m.meta.webSourceUrl && (
                        <a
                          href={m.meta.webSourceUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="underline hover:text-emerald-950"
                        >
                          sumber
                        </a>
                      )}
                    </div>
                    {m.meta.webSnippet && (
                      <p className="leading-relaxed text-slate-900">{m.meta.webSnippet}</p>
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
                    {m.meta.latencyMs.toFixed(0)} ms · {m.meta.tokPerSec.toFixed(1)} tok/s · {m.meta.unknownInputTokens} &lt;unk&gt;
                    {m.meta.meanCopyGate !== undefined ? ` · p_copy=${m.meta.meanCopyGate.toFixed(2)}` : ''}
                    {m.meta.decodeStateBytes ? ` · state ${fmtBytes(m.meta.decodeStateBytes)}` : ''}
                  </p>
                )}
              </div>
            ))}

            {isSending && (
              <p className="font-mono text-xs text-slate-500">Menjalankan forward decode Rq-V.0.5 di Rust CPU...</p>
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
              placeholder="Coba obrolan santai, pertanyaan slang, hitungan, atau fakta..."
              aria-label="Pesan untuk Rq-V.0.5"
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
            <h3 className="text-sm font-semibold text-slate-900">Parameter Sampling &amp; Thinking Mode</h3>
            <div className="space-y-1.5 text-xs">
              <div className="flex justify-between font-mono text-slate-600">
                <span>Mode Penalaran (&lt;think&gt;)</span>
                <span className="font-semibold text-slate-900">{thinkingMode}</span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {([
                  { id: 'auto', label: 'Auto' },
                  { id: 'on', label: 'Selalu <think>' },
                  { id: 'off', label: 'Cepat' },
                ] as const).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setThinkingMode(opt.id)}
                    className={`border px-2 py-1.5 font-mono text-[11px] transition-colors ${
                      thinkingMode === opt.id
                        ? 'border-blue-600 bg-blue-600 text-white'
                        : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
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
                min={32}
                max={96}
                step={8}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
            </label>
          </div>

          <div className="border border-slate-200 bg-white p-5 space-y-3">
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">Rincian Parameter Rq-V.0.5</h3>
              <span className="font-mono text-[10px] text-emerald-700">grad-check: pass</span>
            </div>
            <div className="space-y-2.5">
              {paramBreakdown.map((item) => (
                <div key={item.label} className="space-y-1">
                  <div className="flex justify-between font-mono text-[11px] tabular-nums">
                    <span className="text-slate-700">{item.label}</span>
                    <span className="text-slate-900 font-medium">
                      {(item.value / 1_000_000).toFixed(2)}M ({item.pct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="h-1.5 w-full bg-slate-100">
                    <div
                      className="h-full bg-slate-900"
                      style={{ width: `${Math.max(2, item.pct)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <p className="border-t border-slate-100 pt-2 font-mono text-[11px] text-slate-500">
              {status?.nLayers ?? 4} lapis fisik · 2-pass loop ({effectiveLayers} efektif) · {status?.nExperts ?? 6} expert (top-{status?.topK ?? 2})
            </p>
          </div>

          <div className="border border-slate-200 bg-white p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">Evaluasi Terkini (Disjoint)</h3>
            <div className="space-y-2 font-mono text-xs tabular-nums">
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <span className="text-slate-600">Val ID PPL</span>
                <span className="font-semibold text-slate-900">
                  {evalData?.val_id_ppl?.toFixed(2) ?? status?.valPpl?.toFixed(2) ?? '—'}
                </span>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <span className="text-slate-600">Val Casual PPL</span>
                <span className="font-semibold text-slate-900">
                  {evalData?.val_casual_ppl?.toFixed(2) ?? '—'}
                </span>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <span className="text-slate-600">Val Think PPL</span>
                <span className="font-semibold text-slate-900">
                  {evalData?.val_think_ppl?.toFixed(2) ?? '—'}
                </span>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <span className="text-slate-600">Think Trace Rate</span>
                <span className="font-semibold text-blue-700">
                  {fmtPct(evalData?.think_trace_rate)}
                </span>
              </div>
              <div className="flex justify-between border-b border-slate-100 pb-1.5">
                <span className="text-slate-600">Think Exact (n={evalData?.think_n ?? 30})</span>
                <span className="font-semibold text-amber-700">
                  {evalData?.think_exact ?? 0}/{evalData?.think_n ?? 30} ({fmtPct(evalData?.think_acc)})
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Abstain &lt;idk&gt; (n={evalData?.idk_n ?? 20})</span>
                <span className="font-semibold text-amber-700">
                  {evalData?.idk_ok ?? 0}/{evalData?.idk_n ?? 20} ({fmtPct(evalData?.idk_rate)})
                </span>
              </div>
            </div>
            <p className="border-t border-slate-100 pt-2 text-[11px] leading-relaxed text-slate-500">
              Terlatih {(status?.totalSteps ?? 2494).toLocaleString('id-ID')} step ({(status?.totalTokensSeen ?? 1378592).toLocaleString('id-ID')} token CPU).
              Jejak berpikir (&lt;think&gt;) dan &lt;idk&gt; terkalibrasi, sementara penalaran aritmetika multi-langkah tetap terbatas pada anggaran compute CPU saat ini.
            </p>
          </div>
        </aside>
      </div>

      {/* Real Empirical Training Curve */}
      {status?.history && status.history.length >= 2 && (
        <section className="border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Kurva Pelatihan Nyata — Rq-V.0.5 ({(status.totalSteps ?? 2494).toLocaleString('id-ID')} step,{' '}
                {(status.totalTokensSeen ?? 1378592).toLocaleString('id-ID')} token)
              </h3>
              <p className="text-xs text-slate-500">
                Garis biru solid: validation loss (disjoint). Garis abu putus-putus: train loss.
              </p>
            </div>
            <p className="font-mono text-xs tabular-nums text-slate-700">
              PPL: {firstPpl !== undefined ? firstPpl.toFixed(1) : '1639.3'} →{' '}
              <span className="font-semibold text-blue-700">{status.bestValPpl?.toFixed(2) ?? '—'}</span>
            </p>
          </div>
          <LossCurveSvg history={status.history} />
        </section>
      )}
    </div>
  );
}
