import { useEffect, useState } from 'react';

type ModelKey = 'bpe' | 'word';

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
  history?: HistoryPoint[];
}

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

export function ChatView() {
  const [modelKey, setModelKey] = useState<ModelKey>('bpe');
  const [status, setStatus] = useState<LmStatus | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [temp, setTemp] = useState(0.65);
  const [topK, setTopK] = useState(20);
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

  function switchModel(next: ModelKey) {
    if (next === modelKey) return;
    setModelKey(next);
    setMessages([]);
    setLastMeta(null);
    setErrorMsg(null);
    if (next === 'bpe') {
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
          maxTokens: 40,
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
      };
      setMessages([...nextHistory, { role: 'bot', text: json.reply || '(kosong)', modelId: modelKey, meta }]);
      setLastMeta(meta);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menjalankan inferensi lokal.');
    } finally {
      setIsSending(false);
    }
  }

  const samples = modelKey === 'bpe' ? SAMPLE_PROMPTS_BPE : SAMPLE_PROMPTS_WORD;

  return (
    <div className="space-y-8">
      {/* Model Selector + Honest Status Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex border border-slate-300 bg-white">
          <button
            type="button"
            onClick={() => switchModel('bpe')}
            className={`whitespace-nowrap px-4 py-2 text-xs font-medium transition-colors ${
              modelKey === 'bpe'
                ? 'bg-slate-900 text-white'
                : 'text-slate-700 hover:bg-slate-50'
            }`}
          >
            v2 Byte-BPE (364K · ID+Slang+EN)
          </button>
          <button
            type="button"
            onClick={() => switchModel('word')}
            className={`whitespace-nowrap border-l border-slate-300 px-4 py-2 text-xs font-medium transition-colors ${
              modelKey === 'word'
                ? 'bg-slate-900 text-white'
                : 'text-slate-700 hover:bg-slate-50'
            }`}
          >
            v1 Word (101K · 164 Dialog ID)
          </button>
        </div>
        <p className="font-mono text-xs text-slate-600">
          {modelKey === 'bpe'
            ? '3 Layer: DeltaNet + RoPE Attn + DeltaNet · MKB 64-bit STE · 0 <unk>'
            : '2 Layer: DeltaNet + Causal Attn · MKB 64-bit STE · Pembanding v1'}
        </p>
      </div>

      <section className="grid grid-cols-1 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Checkpoint Aktif</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.params ? status.params.toLocaleString('id-ID') : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">params</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {status?.ckptBytes
              ? `${(status.ckptBytes / 1024).toFixed(0)} KB FP32 · ${(Number(status.q4EstBytes) / 1024).toFixed(0)} KB Q4`
              : 'Memuat...'}
          </p>
        </div>
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Kosakata & Korpus</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.vocab ? status.vocab.toLocaleString('id-ID') : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">
              {modelKey === 'bpe' ? 'byte-BPE' : 'kata'}
            </span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {modelKey === 'bpe' && status?.trainCorpusBytes
              ? `${(status.trainCorpusBytes / (1024 * 1024)).toFixed(2)} MB · ${status.trainCorpusLines?.toLocaleString('id-ID')} baris`
              : '164 dialog kurasi lokal'}
          </p>
        </div>
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Validasi {modelKey === 'bpe' ? '(48-win, Disjoint)' : '(Held-out)'}</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.valLoss !== undefined ? status.valLoss.toFixed(3) : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">
              PPL {status?.valPpl ? status.valPpl.toFixed(1) : '—'}
            </span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-amber-700">
            {modelKey === 'bpe' && status?.bpb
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
              : modelKey === 'bpe' && status?.totalTokensSeen
              ? `Latih ${((status.totalTokensSeen ?? 0) / 1_000_000).toFixed(2)}M token`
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
                  {modelKey === 'bpe' ? 'hybrid_mkb_bpe.bin' : 'hybrid_mkb_lm.bin'}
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

          <div className="min-h-[320px] max-h-[420px] flex-1 space-y-4 overflow-y-auto p-5">
            {messages.length === 0 && (
              <div className="space-y-4 py-4">
                <p className="text-sm leading-relaxed text-slate-600">
                  {modelKey === 'bpe' ? (
                    <>
                      Model <strong>v2 Byte-BPE</strong> dilatih di 4 vCPU Rust pada <strong>10.71 MB</strong> korpus terbuka (Bahasa Indonesia formal, bahasa gaul/slang, dan Inggris) dengan <strong>0 kata &lt;unk&gt;</strong>. Secara jujur: model 364K parameter ini sudah memisahkan bahasa dan struktur kalimat, tetapi <strong>belum mencapai kefasihan faktual manusia</strong> karena batas skala CPU.
                    </>
                  ) : (
                    <>
                      Model pembanding <strong>v1 Word</strong> (101K parameter, 164 dialog). Coba kalimat asing seperti <em>pisang goreng</em> untuk melihat token <span className="font-mono">&lt;unk&gt;</span> yang kini dieliminasi di v2 Byte-BPE.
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
                    : m.modelId === 'bpe'
                    ? 'Hybrid+MKB v2 (Byte-BPE)'
                    : 'Hybrid+MKB v1 (Word)'}
                </span>
                <div
                  className={`max-w-[85%] border px-4 py-2.5 text-sm leading-relaxed ${
                    m.role === 'usr'
                      ? 'border-blue-600 bg-blue-600 text-white'
                      : 'border-slate-200 bg-slate-50 text-slate-900'
                  }`}
                >
                  {m.text}
                </div>
                {m.role === 'bot' && m.meta && (
                  <p className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
                    {m.meta.latencyMs.toFixed(1)} ms · {m.meta.tokPerSec.toFixed(0)} tok/s · {m.meta.unknownInputTokens} &lt;unk&gt;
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
              placeholder="Tulis pesan Indonesia, slang/gaul, atau Inggris..."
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
          </div>

          {modelKey === 'bpe' && (
            <div className="border border-slate-200 bg-white p-5 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">
                Evaluasi Terstratifikasi (Held-out)
              </h3>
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
                Tokenisasi Subword Byte-BPE (0 &lt;unk&gt;)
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
            <h3 className="text-sm font-semibold text-slate-900">
              Inspektor Probabilitas Token Pertama
            </h3>
            {!lastMeta ? (
              <p className="text-xs text-slate-500">
                Kirim pesan untuk melihat 5 kandidat token tertinggi dari lapisan softmax.
              </p>
            ) : (
              <div className="space-y-2.5">
                {lastMeta.top5FirstToken.map((cand, idx) => (
                  <div key={`${cand.token}-${idx}`} className="space-y-1">
                    <div className="flex justify-between font-mono text-xs tabular-nums">
                      <span className="font-medium text-slate-900 whitespace-pre">{cand.token}</span>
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
            <h3 className="text-sm font-semibold text-slate-900">
              Sidik Kode Biner MKB (64-bit Aktif)
            </h3>
            {!lastMeta ? (
              <p className="text-xs text-slate-500">
                Menampilkan pola 64-bit bipolar dari bottleneck STE saat giliran dimulai.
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
                <p className="break-all font-mono text-[10px] text-slate-500">
                  {lastMeta.mkbSignature64}
                </p>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Real Empirical Training Curve */}
      {status?.history && status.history.length >= 2 && (
        <section className="border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Kurva Pelatihan Nyata — {modelKey === 'bpe' ? 'v2 Byte-BPE (3.500 step, 1.79M token)' : 'v1 Word (45 epoch)'}
              </h3>
              <p className="text-xs text-slate-500">
                Garis biru solid: validation loss (disjoint). Garis abu putus-putus: train loss.
              </p>
            </div>
            {modelKey === 'bpe' && (
              <p className="font-mono text-xs tabular-nums text-slate-700">
                PPL: 1038.4 → <span className="font-semibold text-blue-700">{status.bestValPpl?.toFixed(1) ?? '26.9'}</span>
              </p>
            )}
          </div>
          <LossCurveSvg history={status.history} />
        </section>
      )}
    </div>
  );
}
