import { useEffect, useState } from 'react';

interface ChatMessage {
  role: 'usr' | 'bot';
  text: string;
  meta?: {
    latencyMs: number;
    tokPerSec: number;
    unknownInputTokens: number;
    mkbSignature64: string;
    top5FirstToken: Array<{ token: string; prob: number }>;
  };
}

interface LmStatus {
  exists: boolean;
  vocab?: number;
  dModel?: number;
  params?: number;
  ckptBytes?: number;
  q4EstBytes?: number;
  epochs?: number;
  trainLoss?: number;
  valLoss?: number;
  valPpl?: number;
  history?: Array<{ epoch: number; trainLoss: number; valLoss: number; valPpl: number }>;
}

const SAMPLE_PROMPTS = [
  'halo apa kabar ?',
  'apa itu mkb ?',
  'jelaskan tentang kucing',
  'apa bedanya transformer dan deltanet ?',
  'kamu suka makan pisang goreng tidak ?',
];

export function ChatView() {
  const [status, setStatus] = useState<LmStatus | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [temp, setTemp] = useState(0.15);
  const [topK, setTopK] = useState(5);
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
        unknownInputTokens: json.unknownInputTokens,
        mkbSignature64: json.mkbSignature64,
        top5FirstToken: json.top5FirstToken ?? [],
      };
      setMessages([...nextHistory, { role: 'bot', text: json.reply || '(kosong)', meta }]);
      setLastMeta(meta);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal menjalankan inferensi lokal.');
    } finally {
      setIsSending(false);
    }
  }

  return (
    <div className="space-y-8">
      {/* Honest Model Status Strip */}
      <section className="grid grid-cols-1 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Checkpoint Aktif</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.params ? status.params.toLocaleString('id-ID') : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">params</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {status?.ckptBytes ? `${(status.ckptBytes / 1024).toFixed(1)} KB FP32 · ${(Number(status.q4EstBytes) / 1024).toFixed(1)} KB Q4` : 'Memuat...'}
          </p>
        </div>
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Kosakata (Tokenizer Lokal)</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.vocab ? status.vocab.toLocaleString('id-ID') : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">token</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">Tanpa API luar / tanpa template</p>
        </div>
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Loss Latih vs Validasi</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {status?.trainLoss !== undefined ? status.trainLoss.toFixed(2) : '—'}
            <span className="mx-1.5 text-xs font-normal text-slate-400">/</span>
            {status?.valLoss !== undefined ? status.valLoss.toFixed(2) : '—'}
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-amber-700">
            Val PPL: {status?.valPpl ? status.valPpl.toFixed(1) : '—'} (domain sempit)
          </p>
        </div>
        <div className="bg-white p-4">
          <p className="text-xs text-slate-500">Sampling Terakhir</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-900">
            {lastMeta ? lastMeta.tokPerSec.toFixed(0) : '—'}
            <span className="ml-1.5 text-xs font-normal text-slate-500">tok/s</span>
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            {lastMeta ? `Latensi ${lastMeta.latencyMs.toFixed(1)} ms di CPU` : 'Belum ada inferensi'}
          </p>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-8 xl:grid-cols-12">
        {/* Chat Column */}
        <section className="flex flex-col border border-slate-200 bg-white xl:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Uji Obrolan Langsung — Bobot Hybrid DeltaNet + Attention + MKB
              </h2>
              <p className="text-xs text-slate-500">
                Setiap kata diprediksi dari checkpoint lokal <span className="font-mono">hybrid_mkb_lm.bin</span>.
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

          <div className="min-h-[340px] max-h-[440px] flex-1 space-y-4 overflow-y-auto p-5">
            {messages.length === 0 && (
              <div className="space-y-4 py-6">
                <p className="text-sm text-slate-600">
                  Coba ajukan pertanyaan dalam domain riset/kucing/AI, atau uji kalimat asing (seperti <em>pisang goreng</em>) untuk melihat secara jujur bagaimana model kecil 101K parameter bereaksi saat menemui kata <span className="font-mono">&lt;unk&gt;</span>.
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
                  {m.role === 'usr' ? 'Pengguna' : 'Model Hybrid+MKB'}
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
                    {m.meta.latencyMs.toFixed(1)} ms · {m.meta.tokPerSec.toFixed(0)} tok/s
                    {m.meta.unknownInputTokens > 0 && (
                      <span className="ml-2 font-semibold text-amber-700">
                        ▲ {m.meta.unknownInputTokens} kata asing (&lt;unk&gt;)
                      </span>
                    )}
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
              placeholder="Tulis pesan untuk diuji oleh model lokal..."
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
                max={12}
                step={1}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
            </label>
          </div>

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
                {lastMeta.top5FirstToken.map((cand) => (
                  <div key={cand.token} className="space-y-1">
                    <div className="flex justify-between font-mono text-xs tabular-nums">
                      <span className="font-medium text-slate-900">{cand.token}</span>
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
                Menampilkan pola 64-bit bipolar yang keluar dari bottleneck STE saat giliran dimulai.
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
    </div>
  );
}
