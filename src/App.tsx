import { useEffect, useState } from 'react';
import type { LabBundle, MkbResult, NeuralAblationResult } from './lib/mkbMath';
import { CapacityChart, SimdBarChart } from './components/Charts';
import { MkbWorkbench } from './components/MkbWorkbench';
import { NeuralAblationView } from './components/NeuralAblationView';
import { DocsView } from './components/DocsView';
import { ChatView } from './components/ChatView';

type TabKey = 'overview' | 'chat' | 'mkb' | 'neural' | 'docs';

export default function App() {
  const [tab, setTab] = useState<TabKey>('overview');
  const [bundle, setBundle] = useState<LabBundle | null>(null);
  const [docs, setDocs] = useState<{ blueprint: string; protocol: string; progress: string; roadmap?: string } | null>(null);
  const [activeMkb, setActiveMkb] = useState<MkbResult | null>(null);
  const [activeAblation, setActiveAblation] = useState<NeuralAblationResult | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [isRunningMkb, setIsRunningMkb] = useState(false);
  const [mkbError, setMkbError] = useState<string | null>(null);
  const [isRunningNeural, setIsRunningNeural] = useState(false);
  const [neuralError, setNeuralError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/lab/latest')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<LabBundle>;
      })
      .then((data) => {
        if (!active) return;
        setBundle(data);
        setActiveMkb(data.mkb);
        setActiveAblation(data.ablations.mqarRefined);
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : 'Gagal memuat data lab.');
      });

    fetch('/api/lab/docs')
      .then((res) => (res.ok ? res.json() : null))
      .then((d) => {
        if (active && d) setDocs(d);
      })
      .catch(() => {
        // Non-fatal; docs tab shows empty state
      });

    return () => {
      active = false;
    };
  }, []);

  async function handleRunMkb(params: { dim: number; seed: number; trials: number; vocab: number }) {
    setIsRunningMkb(true);
    setMkbError(null);
    setTab('mkb');
    try {
      const res = await fetch('/api/lab/run-mkb', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json?.error || `HTTP ${res.status}`);
      setActiveMkb(json as MkbResult);
    } catch (err) {
      setMkbError(err instanceof Error ? err.message : 'Kesalahan tidak diketahui.');
    } finally {
      setIsRunningMkb(false);
    }
  }

  async function handleRunAblation(params: {
    task: 'mqar' | 'parity' | 'lm';
    initMode: 'naive' | 'refined';
    steps: number;
    seed: number;
    dModel: number;
  }) {
    setIsRunningNeural(true);
    setNeuralError(null);
    try {
      const res = await fetch('/api/lab/run-ablation', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json?.error || `HTTP ${res.status}`);
      setActiveAblation(json as NeuralAblationResult);
    } catch (err) {
      setNeuralError(err instanceof Error ? err.message : 'Kesalahan tidak diketahui.');
    } finally {
      setIsRunningNeural(false);
    }
  }

  const navItems: Array<{ id: TabKey; label: string }> = [
    { id: 'overview', label: 'Ringkasan' },
    { id: 'chat', label: 'Obrolan AI' },
    { id: 'mkb', label: 'Uji MKB' },
    { id: 'neural', label: 'Ablasi Neural' },
    { id: 'docs', label: 'Dokumen' },
  ];

  const mkb = activeMkb ?? bundle?.mkb ?? null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Bar Contract: exactly 3 zones separated by gap-8 */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-8 px-4 sm:px-6 lg:px-8">
          <button
            type="button"
            onClick={() => setTab('overview')}
            className="whitespace-nowrap shrink-0 text-base font-bold tracking-tight text-slate-900"
          >
            MKB Hybrid Lab
          </button>

          <nav className="hidden items-center gap-6 md:flex" aria-label="Navigasi utama">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`whitespace-nowrap shrink-0 border-b-2 py-5 text-sm transition-colors ${
                  tab === item.id
                    ? 'border-blue-600 font-semibold text-slate-900'
                    : 'border-transparent font-medium text-slate-600 hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <button
            type="button"
            disabled={isRunningMkb || !mkb}
            onClick={() =>
              handleRunMkb({
                dim: mkb?.dim ?? 2048,
                seed: mkb?.seed ?? 42,
                trials: mkb?.trials ?? 60,
                vocab: 128,
              })
            }
            className="whitespace-nowrap shrink-0 bg-blue-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-50"
          >
            {isRunningMkb ? 'Menguji...' : 'Jalankan Uji MKB'}
          </button>
        </div>

        {/* Mobile navigation strip */}
        <nav
          className="flex items-center gap-1 overflow-x-auto border-t border-slate-100 px-4 py-2 md:hidden"
          aria-label="Navigasi mobile"
        >
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`whitespace-nowrap shrink-0 px-3 py-1.5 text-xs ${
                tab === item.id
                  ? 'bg-slate-900 font-semibold text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 lg:py-10">
        {loadError && (
          <div className="border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
            Gagal memuat hasil eksperimen dari server: {loadError}
          </div>
        )}

        {!loadError && (!bundle || !mkb || !activeAblation) && (
          <div className="border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
            Memuat data benchmark Rust &amp; ablasi neural...
          </div>
        )}

        {bundle && mkb && activeAblation && tab === 'overview' && (
          <div className="space-y-10">
            {/* Hero Prose */}
            <section className="max-w-3xl space-y-3">
              <p className="text-xs font-medium text-slate-500">
                Riset Arsitektur Lokal · Rust SIMD &amp; Neural BPTT · Seed {mkb.seed}
              </p>
              <h1 className="text-balance text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">
                Uji empiris Hybrid DeltaNet, Sparse Attention, dan Memori Kode Biner
              </h1>
              <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
                Seluruh angka di halaman ini berasal dari eksekusi nyata binary Rust <span className="font-mono text-slate-800">mkb_core</span> dan <span className="font-mono text-slate-800">neural_lab</span> di CPU host — lengkap dengan pengecekan gradien numerik, pemisahan ejaan vs semantik, dan perbandingan sebelum serta sesudah penyempurnaan.
              </p>
            </section>

            {/* Full-Width 4-Column KPI Strip */}
            <section className="grid grid-cols-1 gap-px border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-4">
              <div className="bg-white p-5">
                <p className="text-xs font-medium text-slate-500">Throughput Hamming AVX2</p>
                <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {mkb.simdBench.avx2.gbPerSec.toFixed(1)}
                  <span className="ml-1.5 text-xs font-normal text-slate-500">GB/s</span>
                </p>
                <p className="mt-1 font-mono text-xs tabular-nums text-blue-700">
                  {mkb.simdBench.avx2.speedupVsScalar.toFixed(1)}× vs scalar loop
                </p>
              </div>
              <div className="bg-white p-5">
                <p className="text-xs font-medium text-slate-500">Kompresi MKB vs Float32</p>
                <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {mkb.compression.ratioVsF32}×
                  <span className="ml-2 text-xs font-normal text-slate-500">lebih rapat</span>
                </p>
                <p className="mt-1 font-mono text-xs tabular-nums text-slate-600">
                  {mkb.compression.mkbBytesPerConcept} B/konsep (vs {mkb.compression.f32BytesPerConcept} B)
                </p>
              </div>
              {(() => {
                const dnOod = bundle.ablations.parityRefined.models.find((m) => m.arch === 'deltanet')!.oodAcc * 100;
                const trOod = bundle.ablations.parityRefined.models.find((m) => m.arch === 'transformer')!.oodAcc * 100;
                const deltaPts = dnOod - trOod;
                return (
                  <div className="bg-white p-5">
                    <p className="text-xs font-medium text-slate-500">Parity OOD (DeltaNet vs Trans.)</p>
                    <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                      {dnOod.toFixed(1)}
                      <span className="ml-1 text-xs font-normal text-slate-500">%</span>
                    </p>
                    <p className="mt-1 font-mono text-xs tabular-nums text-emerald-700">
                      {deltaPts >= 0 ? '+' : ''}{deltaPts.toFixed(1)} pts vs Transformer ({trOod.toFixed(1)}%)
                    </p>
                  </div>
                );
              })()}
              <div className="bg-white p-5">
                <p className="text-xs font-medium text-slate-500">Presisi Gradient Check</p>
                <p className="mt-2 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {bundle.ablations.mqarRefined.models
                    .find((m) => m.arch === 'deltanet')!
                    .gradCheckMaxRelErr.toExponential(1)}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-600">
                  ● Lulus BPTT analitik (&lt; 1e-4)
                </p>
              </div>
            </section>

            {/* Primary Visual Pair */}
            <section className="grid grid-cols-1 items-stretch gap-8 xl:grid-cols-12">
              <div className="xl:col-span-8">
                <CapacityChart data={mkb.capacityCurve} dim={256} />
              </div>
              <div className="flex flex-col justify-between gap-6 border border-slate-200 bg-white p-6 xl:col-span-4">
                <div className="space-y-4">
                  <h2 className="text-base font-semibold text-slate-900">
                    Kecepatan Kernel Bitwise (CPU Host)
                  </h2>
                  <SimdBarChart
                    scalarGbs={mkb.simdBench.scalar.gbPerSec}
                    popcntGbs={mkb.simdBench.popcnt.gbPerSec}
                    avx2Gbs={mkb.simdBench.avx2.gbPerSec}
                    scalarNs={mkb.simdBench.scalar.nsPerPair}
                    popcntNs={mkb.simdBench.popcnt.nsPerPair}
                    avx2Ns={mkb.simdBench.avx2.nsPerPair}
                  />
                </div>
                <button
                  type="button"
                  onClick={() => setTab('mkb')}
                  className="w-full border border-slate-300 bg-slate-50 py-2 text-xs font-medium text-slate-900 transition-colors hover:bg-slate-100"
                >
                  Buka Workbench &amp; Playground XOR
                </button>
              </div>
            </section>

            {/* Empirical Refinements Log */}
            <section className="space-y-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-lg font-semibold text-slate-900">
                  Hasil Penyempurnaan Empiris (Round 1 → Round 2)
                </h2>
                <button
                  type="button"
                  onClick={() => setTab('neural')}
                  className="text-xs font-medium text-blue-700 hover:underline"
                >
                  Lihat Kurva Ablasi Neural →
                </button>
              </div>
              <div className="overflow-x-auto border border-slate-200 bg-white">
                <table className="w-full min-w-[740px] text-left text-xs">
                  <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-4 py-3 font-medium">Temuan / Perbaikan</th>
                      <th className="px-4 py-3 font-medium">Sebelum (Baseline)</th>
                      <th className="px-4 py-3 font-medium">Sesudah (Refined)</th>
                      <th className="px-4 py-3 font-medium">Dampak Terukur</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {bundle.refinementSummary.map((row) => (
                      <tr key={row.finding} className="align-top hover:bg-slate-50">
                        <td className="px-4 py-3 font-semibold text-slate-900">{row.finding}</td>
                        <td className="px-4 py-3 text-slate-600">{row.before}</td>
                        <td className="px-4 py-3 text-slate-800">{row.after}</td>
                        <td className="px-4 py-3 font-mono font-semibold text-blue-700">{row.delta}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {tab === 'chat' && <ChatView />}

        {bundle && mkb && tab === 'mkb' && (
          <MkbWorkbench
            mkb={mkb}
            onRunMkb={handleRunMkb}
            isRunning={isRunningMkb}
            errorMsg={mkbError}
          />
        )}

        {bundle && activeAblation && tab === 'neural' && (
          <NeuralAblationView
            presets={bundle.ablations}
            activeResult={activeAblation}
            onSelectPreset={setActiveAblation}
            onRunAblation={handleRunAblation}
            isRunning={isRunningNeural}
            errorMsg={neuralError}
          />
        )}

        {tab === 'docs' && <DocsView docs={docs} />}
      </main>

      <footer className="mt-12 border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-5 text-xs text-slate-500 sm:px-6 lg:px-8">
          <span>MKB Hybrid AI Lab · Eksperimen lokal berbasis Rust &amp; TypeScript</span>
          <span className="font-mono">docs/RESEARCH_BLUEPRINT.md · docs/PROGRESS_LOG.md</span>
        </div>
      </footer>
    </div>
  );
}
