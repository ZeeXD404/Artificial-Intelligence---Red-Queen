import { useState } from 'react';
import type { NeuralAblationResult } from '../lib/mkbMath';
import { AblationLossChart } from './Charts';

export function NeuralAblationView({
  presets,
  activeResult,
  onSelectPreset,
  onRunAblation,
  isRunning,
  errorMsg,
}: {
  presets: {
    mqarNaive: NeuralAblationResult;
    mqarRefined: NeuralAblationResult;
    parityRefined: NeuralAblationResult;
    lmRefined: NeuralAblationResult;
  };
  activeResult: NeuralAblationResult;
  onSelectPreset: (res: NeuralAblationResult) => void;
  onRunAblation: (params: {
    task: 'mqar' | 'parity' | 'lm';
    initMode: 'naive' | 'refined';
    steps: number;
    seed: number;
    dModel: number;
  }) => void;
  isRunning: boolean;
  errorMsg: string | null;
}) {
  const [metric, setMetric] = useState<'loss' | 'acc'>('loss');
  const [task, setTask] = useState<'mqar' | 'parity' | 'lm'>('mqar');
  const [initMode, setInitMode] = useState<'naive' | 'refined'>('refined');
  const [steps, setSteps] = useState<number>(240);
  const [seed, setSeed] = useState<number>(42);

  const presetItems = [
    { id: 'mqarNaive', label: 'MQAR Naive (R1)', data: presets.mqarNaive },
    { id: 'mqarRefined', label: 'MQAR Refined (R2)', data: presets.mqarRefined },
    { id: 'parityRefined', label: 'Parity Len-Gen', data: presets.parityRefined },
    { id: 'lmRefined', label: 'LM Bilingual', data: presets.lmRefined },
  ];

  return (
    <div className="space-y-10">
      {/* Live Training Runner */}
      <section className="border border-slate-200 bg-white p-6">
        <div className="flex flex-col gap-5 xl:flex-row xl:items-end xl:justify-between">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-slate-900">
              Latih &amp; Bandingkan 4 Arsitektur dari Nol (Rust BPTT + AdamW)
            </h2>
            <p className="text-sm text-slate-600">
              Menjalankan pelatihan <span className="font-mono text-slate-800">neural_lab</span> nyata — termasuk pengecekan gradien numerik sebelum langkah pertama.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:flex sm:flex-wrap sm:items-end xl:flex-nowrap">
            <label className="space-y-1 text-xs font-medium text-slate-600 sm:shrink-0">
              <span>Tugas</span>
              <select
                value={task}
                onChange={(e) => setTask(e.target.value as 'mqar' | 'parity' | 'lm')}
                className="block w-full min-w-[140px] border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
              >
                <option value="mqar">MQAR Recall</option>
                <option value="parity">Parity (OOD 2×)</option>
                <option value="lm">LM Bilingual</option>
              </select>
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-600 sm:shrink-0">
              <span>Inisialisasi</span>
              <select
                value={initMode}
                onChange={(e) => setInitMode(e.target.value as 'naive' | 'refined')}
                className="block w-full min-w-[108px] border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
              >
                <option value="refined">Refined</option>
                <option value="naive">Naive</option>
              </select>
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-600 sm:shrink-0">
              <span>Steps</span>
              <input
                type="number"
                min={40}
                max={450}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="block w-full min-w-[76px] border border-slate-300 bg-white px-3 py-2 font-mono text-xs tabular-nums text-slate-900 sm:w-20"
              />
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-600 sm:shrink-0">
              <span>Seed</span>
              <input
                type="number"
                min={1}
                max={999999}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="block w-full min-w-[76px] border border-slate-300 bg-white px-3 py-2 font-mono text-xs tabular-nums text-slate-900 sm:w-20"
              />
            </label>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => onRunAblation({ task, initMode, steps, seed, dModel: 20 })}
              className="col-span-2 whitespace-nowrap shrink-0 bg-blue-600 px-5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-50 sm:col-span-1"
            >
              {isRunning ? 'Melatih...' : 'Latih Sekarang'}
            </button>
          </div>
        </div>
        {errorMsg && (
          <p className="mt-3 text-xs font-medium text-rose-700">Gagal menjalankan ablasi neural: {errorMsg}</p>
        )}
      </section>

      {/* Preset Selector & Metric Switch */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div className="flex flex-wrap items-center gap-1 border border-slate-200 bg-slate-100 p-0.5" role="group" aria-label="Pilih hasil eksperimen tersimpan">
          {presetItems.map((p) => {
            const isSelected =
              activeResult.task === p.data.task &&
              activeResult.initMode === p.data.initMode &&
              activeResult.steps === p.data.steps &&
              activeResult.seed === p.data.seed;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectPreset(p.data)}
                className={`whitespace-nowrap px-3 py-1.5 text-xs transition-colors ${
                  isSelected ? 'bg-white font-semibold text-slate-900' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1 border border-slate-200 bg-slate-100 p-0.5" role="group" aria-label="Pilih metrik grafik">
          <button
            type="button"
            onClick={() => setMetric('loss')}
            className={`whitespace-nowrap px-3 py-1.5 text-xs transition-colors ${
              metric === 'loss' ? 'bg-white font-semibold text-slate-900' : 'text-slate-600'
            }`}
          >
            Loss
          </button>
          <button
            type="button"
            onClick={() => setMetric('acc')}
            className={`whitespace-nowrap px-3 py-1.5 text-xs transition-colors ${
              metric === 'acc' ? 'bg-white font-semibold text-slate-900' : 'text-slate-600'
            }`}
          >
            Akurasi
          </button>
        </div>
      </div>

      {/* Curve */}
      <section>
        <AblationLossChart models={activeResult.models} metric={metric} />
        <p className="mt-2 font-mono text-xs text-slate-500">
          task={activeResult.task} · init={activeResult.initMode} · steps={activeResult.steps} · d_model={activeResult.dModel} · seed={activeResult.seed}
        </p>
      </section>

      {/* Rigorous Table */}
      <section className="overflow-x-auto border border-slate-200 bg-white">
        <table className="w-full min-w-[780px] text-left font-mono text-xs tabular-nums">
          <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
            <tr>
              <th className="px-4 py-3 font-medium">Arsitektur</th>
              <th className="px-4 py-3 font-medium text-right">Params</th>
              <th className="px-4 py-3 font-medium text-right">F32 / Q4</th>
              <th className="px-4 py-3 font-medium text-right">Grad Check</th>
              <th className="px-4 py-3 font-medium text-right">ID Loss</th>
              <th className="px-4 py-3 font-medium text-right">ID Acc</th>
              <th className="px-4 py-3 font-medium text-right">OOD Acc</th>
              <th className="px-4 py-3 font-medium text-right">Bit Bal.</th>
              <th className="px-4 py-3 font-medium text-right">tok/s</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {activeResult.models.map((m) => (
              <tr key={m.arch} className="hover:bg-slate-50">
                <td className="px-4 py-3 font-sans font-medium text-slate-900">{m.label}</td>
                <td className="px-4 py-3 text-right text-slate-700">{m.params.toLocaleString('id-ID')}</td>
                <td className="px-4 py-3 text-right text-slate-500">
                  {m.sizeF32Kb.toFixed(1)} / {m.sizeQ4Kb.toFixed(1)} KB
                </td>
                <td className="px-4 py-3 text-right">
                  {m.arch === 'hybrid_mkb' ? (
                    <span className="text-amber-700">STE {m.gradCheckMaxRelErr.toExponential(1)}</span>
                  ) : m.gradCheckPass ? (
                    <span className="text-emerald-700">● {m.gradCheckMaxRelErr.toExponential(1)}</span>
                  ) : (
                    <span className="text-rose-700">✖ {m.gradCheckMaxRelErr.toExponential(1)}</span>
                  )}
                </td>
                <td className="px-4 py-3 text-right text-slate-700">{m.idLoss.toFixed(3)}</td>
                <td className="px-4 py-3 text-right font-semibold text-slate-900">{(m.idAcc * 100).toFixed(1)}%</td>
                <td className="px-4 py-3 text-right font-semibold text-blue-700">{(m.oodAcc * 100).toFixed(1)}%</td>
                <td className="px-4 py-3 text-right text-slate-600">
                  {m.mkbBitBalance !== undefined && m.mkbBitBalance >= 0 ? m.mkbBitBalance.toFixed(3) : '—'}
                </td>
                <td className="px-4 py-3 text-right text-slate-600">{Math.round(m.tokensPerSec).toLocaleString('id-ID')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {/* Real Generated LM Output when task == 'lm' */}
      {activeResult.task === 'lm' && (
        <section className="border border-slate-200 bg-white p-6">
          <h3 className="text-sm font-semibold text-slate-900">
            Sampel Generasi Kata Aktual (Tanpa Template)
          </h3>
          <p className="mt-1 text-xs text-slate-600">
            Greedy decode dari bobot hasil pelatihan cross-entropy pada prompt awal <span className="font-mono">"kucing"</span>, <span className="font-mono">"harimau"</span>, <span className="font-mono">"laptop"</span>:
          </p>
          <div className="mt-4 divide-y divide-slate-100 border-t border-slate-100 font-mono text-xs">
            {activeResult.models.map((m) => (
              <div key={m.arch} className="grid grid-cols-1 gap-1 py-2.5 md:grid-cols-12 md:gap-4">
                <span className="font-semibold text-slate-700 md:col-span-3">{m.arch}</span>
                <span className="text-slate-900 md:col-span-9">{m.generatedSample}</span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
