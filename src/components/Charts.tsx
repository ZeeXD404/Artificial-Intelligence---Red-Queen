import { useState } from 'react';
import type { CapacityPoint, NeuralModelResult, OntologyPair } from '../lib/mkbMath';

const ARCH_COLORS: Record<string, string> = {
  transformer: '#0F172A',
  deltanet: '#2563EB',
  hybrid: '#0891B2',
  hybrid_mkb: '#D97706',
};

export function CapacityChart({
  data,
  dim,
}: {
  data: CapacityPoint[];
  dim: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const pts = data.filter((d) => d.dim === dim).sort((a, b) => a.k - b.k);

  const w = 680;
  const h = 290;
  const pad = { l: 50, r: 24, t: 22, b: 42 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  if (pts.length === 0) {
    return (
      <div className="flex h-64 items-center justify-center border border-slate-200 bg-white text-sm text-slate-500">
        Tidak ada titik kapasitas untuk dimensi {dim} bit.
      </div>
    );
  }

  const maxK = pts[pts.length - 1].k;
  const xPos = (k: number) => pad.l + (Math.log2(Math.max(1, k)) / Math.log2(Math.max(2, maxK))) * iw;
  const yPos = (acc: number) => pad.t + (1 - acc) * ih;

  const pathFor = (fn: (p: CapacityPoint) => number) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xPos(p.k).toFixed(1)} ${yPos(fn(p)).toFixed(1)}`).join(' ');

  const hovered = hoverIdx !== null ? pts[hoverIdx] : null;

  return (
    <div className="w-full">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <span className="font-medium text-slate-900">
          Kapasitas Retrieval Top-1 vs Jumlah Bundling (D = {dim} bit)
        </span>
        <div className="flex flex-wrap items-center gap-4 font-mono">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-blue-600" />
            Refined (tie-break)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-slate-400" />
            Naive (bias 0)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-amber-600" />
            Teori Kanerva
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full overflow-visible border border-slate-200 bg-white"
        role="img"
        aria-label={`Grafik kapasitas cross-talk untuk dimensi ${dim} bit`}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = yPos(tick);
          return (
            <g key={tick}>
              <line x1={pad.l} y1={y} x2={w - pad.r} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text
                x={pad.l - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-slate-500 font-mono text-[10px]"
              >
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {pts.map((p) => {
          const x = xPos(p.k);
          return (
            <g key={p.k}>
              <line x1={x} y1={pad.t} x2={x} y2={h - pad.b} stroke="#F1F5F9" strokeWidth={1} />
              <text
                x={x}
                y={h - pad.b + 16}
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[10px]"
              >
                {p.k}
              </text>
            </g>
          );
        })}

        <text
          x={pad.l + iw / 2}
          y={h - 6}
          textAnchor="middle"
          className="fill-slate-600 font-sans text-[11px]"
        >
          Jumlah pasangan role ⊕ filler dalam satu vektor (skala log₂)
        </text>

        <path d={pathFor((p) => p.naiveAcc)} fill="none" stroke="#94A3B8" strokeWidth={2} />
        <path d={pathFor((p) => p.refinedAcc)} fill="none" stroke="#2563EB" strokeWidth={2.5} />
        <path
          d={pathFor((p) => p.theoreticalAcc)}
          fill="none"
          stroke="#D97706"
          strokeWidth={2}
          strokeDasharray="5 4"
        />

        {pts.map((p, idx) => (
          <g key={p.k}>
            <circle cx={xPos(p.k)} cy={yPos(p.refinedAcc)} r={hoverIdx === idx ? 4.5 : 3} fill="#2563EB" />
            <circle cx={xPos(p.k)} cy={yPos(p.naiveAcc)} r={2.5} fill="#64748B" />
            <rect
              x={xPos(p.k) - 18}
              y={pad.t}
              width={36}
              height={ih}
              fill="transparent"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          </g>
        ))}

        {hovered && (
          <g>
            <line
              x1={xPos(hovered.k)}
              y1={pad.t}
              x2={xPos(hovered.k)}
              y2={h - pad.b}
              stroke="#94A3B8"
              strokeWidth={1}
              strokeDasharray="3 3"
            />
            <g transform={`translate(${Math.min(xPos(hovered.k) + 10, w - 175)}, ${pad.t + 6})`}>
              <rect width={160} height={74} fill="#0F172A" rx={2} />
              <text x={10} y={18} className="fill-slate-300 font-mono text-[10px]">
                k = {hovered.k} item · d_H = {hovered.refinedAvgDist.toFixed(3)}
              </text>
              <text x={10} y={35} className="fill-blue-300 font-mono text-[10px]">
                Refined : {(hovered.refinedAcc * 100).toFixed(1)}%
              </text>
              <text x={10} y={50} className="fill-slate-200 font-mono text-[10px]">
                Naive   : {(hovered.naiveAcc * 100).toFixed(1)}%
              </text>
              <text x={10} y={65} className="fill-amber-300 font-mono text-[10px]">
                Teori   : {(hovered.theoreticalAcc * 100).toFixed(1)}%
              </text>
            </g>
          </g>
        )}
      </svg>
    </div>
  );
}

export function SimdBarChart({
  scalarGbs,
  popcntGbs,
  avx2Gbs,
  scalarNs,
  popcntNs,
  avx2Ns,
}: {
  scalarGbs: number;
  popcntGbs: number;
  avx2Gbs: number;
  scalarNs: number;
  popcntNs: number;
  avx2Ns: number;
}) {
  const maxVal = Math.max(scalarGbs, popcntGbs, avx2Gbs, 1);
  const rows = [
    { label: 'Scalar bit-loop', gbs: scalarGbs, ns: scalarNs, color: 'bg-slate-400' },
    { label: 'Hardware POPCNT', gbs: popcntGbs, ns: popcntNs, color: 'bg-cyan-600' },
    { label: 'AVX2 Harley-Seal', gbs: avx2Gbs, ns: avx2Ns, color: 'bg-blue-600' },
  ];

  return (
    <div className="space-y-4">
      {rows.map((r) => {
        const pct = Math.max(2, (r.gbs / maxVal) * 100);
        return (
          <div key={r.label} className="space-y-1.5">
            <div className="flex items-baseline justify-between gap-2 text-xs">
              <span className="font-medium text-slate-800">{r.label}</span>
              <span className="font-mono tabular-nums text-slate-600">
                <strong className="text-slate-900">{r.gbs.toFixed(2)} GB/s</strong>
                <span className="mx-1.5 text-slate-300">·</span>
                {r.ns.toFixed(1)} ns/pair
              </span>
            </div>
            <div className="h-3 w-full bg-slate-100">
              <div className={`h-full transition-all duration-300 ${r.color}`} style={{ width: `${pct}%` }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function AblationLossChart({
  models,
  metric,
}: {
  models: NeuralModelResult[];
  metric: 'loss' | 'acc';
}) {
  const [hoverStepIdx, setHoverStepIdx] = useState<number | null>(null);
  const w = 720;
  const h = 300;
  const pad = { l: 52, r: 24, t: 22, b: 42 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  const baseCurve = models[0]?.curve ?? [];
  if (baseCurve.length === 0) return null;

  const maxStep = Math.max(...baseCurve.map((c) => c.step), 1);
  const allVals = models.flatMap((m) => m.curve.map((c) => (metric === 'loss' ? c.loss : c.acc)));
  const yMin = metric === 'acc' ? 0 : 0;
  const yMax = metric === 'acc' ? 1 : Math.max(0.5, Math.ceil(Math.max(...allVals) * 2) / 2);

  const xPos = (step: number) => pad.l + (step / maxStep) * iw;
  const yPos = (val: number) => pad.t + (1 - (val - yMin) / (yMax - yMin || 1)) * ih;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * (yMax - yMin));
  const hoveredStep = hoverStepIdx !== null ? baseCurve[hoverStepIdx]?.step : null;

  return (
    <div className="w-full">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <span className="font-medium text-slate-900">
          Kurva Pelatihan — {metric === 'loss' ? 'Cross-Entropy Loss' : 'Akurasi Token (Train)'}
        </span>
        <div className="flex flex-wrap items-center gap-4 font-mono">
          {models.map((m) => (
            <span key={m.arch} className="flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-3.5"
                style={{ backgroundColor: ARCH_COLORS[m.arch] || '#0F172A' }}
              />
              {m.arch}
            </span>
          ))}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full overflow-visible border border-slate-200 bg-white"
        role="img"
        aria-label={`Kurva ${metric} pelatihan 4 arsitektur`}
      >
        {yTicks.map((tick) => {
          const y = yPos(tick);
          return (
            <g key={tick}>
              <line x1={pad.l} y1={y} x2={w - pad.r} y2={y} stroke="#E2E8F0" strokeWidth={1} />
              <text x={pad.l - 8} y={y + 4} textAnchor="end" className="fill-slate-500 font-mono text-[10px]">
                {metric === 'acc' ? `${(tick * 100).toFixed(0)}%` : tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {baseCurve.filter((_, i) => i % Math.max(1, Math.floor(baseCurve.length / 6)) === 0 || i === baseCurve.length - 1).map((c) => (
          <text
            key={c.step}
            x={xPos(c.step)}
            y={h - pad.b + 16}
            textAnchor="middle"
            className="fill-slate-500 font-mono text-[10px]"
          >
            {c.step}
          </text>
        ))}

        <text x={pad.l + iw / 2} y={h - 6} textAnchor="middle" className="fill-slate-600 font-sans text-[11px]">
          Langkah optimasi AdamW (gradien aktual per batch)
        </text>

        {models.map((m) => {
          const d = m.curve
            .map((c, i) => `${i === 0 ? 'M' : 'L'} ${xPos(c.step).toFixed(1)} ${yPos(metric === 'loss' ? c.loss : c.acc).toFixed(1)}`)
            .join(' ');
          return (
            <path
              key={m.arch}
              d={d}
              fill="none"
              stroke={ARCH_COLORS[m.arch] || '#0F172A'}
              strokeWidth={m.arch === 'hybrid_mkb' || m.arch === 'deltanet' ? 2.4 : 1.9}
              strokeDasharray={m.arch === 'hybrid_mkb' ? '4 2' : undefined}
            />
          );
        })}

        {baseCurve.map((c, idx) => (
          <rect
            key={c.step}
            x={xPos(c.step) - 14}
            y={pad.t}
            width={28}
            height={ih}
            fill="transparent"
            className="cursor-crosshair"
            onMouseEnter={() => setHoverStepIdx(idx)}
            onMouseLeave={() => setHoverStepIdx(null)}
          />
        ))}

        {hoverStepIdx !== null && hoveredStep !== null && (
          <g>
            <line
              x1={xPos(hoveredStep)}
              y1={pad.t}
              x2={xPos(hoveredStep)}
              y2={h - pad.b}
              stroke="#94A3B8"
              strokeWidth={1}
              strokeDasharray="3 3"
            />
            <g transform={`translate(${Math.min(xPos(hoveredStep) + 10, w - 180)}, ${pad.t + 6})`}>
              <rect width={170} height={86} fill="#0F172A" rx={2} />
              <text x={10} y={17} className="fill-slate-300 font-mono text-[10px]">
                step = {hoveredStep}
              </text>
              {models.map((m, mi) => {
                const pt = m.curve[hoverStepIdx];
                const val = pt ? (metric === 'loss' ? pt.loss.toFixed(3) : `${(pt.acc * 100).toFixed(1)}%`) : '—';
                return (
                  <text key={m.arch} x={10} y={33 + mi * 14} className="fill-white font-mono text-[10px]">
                    {m.arch.padEnd(11, ' ')} : {val}
                  </text>
                );
              })}
            </g>
          </g>
        )}
      </svg>
    </div>
  );
}

export function LexicalSemanticScatter({ pairs }: { pairs: OntologyPair[] }) {
  const w = 520;
  const h = 290;
  const pad = { l: 50, r: 28, t: 20, b: 44 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;

  const xPos = (v: number) => pad.l + v * iw;
  const yPos = (v: number) => pad.t + (1 - v) * ih;

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full overflow-visible border border-slate-200 bg-white"
      role="img"
      aria-label="Scatter jarak ejaan vs jarak semantik MKB"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line x1={pad.l} y1={yPos(t)} x2={w - pad.r} y2={yPos(t)} stroke="#E2E8F0" strokeWidth={1} />
          <line x1={xPos(t)} y1={pad.t} x2={xPos(t)} y2={h - pad.b} stroke="#F1F5F9" strokeWidth={1} />
          <text x={pad.l - 8} y={yPos(t) + 4} textAnchor="end" className="fill-slate-500 font-mono text-[10px]">
            {t.toFixed(2)}
          </text>
          <text x={xPos(t)} y={h - pad.b + 16} textAnchor="middle" className="fill-slate-500 font-mono text-[10px]">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      <line x1={xPos(0)} y1={yPos(0)} x2={xPos(1)} y2={yPos(1)} stroke="#CBD5E1" strokeDasharray="4 4" />
      <text x={pad.l + iw / 2} y={h - 6} textAnchor="middle" className="fill-slate-600 font-sans text-[11px]">
        Jarak Ejaan (Levenshtein ternormalisasi) → makin jauh
      </text>
      <text
        x={14}
        y={pad.t + ih / 2}
        textAnchor="middle"
        transform={`rotate(-90, 14, ${pad.t + ih / 2})`}
        className="fill-slate-600 font-sans text-[11px]"
      >
        Jarak Semantik MKB (Hamming) →
      </text>

      {pairs.map((p) => {
        const key = `${p.a}/${p.b}`;
        const highlight = key === 'KUCING/CAT' || key === 'KUCING/KACANG';
        const cx = xPos(p.lexicalDist);
        const cy = yPos(p.semanticFull);
        let dx = p.lexicalDist > 0.72 ? -8 : 8;
        let dy = -6;
        let anchor: 'start' | 'end' = p.lexicalDist > 0.72 ? 'end' : 'start';
        if (key === 'KACANG/MANGGA') { dx = -8; dy = -8; anchor = 'end'; }
        else if (key === 'KUCING/HARIMAU') { dx = -8; dy = 10; anchor = 'end'; }
        else if (key === 'LAPTOP/PONSEL') { dx = -8; dy = 14; anchor = 'end'; }
        else if (key === 'KUCING/CAT') { dx = -8; dy = 4; anchor = 'end'; }
        return (
          <g key={key}>
            <circle
              cx={cx}
              cy={cy}
              r={highlight ? 6 : 4.5}
              fill={highlight ? '#2563EB' : '#0F172A'}
              opacity={highlight ? 1 : 0.75}
            />
            <text
              x={cx + dx}
              y={cy + dy}
              textAnchor={anchor}
              className="fill-slate-800 font-mono text-[9.5px]"
            >
              {key}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
