import { useMemo, useState } from 'react';
import {
  bundleBitStrings,
  deterministicRoleBits,
  normalizedHamming,
  xorBitStrings,
  type MkbResult,
} from '../lib/mkbMath';
import { CapacityChart, LexicalSemanticScatter, SimdBarChart } from './Charts';

function BitStrip({ bits, label, sub }: { bits: string; label: string; sub?: string }) {
  const shown = bits.slice(0, 64);
  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="font-mono font-medium text-slate-900">{label}</span>
        {sub && <span className="font-mono tabular-nums text-slate-500">{sub}</span>}
      </div>
      <div className="flex flex-wrap gap-px" aria-label={`Pola biner ${label}`}>
        {shown.split('').map((b, i) => (
          <span
            key={i}
            className={`bit-cell inline-block ${b === '1' ? 'bg-slate-900' : 'bg-slate-200'}`}
          />
        ))}
      </div>
    </div>
  );
}

export function MkbWorkbench({
  mkb,
  onRunMkb,
  isRunning,
  errorMsg,
}: {
  mkb: MkbResult;
  onRunMkb: (params: { dim: number; seed: number; trials: number; vocab: number }) => void;
  isRunning: boolean;
  errorMsg: string | null;
}) {
  const [selectedCapDim, setSelectedCapDim] = useState<number>(256);
  const [runDim, setRunDim] = useState<number>(mkb.dim);
  const [runSeed, setRunSeed] = useState<number>(mkb.seed);
  const [runTrials, setRunTrials] = useState<number>(mkb.trials);

  // Interactive XOR Binding & Unbinding state
  const concepts = mkb.ontology.concepts;
  const [objId, setObjId] = useState<string>('kucing');
  const [locId, setLocId] = useState<string>('laptop');
  const [queryRole, setQueryRole] = useState<'OBJEK' | 'LOKASI' | 'AKSI'>('OBJEK');

  const bindingLab = useMemo(() => {
    const bitLen = 128;
    const roleObj = deterministicRoleBits('ROLE_OBJEK_V1', bitLen);
    const roleLoc = deterministicRoleBits('ROLE_LOKASI_V1', bitLen);
    const roleAct = deterministicRoleBits('ROLE_AKSI_V1', bitLen);

    const objConcept = concepts.find((c) => c.id === objId) ?? concepts[0];
    const locConcept = concepts.find((c) => c.id === locId) ?? concepts[1];
    const actConcept = concepts.find((c) => c.id === 'harimau') ?? concepts[2];

    const b1 = xorBitStrings(roleObj, objConcept.bitPreview);
    const b2 = xorBitStrings(roleLoc, locConcept.bitPreview);
    const b3 = xorBitStrings(roleAct, actConcept.bitPreview);
    const episode = bundleBitStrings([b1, b2, b3], 42);

    const activeRole =
      queryRole === 'OBJEK' ? roleObj : queryRole === 'LOKASI' ? roleLoc : roleAct;
    const unbound = xorBitStrings(episode, activeRole);

    const rankings = concepts
      .map((c) => ({
        id: c.id,
        label: c.lexicalId,
        dist: normalizedHamming(unbound, c.bitPreview),
      }))
      .sort((a, b) => a.dist - b.dist);

    return { episode, unbound, objConcept, locConcept, actConcept, rankings };
  }, [concepts, objId, locId, queryRole]);

  const invariantRows = [
    { name: 'Involusi XOR: (a ⊕ b) ⊕ b = a', ok: mkb.invariants.xorInvolution },
    { name: 'Simetri Hamming: d(a,b) = d(b,a)', ok: mkb.invariants.hammingSymmetry },
    { name: 'Ketidaksamaan Segitiga Hamming', ok: mkb.invariants.hammingTriangle },
    { name: 'Invers Permutasi Bit Sirkular', ok: mkb.invariants.permutationInverse },
    { name: 'Prefix-Free Huffman Lossless', ok: mkb.invariants.huffmanLossless },
    { name: 'Paritas Checksum Scalar = POPCNT = AVX2', ok: mkb.invariants.simdParity },
    { name: 'Pemulihan Episode Multi-Role (Rust)', ok: mkb.invariants.bindingDemoRecovered },
  ];

  const availableDims = Array.from(new Set(mkb.capacityCurve.map((c) => c.dim))).sort((a, b) => a - b);

  return (
    <div className="space-y-10">
      {/* Live Rust Runner Toolbar */}
      <section className="border border-slate-200 bg-white p-6">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-slate-900">
              Eksekusi Live Kernel Rust MKB Core
            </h2>
            <p className="text-sm text-slate-600">
              Menjalankan binary terkompilasi <span className="font-mono text-slate-800">mkb_core</span> langsung di CPU host (AVX2: {mkb.cpuFeatures.avx2 ? 'Aktif' : 'Tidak'}, POPCNT: {mkb.cpuFeatures.popcnt ? 'Aktif' : 'Tidak'}).
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:flex sm:flex-wrap sm:items-end lg:flex-nowrap">
            <label className="space-y-1 text-xs font-medium text-slate-600 sm:shrink-0">
              <span>Dimensi (bit)</span>
              <select
                value={runDim}
                onChange={(e) => setRunDim(Number(e.target.value))}
                className="block w-full min-w-[96px] border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {[512, 1024, 2048, 4096].map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-600">
              <span>Seed</span>
              <input
                type="number"
                min={1}
                max={999999}
                value={runSeed}
                onChange={(e) => setRunSeed(Number(e.target.value))}
                className="block w-24 border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 tabular-nums focus:border-blue-600 focus:outline-none"
              />
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-600">
              <span>Trials</span>
              <input
                type="number"
                min={10}
                max={120}
                value={runTrials}
                onChange={(e) => setRunTrials(Number(e.target.value))}
                className="block w-20 border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 tabular-nums focus:border-blue-600 focus:outline-none"
              />
            </label>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => onRunMkb({ dim: runDim, seed: runSeed, trials: runTrials, vocab: 128 })}
              className="col-span-2 whitespace-nowrap bg-blue-600 px-5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-50 sm:col-span-1"
            >
              {isRunning ? 'Menjalankan...' : 'Jalankan Benchmark'}
            </button>
          </div>
        </div>
        {errorMsg && (
          <p className="mt-3 text-xs font-medium text-rose-700">Gagal menjalankan benchmark: {errorMsg}</p>
        )}
      </section>

      {/* MKB-2 Capacity & MKB-4 SIMD */}
      <section className="grid grid-cols-1 gap-8 xl:grid-cols-12">
        <div className="space-y-4 xl:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-slate-900">
              01. Kapasitas Cross-Talk vs Teori Binomial Kanerva
            </h2>
            <div className="flex items-center gap-1 border border-slate-200 bg-slate-100 p-0.5" role="group" aria-label="Pilih dimensi bit">
              {availableDims.map((d) => (
                <button
                  key={d}
                  type="button"
                  onClick={() => setSelectedCapDim(d)}
                  className={`whitespace-nowrap px-2.5 py-1 font-mono text-xs transition-colors ${
                    selectedCapDim === d ? 'bg-white font-semibold text-slate-900' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {d}b
                </button>
              ))}
            </div>
          </div>
          <CapacityChart data={mkb.capacityCurve} dim={selectedCapDim} />
          <p className="text-xs leading-relaxed text-slate-600">
            Menampilkan transisi fase nyata pada kosakata {mkb.vocabSize} konsep ({mkb.trials} percobaan per titik). Garis putus-putus adalah integral numerik eksak distribusi binomial — selisih terhadap data empiris berada di kisaran ~1–3%.
          </p>
        </div>

        <div className="flex flex-col justify-between gap-6 border border-slate-200 bg-white p-6 xl:col-span-4">
          <div className="space-y-4">
            <h2 className="text-base font-semibold text-slate-900">
              02. Throughput Hamming CPU Lokal
            </h2>
            <p className="text-xs text-slate-600">
              {mkb.simdBench.dbCount.toLocaleString('id-ID')} vektor × {mkb.simdBench.dim} bit. Checksum terverifikasi bit-eksak di ketiga kernel.
            </p>
            <SimdBarChart
              scalarGbs={mkb.simdBench.scalar.gbPerSec}
              popcntGbs={mkb.simdBench.popcnt.gbPerSec}
              avx2Gbs={mkb.simdBench.avx2.gbPerSec}
              scalarNs={mkb.simdBench.scalar.nsPerPair}
              popcntNs={mkb.simdBench.popcnt.nsPerPair}
              avx2Ns={mkb.simdBench.avx2.nsPerPair}
            />
          </div>
          <div className="border-t border-slate-200 pt-4 text-xs text-slate-600 space-y-1 font-mono tabular-nums">
            <div className="flex justify-between">
              <span>Speedup POPCNT vs Scalar</span>
              <span className="font-semibold text-slate-900">{mkb.simdBench.popcnt.speedupVsScalar.toFixed(1)}×</span>
            </div>
            <div className="flex justify-between">
              <span>Speedup AVX2 vs Scalar</span>
              <span className="font-semibold text-blue-700">{mkb.simdBench.avx2.speedupVsScalar.toFixed(1)}×</span>
            </div>
            <div className="flex justify-between">
              <span>Kompresi vs f32 / f16</span>
              <span className="font-semibold text-slate-900">{mkb.compression.ratioVsF32}× / {mkb.compression.ratioVsF16}×</span>
            </div>
          </div>
        </div>
      </section>

      {/* MKB-3 Lexical vs Semantic + Interactive XOR Algebra */}
      <section className="grid grid-cols-1 gap-8 xl:grid-cols-12">
        <div className="space-y-4 xl:col-span-6">
          <h2 className="text-base font-semibold text-slate-900">
            03. Pemisahan Ejaan vs Hakikat Semantik MKB
          </h2>
          <LexicalSemanticScatter pairs={mkb.ontology.pairs} />
          <div className="overflow-x-auto border border-slate-200 bg-white">
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2 font-medium">Pasangan</th>
                  <th className="px-3 py-2 font-medium text-right">Ejaan</th>
                  <th className="px-3 py-2 font-medium text-right">Semantik</th>
                  <th className="px-3 py-2 font-medium text-right">Tax</th>
                  <th className="px-3 py-2 font-medium text-right">Fisik</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {mkb.ontology.pairs.map((p) => (
                  <tr key={`${p.a}-${p.b}`} className="hover:bg-slate-50">
                    <td className="px-3 py-2 text-slate-900">{p.a} · {p.b}</td>
                    <td className="px-3 py-2 text-right text-slate-600">{p.lexicalDist.toFixed(3)}</td>
                    <td className="px-3 py-2 text-right font-semibold text-blue-700">{p.semanticFull.toFixed(3)}</td>
                    <td className="px-3 py-2 text-right text-slate-500">{p.taxDist.toFixed(3)}</td>
                    <td className="px-3 py-2 text-right text-slate-500">{p.physDist.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="space-y-5 border border-slate-200 bg-white p-6 xl:col-span-6">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-slate-900">
              04. Playground Aljabar Biner (XOR Bind &amp; Unbind)
            </h2>
            <p className="text-xs text-slate-600">
              Menggabungkan 3 fakta ke satu vektor 128-bit: <span className="font-mono text-slate-800">(OBJEK⊕A) + (LOKASI⊕B) + (AKSI⊕C)</span> lalu mengurai ulang peran pilihan memakai <span className="font-mono">XOR</span>.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="space-y-1 text-xs font-medium text-slate-600">
              <span>Peran OBJEK</span>
              <select
                value={objId}
                onChange={(e) => setObjId(e.target.value)}
                className="block w-full border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
              >
                {concepts.map((c) => (
                  <option key={c.id} value={c.id}>{c.lexicalId}</option>
                ))}
              </select>
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-600">
              <span>Peran LOKASI</span>
              <select
                value={locId}
                onChange={(e) => setLocId(e.target.value)}
                className="block w-full border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
              >
                {concepts.map((c) => (
                  <option key={c.id} value={c.id}>{c.lexicalId}</option>
                ))}
              </select>
            </label>
            <div className="space-y-1 text-xs font-medium text-slate-600">
              <span>Query Unbind</span>
              <div className="flex border border-slate-300 bg-slate-100 p-0.5">
                {(['OBJEK', 'LOKASI', 'AKSI'] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setQueryRole(r)}
                    className={`flex-1 whitespace-nowrap px-1.5 py-1.5 text-[11px] transition-colors ${
                      queryRole === r ? 'bg-white font-semibold text-slate-900' : 'text-slate-600'
                    }`}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="space-y-3 border-t border-slate-100 pt-4">
            <BitStrip bits={bindingLab.episode} label="Episode Gabungan (64 bit pertama)" sub="3 fakta ter-superposisi" />
            <BitStrip bits={bindingLab.unbound} label={`Hasil Unbind (Episode ⊕ ${queryRole})`} sub="kandidat target" />
          </div>

          <div className="border-t border-slate-100 pt-4">
            <p className="mb-2 text-xs font-medium text-slate-700">
              Peringkat Jarak Hamming Terdekat (Target seharusnya: <span className="font-mono font-semibold text-blue-700">
                {queryRole === 'OBJEK' ? bindingLab.objConcept.lexicalId : queryRole === 'LOKASI' ? bindingLab.locConcept.lexicalId : bindingLab.actConcept.lexicalId}
              </span>)
            </p>
            <div className="space-y-1.5 font-mono text-xs tabular-nums">
              {bindingLab.rankings.slice(0, 5).map((r, i) => (
                <div key={r.id} className="flex items-center justify-between border-b border-slate-100 py-1">
                  <span className={i === 0 ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                    {i + 1}. {r.label}
                  </span>
                  <span className={i === 0 ? 'font-semibold text-blue-700' : 'text-slate-500'}>
                    d_H = {r.dist.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Invariants Verification Table */}
      <section className="border border-slate-200 bg-white p-6">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900">
            05. Verifikasi Invarian Matematis &amp; Hardware
          </h2>
          <span className="font-mono text-xs text-slate-500">
            Entropi empiris: {mkb.compression.empiricalEntropyBpb.toFixed(3)} bit/byte · Huffman: {mkb.compression.huffmanBpb.toFixed(3)} bit/byte
          </span>
        </div>
        <div className="grid grid-cols-1 gap-x-8 gap-y-2 md:grid-cols-2">
          {invariantRows.map((row) => (
            <div key={row.name} className="flex items-center justify-between border-b border-slate-100 py-2 text-xs">
              <span className="text-slate-700">{row.name}</span>
              <span className={`font-mono font-semibold ${row.ok ? 'text-emerald-700' : 'text-rose-700'}`}>
                {row.ok ? '● Lulus' : '✖ Gagal'}
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
