import { useState } from 'react';

type DocKey =
  | 'v4_2_id_brain'
  | 'v4_iter_train'
  | 'v4_arch_speed'
  | 'v4_ds_bench'
  | 'v4_ds_audit'
  | 'v4_ds_sources'
  | 'v4_ds_arch'
  | 'v4_ds_pipeline'
  | 'v4_ds_quality'
  | 'v4_ds_stats'
  | 'v4_ds_cmkb'
  | 'v4_ds_regression'
  | 'v4_arch'
  | 'v4_mkb'
  | 'v4_train'
  | 'v4_bench'
  | 'v4_security'
  | 'v4_audit'
  | 'v4_regression'
  | 'v4_log'
  | 'blueprint'
  | 'protocol'
  | 'progress'
  | 'roadmap';

export function DocsView({ docs }: { docs: Record<string, string> | null }) {
  const [tab, setTab] = useState<DocKey>('v4_2_id_brain');

  if (!docs) {
    return (
      <div className="border border-slate-200 bg-white p-8 text-sm text-slate-600">
        Memuat dokumen jangkar riset...
      </div>
    );
  }

  const tabs: Array<{ id: DocKey; label: string; path: string }> = [
    { id: 'v4_2_id_brain', label: 'V4.2 PCE & ID Brain', path: 'docs/V4_2_ID_BRAIN_REPORT.md' },
    { id: 'v4_iter_train', label: 'V4.1 Training Iteratif', path: 'docs/V4_ITERATIVE_TRAINING_REPORT.md' },
    { id: 'v4_arch_speed', label: 'V4.1 Audit & Kecepatan', path: 'docs/V4_ARCH_SPEED_AUDIT.md' },
    { id: 'v4_ds_bench', label: 'Dataset Benchmark', path: 'docs/V4_DATASET_BENCHMARK.md' },
    { id: 'v4_ds_audit', label: 'Audit Dataset', path: 'docs/V4_DATASET_AUDIT.md' },
    { id: 'v4_ds_sources', label: 'Sumber Legal', path: 'docs/V4_DATASET_SOURCES.md' },
    { id: 'v4_ds_arch', label: 'Arsitektur Dataset', path: 'docs/V4_DATASET_ARCHITECTURE.md' },
    { id: 'v4_ds_pipeline', label: 'Pipeline QC', path: 'docs/V4_DATASET_PIPELINE.md' },
    { id: 'v4_ds_quality', label: 'Kualitas & Karantina', path: 'docs/V4_DATASET_QUALITY_REPORT.md' },
    { id: 'v4_ds_stats', label: 'Statistik Korpus', path: 'docs/V4_DATASET_STATISTICS.md' },
    { id: 'v4_ds_cmkb', label: 'Ingesti CMKB', path: 'docs/V4_MKB_KNOWLEDGE_INGESTION.md' },
    { id: 'v4_ds_regression', label: 'Regresi Dataset', path: 'docs/V4_DATASET_REGRESSION_REPORT.md' },
    { id: 'v4_arch', label: 'V4 Arsitektur', path: 'docs/V4_ARCHITECTURE.md' },
    { id: 'v4_mkb', label: 'V4 Riset MKB', path: 'docs/V4_MKB_RESEARCH.md' },
    { id: 'v4_train', label: 'V4 Training', path: 'docs/V4_TRAINING_REPORT.md' },
    { id: 'v4_bench', label: 'V4 Benchmark', path: 'docs/V4_BENCHMARK_REPORT.md' },
    { id: 'v4_security', label: 'V4 Keamanan', path: 'docs/V4_SECURITY_AUDIT.md' },
    { id: 'v4_audit', label: 'V4 Audit Ars.', path: 'docs/V4_ARCHITECTURE_AUDIT.md' },
    { id: 'v4_regression', label: 'V4 Regresi', path: 'docs/V4_REGRESSION_REPORT.md' },
    { id: 'v4_log', label: 'V4 Log Eksp.', path: 'docs/V4_EXPERIMENT_LOG.md' },
    { id: 'blueprint', label: 'Research Blueprint', path: 'docs/RESEARCH_BLUEPRINT.md' },
    { id: 'protocol', label: 'Benchmark Protocol', path: 'docs/BENCHMARK_PROTOCOL.md' },
    { id: 'progress', label: 'Progress Log', path: 'docs/PROGRESS_LOG.md' },
    { id: 'roadmap', label: 'Roadmap Fluency', path: 'docs/ROADMAP_FLUENCY.md' },
  ];

  const active = tabs.find((t) => t.id === tab) ?? tabs[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div
          className="flex flex-wrap items-center gap-1 border border-slate-200 bg-slate-100 p-0.5"
          role="group"
          aria-label="Pilih dokumen jangkar"
        >
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`whitespace-nowrap px-3 py-1.5 text-xs transition-colors ${
                tab === t.id ? 'bg-white font-semibold text-slate-900' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        <span className="font-mono text-xs text-slate-500">{active.path}</span>
      </div>

      <article className="border border-slate-200 bg-white p-6 md:p-8">
        <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-slate-800">
          {docs[tab] || 'Dokumen kosong.'}
        </pre>
      </article>
    </div>
  );
}
