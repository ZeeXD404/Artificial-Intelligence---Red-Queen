import { useState } from 'react';

export function DocsView({
  docs,
}: {
  docs: { blueprint: string; protocol: string; progress: string; roadmap?: string } | null;
}) {
  const [tab, setTab] = useState<'blueprint' | 'protocol' | 'progress' | 'roadmap'>('blueprint');

  if (!docs) {
    return (
      <div className="border border-slate-200 bg-white p-8 text-sm text-slate-600">
        Memuat dokumen jangkar riset...
      </div>
    );
  }

  const tabs: Array<{ id: 'blueprint' | 'protocol' | 'progress' | 'roadmap'; label: string; path: string }> = [
    { id: 'blueprint', label: 'Research Blueprint', path: 'docs/RESEARCH_BLUEPRINT.md' },
    { id: 'protocol', label: 'Benchmark Protocol', path: 'docs/BENCHMARK_PROTOCOL.md' },
    { id: 'progress', label: 'Progress Log', path: 'docs/PROGRESS_LOG.md' },
    { id: 'roadmap', label: 'Roadmap Fluency', path: 'docs/ROADMAP_FLUENCY.md' },
  ];

  const active = tabs.find((t) => t.id === tab)!;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div className="flex flex-wrap items-center gap-1 border border-slate-200 bg-slate-100 p-0.5" role="group" aria-label="Pilih dokumen jangkar">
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
