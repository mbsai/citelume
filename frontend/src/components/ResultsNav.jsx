// The result views as one tab strip inside the sticky header, so they stay one click away while reading, and the
// summary that opens every result. Each view keeps one colour everywhere (its tab and its icon), so it is easy to
// find again. A view with nothing in it (no Hugging Face resources) is left out.
import Icon from './Icon';

// Static class strings so the Tailwind CDN sees every colour
const HUES = {
  indigo: { tile: 'bg-indigo-100 text-indigo-700', on: 'bg-indigo-50 ring-indigo-200', bar: 'bg-indigo-600' },
  teal: { tile: 'bg-teal-100 text-teal-700', on: 'bg-teal-50 ring-teal-200', bar: 'bg-teal-600' },
  amber: { tile: 'bg-amber-100 text-amber-700', on: 'bg-amber-50 ring-amber-200', bar: 'bg-amber-500' },
  violet: { tile: 'bg-violet-100 text-violet-700', on: 'bg-violet-50 ring-violet-200', bar: 'bg-violet-600' },
  rose: { tile: 'bg-rose-100 text-rose-700', on: 'bg-rose-50 ring-rose-200', bar: 'bg-rose-500' },
};

export function resultSections(result) {
  const gaps = result?.gap_matrix?.structured_gaps?.length || 0;
  const hf = result?.hf_resources?.length || 0;
  return [
    {
      id: 'synthesis',
      icon: 'synthesis',
      hue: 'indigo',
      title: 'Synthesis',
      desc: 'Cited answer, agreement meter and references',
      count: result?.bibliography?.length || 0,
      unit: 'refs',
    },
    {
      id: 'evidence',
      icon: 'table',
      hue: 'teal',
      title: 'Evidence table',
      desc: 'Design, sample, results and appraisal of each study',
      count: result?.papers?.length || 0,
      unit: 'studies',
    },
    {
      id: 'gap_matrix',
      icon: 'question',
      hue: 'amber',
      title: 'Open questions',
      desc: 'Open questions the authors state, and where the studies disagree',
      count: gaps,
      unit: gaps === 1 ? 'item' : 'items',
    },
    {
      id: 'network',
      icon: 'network',
      hue: 'violet',
      title: 'Literature map',
      desc: 'How the studies cite and cluster around each other',
      count: result?.graph?.nodes?.length || 0,
      unit: 'nodes',
    },
    {
      id: 'huggingface',
      icon: 'database',
      hue: 'rose',
      title: 'Models and datasets',
      desc: 'Related Hugging Face models and datasets',
      count: hf,
      unit: 'found',
      hidden: hf === 0,
    },
  ].filter((s) => !s.hidden);
}

export function ResultsTabStrip({ result, activeTab, onSelect }) {
  const sections = resultSections(result);
  return (
    <nav aria-label="Result views" className="border-t border-slate-200 bg-white">
      <div
        className="max-w-[1600px] mx-auto px-4 md:px-6 py-2 flex gap-1.5 overflow-x-auto"
        style={{ scrollbarWidth: 'none' }}
        role="tablist"
      >
        {sections.map((s) => {
          const active = activeTab === s.id;
          const h = HUES[s.hue];
          return (
            <button
              key={s.id}
              type="button"
              role="tab"
              aria-selected={active}
              title={s.desc}
              onClick={() => onSelect(s.id)}
              className={`shrink-0 inline-flex items-center gap-2.5 h-11 pl-1.5 pr-3.5 rounded-lg text-sm transition-colors ${
                active ? `${h.on} ring-1 text-slate-900 font-medium` : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
              }`}
            >
              <span className={`w-8 h-8 rounded-md inline-flex items-center justify-center ${h.tile}`}>
                <Icon name={s.icon} size={18} />
              </span>
              <span>{s.title}</span>
              <span className="font-mono text-[11px] text-slate-500 tabular">{s.count}</span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}

// The first card of every result: how the included studies were chosen, as four figures from search to inclusion,
// with the details (what was searched for, what was removed, how each study was scored) opening in place
export function ResultsSummary({ result, children }) {
  const r = result?.selection_report || {};
  const papers = result?.papers || [];
  const fullText = papers.filter((p) => p.full_text_source).length;
  const removed = Object.values(r.excluded || {}).reduce((a, v) => a + v, 0);
  const included = r.included ?? papers.length;
  const cards = [
    [r.records_found, 'Records found', r.duplicates_merged != null ? `${r.duplicates_merged} duplicates merged` : 'returned by the searches'],
    [r.unique_records, 'Unique records', removed ? `${removed} removed in screening` : 'screened'],
    [r.eligible, 'Eligible', 'each scored out of 100'],
    [included, 'Included', `${fullText} read in full text${r.target_count ? ` · limit ${r.target_count}` : ''}`],
  ].filter(([v]) => v !== undefined && v !== null);
  return (
    <section aria-label="How the studies were chosen" className="rounded-xl border border-slate-200 bg-white p-4 md:p-6">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-base font-semibold text-slate-900">How these {included} studies were chosen</h2>
        <p className="text-xs text-slate-500">
          {result?.mode === 'deep_research' ? 'Guided review' : 'Quick answer'} · top {included} of {r.eligible ?? '?'} eligible
          by a published 100-point score
        </p>
      </div>

      {cards.length > 0 && (
        <ol className="mt-4 grid grid-cols-2 lg:grid-cols-4 gap-3">
          {cards.map(([v, label, note], i) => {
            const last = i === cards.length - 1;
            return (
              <li
                key={label}
                className={`relative rounded-lg border p-3 md:p-4 ${
                  last ? 'border-indigo-200 bg-indigo-50' : 'border-slate-200 bg-slate-50'
                }`}
              >
                <div className={`text-xs ${last ? 'text-indigo-700 font-medium' : 'text-slate-500'}`}>
                  <span className="font-mono text-[11px] text-slate-400 mr-1.5">{i + 1}</span>
                  {label}
                </div>
                <div className={`mt-2 font-mono text-2xl md:text-[28px] leading-none tabular ${last ? 'text-indigo-700' : 'text-slate-900'}`}>
                  {Number(v).toLocaleString()}
                </div>
                <div className="mt-2 text-xs text-slate-500">{note}</div>
                {!last && (
                  <Icon
                    name="chevronDown"
                    size={16}
                    className="hidden lg:block absolute top-1/2 -right-[14px] -translate-y-1/2 -rotate-90 text-slate-300 bg-white rounded-full"
                  />
                )}
              </li>
            );
          })}
        </ol>
      )}
      {children && <div className="mt-4 pt-3 border-t border-slate-200">{children}</div>}
    </section>
  );
}
