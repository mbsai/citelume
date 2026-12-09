import React, { useState } from 'react';
import { downloadReportFromServer } from '../utils/api';
import ProtocolCard from './ProtocolCard';
import SourceCheck from './SourceCheck';
import Icon from './Icon';
import RiskOfBiasTable from './RiskOfBiasTable';

// Each citation button passes the sentence it sits in, so the claim can be checked against the cited study
function renderCitationsOnly(text, onCitationClick, keyPrefix) {
  return text.split(/(?<=[.!?])(\s+)/).map((sentence, si) => (
    <React.Fragment key={`${keyPrefix}-s${si}`}>
      {renderSentenceCitations(sentence, onCitationClick, `${keyPrefix}-s${si}`)}
    </React.Fragment>
  ));
}

function renderSentenceCitations(sentence, onCitationClick, keyPrefix) {
  const parts = sentence.split(/(\[\d+(?:,\s*\d+)*\])/g);
  return parts.map((part, i) => {
    const idx = `${keyPrefix}-${i}`;
    const match = part.match(/^\[(\d+(?:,\s*\d+)*)\]$/);
    if (match) {
      const nums = match[1].split(',').map((s) => parseInt(s.trim(), 10));
      return (
        <span key={idx} className="whitespace-nowrap">
          {nums.map((num) => (
            <button
              key={num}
              onClick={() => onCitationClick && onCitationClick(num, sentence.trim())}
              className="cite-key align-[1px]"
              title={`Check this against study [${num}]`}
            >
              [{num}]
            </button>
          ))}
        </span>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

// Citations become buttons; **text** is shown in bold (used for the labelled parts of a PRISMA report)
export function renderCitedText(text, onCitationClick) {
  if (!text) return null;
  return text.split(/(\*\*[^*]+\*\*)/g).map((chunk, i) => {
    const bold = chunk.match(/^\*\*([^*]+)\*\*$/);
    if (bold) {
      return (
        <strong key={`b${i}`} className="font-semibold text-slate-900">
          {renderCitationsOnly(bold[1], onCitationClick, `b${i}`)}
        </strong>
      );
    }
    return <React.Fragment key={`t${i}`}>{renderCitationsOnly(chunk, onCitationClick, `t${i}`)}</React.Fragment>;
  });
}

const STAGE_LABELS = { appraisal: 'Appraisal', synthesis: 'Synthesis', reporting: 'Reporting', gap: 'Gaps' };

// PRISMA 2020 flow diagram for a systematic-style review: each stage with its exclusions beside it
function PrismaFlowFull({ flow }) {
  const box = 'rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-800';
  const side = 'rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-600';
  const arrow = <div className="text-center text-slate-400 text-xs leading-none py-1">▼</div>;
  const reasons = (obj) =>
    Object.entries(obj || {}).map(([r, n]) => (
      <div key={r}>
        {r}: <strong>{n}</strong>
      </div>
    ));
  const stage = (label, main, aside) => (
    <div className="grid grid-cols-[5.5rem_1fr] sm:grid-cols-[6.5rem_1fr_1fr] gap-2 items-stretch">
      <div className="rounded-md bg-indigo-600 text-white text-[11px] font-semibold flex items-center justify-center text-center px-1">
        {label}
      </div>
      <div className={box}>{main}</div>
      <div className={`${side} col-start-2 sm:col-start-auto`}>{aside}</div>
    </div>
  );
  const bySource = Object.entries(flow.identified_by_source || {});
  const removedBefore = Object.values(flow.removed_before_screening || {}).reduce((a, b) => a + b, 0);
  const excludedElig = Object.values(flow.excluded_at_eligibility || {}).reduce((a, b) => a + b, 0);
  return (
    <div className="max-w-3xl mx-auto my-3 space-y-0">
      {stage(
        'Identification',
        <>
          <div className="font-semibold">Records identified: {flow.identified_total}</div>
          {bySource.map(([s, n]) => (
            <div key={s} className="text-[11px] text-slate-500">
              {s}: {n}
            </div>
          ))}
          {Object.entries(flow.identified_other_methods || {}).map(([s, n]) => (
            <div key={s} className="text-[11px] text-slate-700 mt-1">
              Identified by other methods ({s.toLowerCase()}): <strong>{n}</strong>
            </div>
          ))}
        </>,
        <>
          <div className="font-semibold text-slate-700">Removed before screening</div>
          <div>
            Duplicates: <strong>{flow.duplicates_removed}</strong>
          </div>
          {removedBefore > 0 && reasons(flow.removed_before_screening)}
        </>,
      )}
      {arrow}
      {stage(
        'Screening',
        <div className="font-semibold">Records screened (title & abstract): {flow.screened}</div>,
        <>
          <div className="font-semibold text-slate-700">Records excluded: {flow.excluded_at_screening}</div>
          {reasons(flow.excluded_at_screening_reasons)}
        </>,
      )}
      {arrow}
      {stage(
        'Eligibility',
        <div className="font-semibold">Records assessed for eligibility: {flow.assessed_for_eligibility}</div>,
        <>
          <div className="font-semibold text-slate-700">Excluded, with reasons: {excludedElig}</div>
          {reasons(flow.excluded_at_eligibility)}
        </>,
      )}
      {arrow}
      {stage(
        'Included',
        <>
          <div className="font-semibold">Eligible studies: {flow.eligible}</div>
          <div className="mt-1 font-semibold text-emerald-700">
            Studies included in the synthesis: {flow.included_in_synthesis || flow.included}
          </div>
          <div className="text-[11px] text-slate-500">Full text retrieved: {flow.full_text_retrieved}</div>
        </>,
        <>
          {flow.beyond_study_limit > 0 && (
            <div>
              Eligible but beyond the {flow.study_limit}-study limit: <strong>{flow.beyond_study_limit}</strong> (listed
              in the appendix)
            </div>
          )}
          {flow.excluded_at_extraction > 0 && (
            <div>
              Found not to address the question during data extraction: <strong>{flow.excluded_at_extraction}</strong>
            </div>
          )}
          {!flow.beyond_study_limit && !flow.excluded_at_extraction && <div>All eligible studies were synthesised.</div>}
        </>,
      )}
    </div>
  );
}

// PRISMA 2020-style flow of records, built from the pipeline's real counts
function PrismaFlow({ flow }) {
  if (flow.assessed_for_eligibility || flow.eligible) return <PrismaFlowFull flow={flow} />;
  const box = 'rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-800 text-center';
  const arrow = <div className="text-center text-slate-400 text-xs leading-none py-0.5">▼</div>;
  const bySource = Object.entries(flow.identified_by_source || {})
    .map(([src, n]) => `${src}: ${n}`)
    .join(' · ');
  return (
    <div className="max-w-md mx-auto">
      <div className={box}>
        <div className="font-semibold">Records identified: {flow.identified_total}</div>
        {bySource && <div className="text-[11px] text-slate-500 mt-0.5">{bySource}</div>}
        {Object.entries(flow.identified_other_methods || {}).map(([s, n]) => (
          <div key={s} className="text-[11px] text-slate-700 mt-0.5">
            Identified by other methods ({s.toLowerCase()}): {n}
          </div>
        ))}
      </div>
      {arrow}
      <div className={box}>Duplicates removed: {flow.duplicates_removed}</div>
      {arrow}
      <div className={box}>
        Records screened (title & abstract): {flow.screened}
        <div className="text-[11px] text-slate-500 mt-0.5">Excluded by relevance ranking: {flow.excluded_at_screening}</div>
      </div>
      {arrow}
      <div className={`${box} border-emerald-400 bg-emerald-50 font-semibold`}>Studies included: {flow.included}</div>
    </div>
  );
}

// Review type, PRISMA flow, search strategy, and every source-cited rule applied to this search
function ReviewProtocolPanel({ protocol }) {
  const [showSearch, setShowSearch] = useState(false);
  const [showRules, setShowRules] = useState(false);
  if (!protocol) return null;
  const rules = protocol.rules_applied || [];
  const strategies = Object.entries(protocol.search_strategies || {});
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
      <div>
        <h2 className="text-base font-semibold text-slate-900">Review Method & Frameworks Applied</h2>
        <p className="text-xs text-slate-500 mt-0.5">
          {protocol.framework_label} · Findings organisation: {protocol.organization_label}
        </p>
      </div>

      {protocol.disclosure && (
        <div className="text-xs bg-amber-50 border border-amber-300 text-amber-900 rounded-lg px-3 py-2">
          {protocol.disclosure}
        </div>
      )}

      {protocol.flow && <PrismaFlow flow={protocol.flow} />}

      {(protocol.eligibility_criteria || []).length > 0 && (
        <div>
          <h3 className="text-xs font-semibold text-slate-700 mb-1">Eligibility & Screening</h3>
          <ul className="list-disc pl-5 text-xs text-slate-700 space-y-0.5">
            {protocol.eligibility_criteria.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </div>
      )}

      {strategies.length > 0 && (
        <div>
          <button
            type="button"
            onClick={() => setShowSearch((v) => !v)}
            className="text-xs font-semibold text-indigo-700 hover:underline"
          >
            {showSearch ? '▲ Hide' : '▼ Show'} full search strategy ({strategies.length} sources)
          </button>
          {showSearch && (
            <div className="mt-2 space-y-2">
              {strategies.map(([src, queries]) => (
                <div key={src}>
                  <div className="text-xs font-semibold text-slate-800">{src}</div>
                  {queries.map((q) => (
                    <code key={q} className="block text-[11px] text-slate-600 bg-slate-50 rounded px-2 py-1 mt-1 break-words">
                      {q}
                    </code>
                  ))}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      <div>
        <button
          type="button"
          onClick={() => setShowRules((v) => !v)}
          className="text-xs font-semibold text-indigo-700 hover:underline"
        >
          {showRules ? '▲ Hide' : '▼ Show'} methodology rules applied ({rules.length})
        </button>
        {showRules && (
          <ul className="mt-2 space-y-1.5">
            {rules.map((r) => (
              <li key={r.rule_id} className="text-xs text-slate-700 border-l-2 border-indigo-200 pl-2">
                <span className="font-semibold text-slate-500">{STAGE_LABELS[r.stage] || r.stage}:</span> {r.text}{' '}
                <span className="text-slate-500">— {r.sources.join('; ')}</span>
                {r.enforcement !== 'prompt' && (
                  <span className="ml-1 px-1.5 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 text-[11px] font-semibold">
                    checked by code
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>

      {(protocol.framework_citations || []).length > 0 && (
        <div className="text-[11px] text-slate-500 space-y-0.5 border-t border-slate-100 pt-3">
          {protocol.framework_citations.map((c) => (
            <div key={c}>{c}</div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function SynthesisPanel({ data, onSelectPaper, onRobChange }) {
  const [bibStyle, setBibStyle] = useState('apa');
  const [exportingFormat, setExportingFormat] = useState('');
  const [highlightedRef, setHighlightedRef] = useState(null);
  const [sourceCheck, setSourceCheck] = useState(null);
  const [showDecomposition, setShowDecomposition] = useState(false);
  const [exportOpts, setExportOpts] = useState({
    include_evidence_table: true,
    include_gap_matrix: true,
    include_network_summary: true,
    include_hf_models: true,
  });

  if (!data) return null;
  const isPrisma = data.review_protocol?.framework_id === 'systematic_prisma';
  const {
    consensus = {},
    executive_answer,
    sections = [],
    bibliography = [],
    sub_queries = [],
    decomposition_plan,
  } = data;

  const handleExport = async (fmt) => {
    setExportingFormat(fmt);
    try {
      await downloadReportFromServer(fmt, data, exportOpts);
    } catch (err) {
      alert(`Export error: ${err.message}`);
    } finally {
      setExportingFormat('');
    }
  };

  const showReference = (idx) => {
    setHighlightedRef(idx);
    const el = document.getElementById(`bib-entry-${idx}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  // A citation opens the source check for the sentence it sits in; without a sentence it goes to the reference
  const handleCitationClick = (idx, sentence) => {
    const paper = (data.papers || []).find((p) => p.citation_index === idx);
    if (paper && onSelectPaper) onSelectPaper(paper);
    if (paper && sentence) {
      setHighlightedRef(idx);
      setSourceCheck({ idx, sentence });
    } else {
      showReference(idx);
    }
  };

  const toggleExportOpt = (key) => {
    setExportOpts((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    // The references sit beside the text when this panel has room for both (a container query, so it follows the
    // space left by the history panel as well as the window), and after the text otherwise
    <div className="@container">
    <div className="space-y-5 @[960px]:space-y-0 @[960px]:grid @[960px]:grid-cols-[minmax(0,880px)_minmax(300px,1fr)] @[960px]:gap-6 @[960px]:items-start">
      <div className="space-y-5 min-w-0">
      {/* The question, and how the included studies agree on it */}
      <div className="relative overflow-hidden bg-white border border-slate-200 rounded-xl p-4 md:p-6">
        <span className="absolute inset-y-0 left-0 w-1 bg-indigo-600" aria-hidden="true" />
        <p className="text-xs font-medium text-indigo-700">
          {data.mode === 'deep_research' ? 'Guided review' : 'Quick answer'}
        </p>
        <h2 className="mt-1 mb-4 text-xl md:text-2xl font-semibold tracking-tight text-slate-900 break-words">
          {data.query}
        </h2>
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 mb-2">
          <h3 className="text-sm font-semibold text-slate-900">
            How the studies agree
            <span className="ml-2 font-normal text-slate-500">{consensus.direction || consensus.consensus_verdict || 'Synthesized'}</span>
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600 tabular">
          <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-emerald-500" />Supporting <span className="font-mono text-slate-900">{consensus.supporting_pct || 0}%</span>{consensus.direction ? <span className="font-mono text-slate-400">({consensus.supporting_n || 0})</span> : null}</span>
          <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-amber-400" />Mixed <span className="font-mono text-slate-900">{consensus.mixed_pct || 0}%</span>{consensus.direction ? <span className="font-mono text-slate-400">({consensus.mixed_n || 0})</span> : null}</span>
          <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-rose-500" />Contradicting <span className="font-mono text-slate-900">{consensus.contradicting_pct || 0}%</span>{consensus.direction ? <span className="font-mono text-slate-400">({consensus.contradicting_n || 0})</span> : null}</span>
        </div>
        <div className="mt-2 mb-3 w-full h-3 rounded-full overflow-hidden bg-slate-100 flex gap-0.5">
          <div style={{ width: `${consensus.supporting_pct || 0}%` }} className="bg-emerald-500 transition-[width] duration-500" />
          <div style={{ width: `${consensus.mixed_pct || 0}%` }} className="bg-amber-400 transition-[width] duration-500" />
          <div style={{ width: `${consensus.contradicting_pct || 0}%` }} className="bg-rose-500 transition-[width] duration-500" />
        </div>
        {consensus.direction && consensus.consensus_verdict &&
          consensus.consensus_verdict.trim().toLowerCase() !== consensus.direction.toLowerCase() && (
            <p className="mb-2 text-[13px] text-slate-600">
              <span className="text-slate-500">Overall reading: </span>
              <span className="font-medium text-slate-800">{consensus.consensus_verdict}</span>
              <span className="text-slate-400">
                {' '}· the bar counts each of the {consensus.total_evaluated} rated studies by its own direction of effect;
                the overall reading judges the answer to the question
              </span>
            </p>
          )}
        {consensus.consensus_summary && (
          <p className="text-sm leading-6 text-slate-600">
            {renderCitedText(consensus.consensus_summary, handleCitationClick)}
          </p>
        )}
      </div>

      {/* Multi-API Query Decomposition Plan */}
      {decomposition_plan ? (
        <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[13px] font-medium text-slate-900">
                How the question was searched
              </span>
              <span className="text-xs text-slate-500">
                Field: {decomposition_plan.detected_domain}
              </span>
              {(decomposition_plan.extracted_technical_entities || []).map((ent, i) => (
                <span
                  key={i}
                  className="px-1.5 rounded bg-slate-100 text-slate-700 font-mono text-[11px] leading-5"
                >
                  {ent}
                </span>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setShowDecomposition((v) => !v)}
              aria-expanded={showDecomposition}
              className="h-8 px-2 rounded-md inline-flex items-center gap-1 text-[13px] text-slate-600 hover:text-slate-900 hover:bg-slate-100 transition-colors"
            >
              {showDecomposition
                ? 'Hide the searches'
                : `Show the ${decomposition_plan.search_facets?.length || 0} searches run on each database`}
              <Icon name="chevronDown" size={14} className={showDecomposition ? 'rotate-180' : ''} />
            </button>
          </div>

          {showDecomposition && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-slate-200">
              {(decomposition_plan.search_facets || []).map((facet, fIdx) => (
                <div
                  key={fIdx}
                  className="bg-slate-50 border border-slate-200 rounded-lg p-3 text-xs space-y-1.5 min-w-0 break-words"
                >
                  <div className="font-semibold text-slate-800 text-xs">{facet.facet_name}</div>
                  {facet.facet_intent && (
                    <div className="text-[11px] text-slate-500">{facet.facet_intent}</div>
                  )}
                  <div className="space-y-1 pt-1 font-mono text-[11px]">
                    <div>
                      <span className="text-slate-500">PubMed: </span>
                      <span className="text-slate-700">{facet.queries?.pubmed}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">Semantic Scholar: </span>
                      <span className="text-slate-700">{facet.queries?.semantic_scholar}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">arXiv: </span>
                      <span className="text-slate-700">{facet.queries?.arxiv}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">bioRxiv/medRxiv: </span>
                      <span className="text-slate-700">
                        {(facet.queries?.biorxiv_medrxiv || []).join(' | ')}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500">Hugging Face: </span>
                      <span className="text-slate-700">{facet.queries?.hugging_face}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : null}

      {/* Executive Answer & Synthesis Sections */}
      <article className="bg-white border border-slate-200 rounded-xl px-4 py-5 sm:px-6 md:px-8 md:py-7 space-y-6">
        <div>
          <h2 className="text-xl font-semibold text-slate-900 tracking-tight mb-3">
            {isPrisma ? 'Abstract' : (sections[0]?.heading || '').startsWith('B.') ? 'A. Summary answer' : 'Summary answer'}
          </h2>
          <div className="text-[16px] text-slate-800 leading-7 whitespace-pre-line">
            {renderCitedText(executive_answer, handleCitationClick)}
          </div>
        </div>

        {sections.map((sec, idx) => (
          <section key={idx} className="border-t border-slate-200 pt-6">
            <h3 className="text-base font-semibold text-slate-900 mb-2 flex items-center gap-2"><span className="w-1 h-4 rounded-full bg-indigo-500" aria-hidden="true" />{sec.heading}</h3>
            <div className="text-[16px] text-slate-700 leading-7 whitespace-pre-line">
              {renderCitedText(sec.content, handleCitationClick)}
            </div>
            {sec.figure === 'prisma_flow' && data.review_protocol?.flow && (
              <PrismaFlow flow={data.review_protocol.flow} />
            )}
            {sec.figure === 'risk_of_bias' && (
              <RiskOfBiasTable
                papers={data.papers}
                corpusId={data.corpus_id}
                onCitationClick={handleCitationClick}
                onRobChange={onRobChange}
              />
            )}
          </section>
        ))}
      </article>

      {/* Download the report */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 md:p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-slate-900">Download the report</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {data.mode === 'deep_research' ? 'Guided review, up to 60 studies' : 'Quick answer, up to 20 studies'} ·{' '}
              <span className="font-mono">{bibliography.length}</span> deduplicated studies, inline citations and the full bibliography
            </p>
          </div>
          <div className="flex items-center gap-2">
            {['pdf', 'md', 'txt'].map((fmt) => (
              <button
                key={fmt}
                onClick={() => handleExport(fmt)}
                disabled={exportingFormat === fmt}
                className={`h-8 px-3 rounded-md inline-flex items-center gap-1.5 text-[13px] font-medium transition-colors disabled:opacity-60 ${
                  fmt === 'pdf'
                    ? 'bg-indigo-600 hover:bg-indigo-700 text-white'
                    : 'bg-white border border-slate-300 hover:bg-slate-50 text-slate-800'
                }`}
              >
                <Icon name="download" size={14} />
                {exportingFormat === fmt ? 'Exporting' : `.${fmt}`}
              </button>
            ))}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-3 border-t border-slate-200 text-[13px] text-slate-700">
          <span className="text-slate-500">Also include</span>
          {[
            ['include_evidence_table', 'Evidence table'],
            ['include_gap_matrix', 'Open questions'],
            ['include_network_summary', 'Literature map summary'],
            ['include_hf_models', 'Hugging Face models'],
          ].map(([key, label]) => (
            <label key={key} className="inline-flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={!!exportOpts[key]}
                onChange={() => toggleExportOpt(key)}
                className="accent-indigo-600"
              />
              <span>{label}</span>
            </label>
          ))}
          <span className="text-xs text-slate-400">The synthesis and bibliography are always included</span>
        </div>
      </div>

      <ProtocolCard protocol={data.protocol} />

      <ReviewProtocolPanel protocol={data.review_protocol} />

      {sourceCheck && (
        <SourceCheck
          claim={sourceCheck.sentence}
          paper={(data.papers || []).find((p) => p.citation_index === sourceCheck.idx)}
          onClose={() => setSourceCheck(null)}
          onShowReference={() => {
            const idx = sourceCheck.idx;
            setSourceCheck(null);
            showReference(idx);
          }}
        />
      )}

      </div>

      {/* Bibliography: beside the text on wide screens, after it otherwise */}
      <div className="bg-white border border-slate-200 rounded-xl px-4 py-5 sm:px-6 @[960px]:sticky @[960px]:top-[calc(var(--header-h,56px)+24px)] @[960px]:max-h-[calc(100vh-var(--header-h,56px)-48px)] @[960px]:overflow-y-auto">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 mb-1 border-b border-slate-200 @[960px]:sticky @[960px]:-top-5 @[960px]:-mt-5 @[960px]:pt-5 @[960px]:bg-white @[960px]:z-10">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              References <span className="font-mono text-sm font-normal text-slate-400">{bibliography.length}</span>
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Every citation key from [1] to [{bibliography.length}] above points to an entry here.
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 rounded-lg bg-slate-100">
            {['apa', 'ieee', 'bibtex'].map((st) => (
              <button
                key={st}
                onClick={() => setBibStyle(st)}
                aria-pressed={bibStyle === st}
                className={`h-7 px-2.5 rounded-md text-xs transition-colors ${
                  bibStyle === st
                    ? 'bg-white text-slate-900 font-medium ring-1 ring-slate-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {st === 'bibtex' ? 'BibTeX' : st.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <ol className="divide-y divide-slate-200">
          {bibliography.map((bib) => (
            <li
              key={bib.index}
              id={`bib-entry-${bib.index}`}
              className={`py-3 px-2 -mx-2 rounded-md text-[13px] transition-colors scroll-mt-32 ${
                highlightedRef === bib.index ? 'bg-indigo-50 text-slate-900' : 'text-slate-700'
              }`}
            >
              {bibStyle === 'bibtex' ? (
                <pre className="font-mono text-[11px] overflow-x-auto whitespace-pre-wrap text-slate-700">
                  {bib.bibtex}
                </pre>
              ) : (
                <div className="grid grid-cols-[2.5rem_minmax(0,1fr)] gap-x-2 gap-y-1">
                  <span className="font-mono text-[11px] leading-6 text-indigo-700">[{bib.index}]</span>
                  <div className="leading-6 break-words">
                    <span>
                      {bibStyle === 'apa'
                        ? bib.apa_formatted.replace(/^\[\d+\]\s*/, '')
                        : bib.ieee_formatted.replace(/^\[\d+\]\s*/, '')}
                    </span>
                  </div>
                  {bib.url && (
                    <a
                      href={bib.url}
                      target="_blank"
                      rel="noreferrer"
                      className="col-start-2 -ml-2 h-7 px-2 rounded-md inline-flex items-center gap-1 self-start text-xs text-slate-600 hover:text-indigo-700 hover:bg-slate-100 transition-colors"
                    >
                      Open source
                      <Icon name="external" size={14} />
                    </a>
                  )}
                </div>
              )}
            </li>
          ))}
        </ol>
      </div>
    </div>
    </div>
  );
}
