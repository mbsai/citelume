import React, { useState, useEffect, useRef } from 'react';
import ApiConfigModal from './components/ApiConfigModal';
import SynthesisPanel from './components/SynthesisPanel';
import EvidenceTable from './components/EvidenceTable';
import LiteratureGraph from './components/LiteratureGraph';
import PoolMap from './components/PoolMap';
import KnowledgeGapMatrix from './components/KnowledgeGapMatrix';
import HuggingFacePanel from './components/HuggingFacePanel';
import { ResultsTabStrip, ResultsSummary } from './components/ResultsNav';
import Icon from './components/Icon';
import SelectionPanel from './components/SelectionPanel';
import {
  analyseCorpus,
  createCorpus,
  fetchCorpusMap,
  overrideScreening,
  fetchDemoStatus,
  fetchModelScale,
  fetchSearchProgress,
  reselectCorpus,
  runGapMap,
  runLiteratureSearch,
} from './utils/api';
import AnalysisChoice from './components/AnalysisChoice';
import { GapMapSetup, GapMapView } from './components/GapMap';
import GuidedReview from './components/GuidedReview';

// Default LLM: NVIDIA Nemotron 3 Ultra (free) on OpenRouter, the model the public demo runs without a key.
// Bump CONFIG_VERSION when the default LLM changes, so saved settings that were never set by hand move to it.
const CONFIG_VERSION = 2;
const DEFAULT_LLM = {
  llm_provider: 'openrouter',
  llm_model: 'nvidia/nemotron-3-ultra-550b-a55b:free',
  llm_base_url: '',
  llm_fallback_models: ['nvidia/nemotron-3.5-super-vl:free', 'nvidia/nemotron-3.5-lightning:free'],
};
const DEFAULT_CONFIG = {
  ...DEFAULT_LLM,
  config_version: CONFIG_VERSION,
  llm_api_key: '',
  provider_keys: {},
  provider_models: {},
  provider_base_urls: {},
  pubmed_api_key: '',
  s2_api_key: '',
  hf_api_key: '',
  arxiv_api_key: '',
  biorxiv_api_key: '',
  enable_pubmed: true,
  enable_arxiv: true,
  enable_biorxiv: true,
  enable_s2: true,
  enable_openalex: true,
  enable_clinicaltrials: true,
  enable_hf: true,
  enable_fulltext: true,
};

// Field selector: '' lets the backend auto-detect the domain from the query
const DOMAIN_OPTIONS = [
  ['', 'Auto-detect from question'],
  ['biomedical_clinical', 'Biomedical & Clinical'],
  ['chemistry', 'Chemistry'],
  ['physics', 'Physics'],
  ['mathematics', 'Mathematics'],
  ['computer_science_ai', 'Computer Science & AI'],
  ['engineering_materials', 'Engineering & Materials'],
  ['social_sciences', 'Social Sciences'],
  ['humanities_interdisciplinary', 'Humanities'],
  ['interdisciplinary_biomedical_ai', 'Interdisciplinary Biomedical AI'],
];

// Deep Research review frameworks (how the review is reported) and body organisations (how findings are arranged)
const REVIEW_FRAMEWORK_OPTIONS = [
  ['narrative', 'Narrative review (SANRA)'],
  ['systematic_prisma', 'Systematic-style (PRISMA 2020)'],
  ['scoping', 'Scoping review (PRISMA-ScR)'],
];
const ORGANIZATION_OPTIONS = [
  ['thematic', 'Thematic'],
  ['chronological', 'Chronological'],
  ['methodological', 'Methodological'],
  ['theoretical', 'Theoretical'],
];

// Shown until the backend reports its first stage via /api/search-progress
const INITIAL_PROGRESS = { stage: 0, total: 6, label: 'Starting search...', detail: '' };

const formatElapsed = (secs) => {
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, '0')}s` : `${s}s`;
};

// Strips "Attempt N: ..." wrappers so the banner shows the provider's actual reason
const failureReason = (task) => {
  const last = (task.validation_errors || []).slice(-1)[0] || 'Unknown error';
  const idx = last.indexOf('Reason: ');
  return idx >= 0 ? last.slice(idx + 8) : last.replace(/^Attempt \d+[^:]*:\s*/, '');
};

// Tells the user when AI steps fell back to offline extraction or were answered by a backup model
function LlmStatusBanner({ auditTrail }) {
  const llmTasks = auditTrail.filter((t) => t.model_used !== 'deterministic_offline_engine');
  if (auditTrail.length > 0 && llmTasks.length === 0) {
    return (
      <div className="flex gap-2 bg-white border border-slate-200 text-slate-600 rounded-xl px-4 py-3 text-[13px]">
        <Icon name="info" className="mt-0.5 text-slate-400" />
        <span>
          No LLM is configured, so this report was built with offline (rule-based) extraction only. Add an API key
          in API keys and sources for AI-written synthesis.
        </span>
      </div>
    );
  }
  const degraded = llmTasks.filter((t) => t.degraded_to_deterministic);
  const fallbackNotes = [
    ...new Set(
      llmTasks.flatMap((t) => (t.validation_errors || []).filter((e) => e.includes('answered by fallback model')))
    ),
  ];
  // The model's own text was kept, only shorter than usual (not a fallback to rule-based writing)
  const shortCount = llmTasks.filter((t) => (t.validation_errors || []).some((e) => e.startsWith('Text kept at shorter'))).length;
  if (shortCount > 0) {
    fallbackNotes.push(
      `${shortCount} section${shortCount === 1 ? ' is' : 's are'} shorter than usual: the AI-written text was kept because little evidence was available or the model wrote less.`
    );
  }
  if (degraded.length === 0 && fallbackNotes.length === 0) return null;
  const reasons = [...new Set(degraded.map(failureReason))];
  return (
    <div
      className={`rounded-xl px-4 py-3 text-[13px] border ${
        degraded.length > 0 ? 'bg-amber-50 border-amber-200 text-amber-900' : 'bg-white border-slate-200 text-slate-600'
      }`}
    >
      {degraded.length > 0 && (
        <>
          <p className="font-semibold">
            {degraded.length} of {llmTasks.length} AI steps fell back to offline (rule-based) extraction, so parts of
            this report are less detailed.
          </p>
          <ul className="mt-1 list-disc pl-5 space-y-0.5">
            {reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
          <p className="mt-1 text-amber-800">
            Try again shortly, pick another model, or add backup models in API keys and sources.
          </p>
        </>
      )}
      {fallbackNotes.map((n) => (
        <p key={n} className={degraded.length > 0 ? 'mt-1' : ''}>
          {n}
        </p>
      ))}
    </div>
  );
}

// Which models suit Deep Research; small models are held back until the user explicitly opts in
function DeepResearchModelNote({ model, hasLlm, scale, override, onOverride }) {
  return (
    <div
      className={`w-full rounded-lg border px-3 py-2 text-[13px] ${
        scale.tier === 'small' && hasLlm ? 'bg-amber-50 border-amber-200 text-amber-900' : 'bg-slate-50 border-slate-200 text-slate-700'
      }`}
    >
      <p>
        <span className="font-semibold">The guided review writes a long academic review (2,500+ words).</span>{' '}
        Use a large model with a long context window: Claude Sonnet/Opus, GPT-4o/4.1, Gemini 2.5 Pro, DeepSeek V3/R1,
        Llama 3.3 70B, Qwen 2.5 72B, or the free NVIDIA Nemotron Super/Ultra on OpenRouter.
      </p>
      {!hasLlm && <p className="mt-1">No LLM is configured, so the review will be built with rule-based extraction only.</p>}
      {hasLlm && scale.tier === 'small' && (
        <div className="mt-1.5 space-y-1">
          <p className="font-semibold">
            Your current model ({model}, {scale.reason}) is small for the guided review: expect a shorter, less detailed review.
          </p>
          <label className="inline-flex items-center gap-1.5 cursor-pointer">
            <input type="checkbox" checked={override} onChange={(e) => onOverride(e.target.checked)} />
            Run anyway with this model
          </label>
        </div>
      )}
    </div>
  );
}

// Relevance screening and full-text coverage, so users can see which studies informed the synthesis
// A systematic-style or scoping review includes every eligible study; one that synthesised fewer (the user chose
// fewer, or the install's ceiling was reached) is labelled not complete (same wording as the exports:
// services/export_service.incompleteness_note)
function IncompleteReviewBanner({ report }) {
  const left = report?.eligible_over_limit?.length || 0;
  if (!report || !['systematic_prisma', 'scoping'].includes(report.selection_method) || !left) return null;
  const total = report.included + left;
  const kind = report.selection_method === 'scoping' ? 'scoping review' : 'systematic review';
  return (
    <div className="bg-amber-50 border border-amber-200 text-amber-900 rounded-xl px-4 py-3 text-[13px]" role="note">
      <strong>
        Not complete: {report.included} of {total} eligible studies were synthesised.
      </strong>{' '}
      A {kind} includes every eligible study, so read this as a PRISMA-informed rapid review; the other {left} are
      listed as eligible but not synthesised.
    </div>
  );
}

function ScreeningNotes({ warnings, papers }) {
  const relevance = warnings.filter(
    (w) => w.startsWith('Query interpreted') || w.startsWith('Relevance screening') || w.startsWith('Source unavailable') ||
      w.startsWith('Model guidance')
  );
  const fullText = papers.filter((p) => p.full_text_source).length;
  if (!relevance.length && !papers.length) return null;
  const problems = relevance.filter((w) => w.startsWith('Source unavailable'));
  const notes = relevance.filter((w) => !w.startsWith('Source unavailable'));
  return (
    <div className="space-y-2">
      {problems.length > 0 && (
        <div className="flex gap-2 bg-amber-50 border border-amber-200 text-amber-900 rounded-xl px-4 py-3 text-[13px]">
          <Icon name="alert" className="mt-0.5 text-amber-600" />
          <div className="space-y-1">
            {problems.map((w) => (
              <p key={w}>{w}</p>
            ))}
          </div>
        </div>
      )}
      <div className="flex gap-2 bg-white border border-slate-200 text-slate-600 rounded-xl px-4 py-3 text-[13px]">
        <Icon name="info" className="mt-0.5 text-slate-400" />
        <div className="space-y-1">
          <p>
            Open-access full text was used for <span className="font-mono">{fullText}</span> of{' '}
            <span className="font-mono">{papers.length}</span> studies; the rest were read from abstracts (paywalled
            articles are not retrieved).
          </p>
          {notes.map((w) => (
            <p key={w}>{w}</p>
          ))}
        </div>
      </div>
    </div>
  );
}

function DemoBanner({ demo, hasOwnKey, onOpenConfig }) {
  if (!demo || !demo.demo) return null;
  const r = demo.remaining || {};
  const l = demo.limits || {};
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-[13px] text-slate-700 space-y-1">
      <div className="font-medium text-slate-900">Free public demo</div>
      {hasOwnKey ? (
        <div>
          You are using your own LLM key, so the daily search limits do not apply (evidence gap maps, which use the
          shared database keys, stay at {l.gap_map ?? 1} a day: {r.gap_map ?? 0} left). Your key is sent with each
          search and is not stored on the server.
        </div>
      ) : (
        <div>
          Runs on NVIDIA's free models via OpenRouter. Left today from this address:{' '}
          <strong>{r.standard ?? 0} of {l.standard ?? 3} Standard</strong> and{' '}
          <strong>{r.deep_research ?? 0} of {l.deep_research ?? 1} guided review{(l.deep_research ?? 1) === 1 ? '' : 's'}</strong>{' '}
          and <strong>{r.gap_map ?? 0} of {l.gap_map ?? 1} evidence gap map{(l.gap_map ?? 1) === 1 ? '' : 's'}</strong> (resets {demo.resets || '00:00 UTC'}).{' '}
          <button type="button" onClick={onOpenConfig} className="underline underline-offset-2 text-indigo-700 hover:text-indigo-900">Add your own LLM key</button> for unlimited use.
        </div>
      )}
      {!demo.server_key_configured && !hasOwnKey && (
        <div className="text-amber-800">The shared demo key is not set up yet, so a search needs your own LLM key.</div>
      )}
    </div>
  );
}

export default function App() {
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [configOpen, setConfigOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState('standard'); // 'standard' | 'deep_research'
  const [domain, setDomain] = useState('');
  const [reviewFramework, setReviewFramework] = useState('narrative');
  const [organization, setOrganization] = useState('thematic');
  // Deep Research model check: scale of the configured model, and the user's explicit override for small models
  const [modelScale, setModelScale] = useState({ tier: 'unknown', reason: '' });
  const [deepOverride, setDeepOverride] = useState(false);
  // The guided review's set-up steps (shown instead of searching straight away)
  const [guidedOpen, setGuidedOpen] = useState(false);
  // Evidence gap map: its set-up, and the last map (kept in this browser so a once-a-day demo map is not lost)
  const [gapSetupOpen, setGapSetupOpen] = useState(false);
  const [gapMap, setGapMap] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('citelume_gap_map') || 'null');
    } catch (_) {
      return null;
    }
  });
  // A guided review's built corpus, waiting for the choice of how many studies to analyse
  const [pendingCorpus, setPendingCorpus] = useState(null);
  const [activeTab, setActiveTab] = useState('synthesis');
  // Search history panel: open on wide screens until a result is on screen, so the results get the full width
  const [historyOpen, setHistoryOpen] = useState(() => typeof window !== 'undefined' && window.innerWidth >= 1024);
  // The sticky header's height (it grows with the results tab strip), shared with the history panel's sticky offset
  const headerRef = useRef(null);
  useEffect(() => {
    const el = headerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() =>
      document.documentElement.style.setProperty('--header-h', `${el.offsetHeight}px`)
    );
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const resultsRef = useRef(null);
  // Scroll the results to just below the sticky header (its height varies with screen width and the tab strip)
  const scrollToResults = () =>
    setTimeout(() => {
      const el = resultsRef.current;
      if (!el) return;
      const headerH = document.querySelector('header')?.offsetHeight || 0;
      window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - headerH - 12, behavior: 'smooth' });
    }, 80);
  const selectTab = (tabId) => {
    setActiveTab(tabId);
    scrollToResults();
  };
  const [loading, setLoading] = useState(false);
  const [progressId, setProgressId] = useState(null);
  const [progress, setProgress] = useState(INITIAL_PROGRESS);
  const [elapsedSecs, setElapsedSecs] = useState(0);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  // Public demo (Hugging Face Space): shared NVIDIA free models with daily per-address limits
  const [demo, setDemo] = useState({ demo: false });
  const refreshDemo = () => fetchDemoStatus().then(setDemo);
  useEffect(() => {
    refreshDemo();
  }, []);

  // Query History state with saved results
  const [history, setHistory] = useState([]);
  const [activeHistoryId, setActiveHistoryId] = useState(null);

  useEffect(() => {
    try {
      // One-time move of settings and history saved under the project's former name
      [['litmap_studio_config', 'citelume_config'], ['litmap_studio_history', 'citelume_history']].forEach(([oldKey, newKey]) => {
        const oldVal = localStorage.getItem(oldKey);
        if (oldVal !== null && localStorage.getItem(newKey) === null) localStorage.setItem(newKey, oldVal);
      });
      const saved = localStorage.getItem('citelume_config');
      if (saved) {
        let parsed = JSON.parse(saved);
        // Settings saved before the default changed, with no LLM key entered, were never chosen by hand:
        // move them to the current default model
        if ((parsed.config_version || 1) < CONFIG_VERSION) {
          if (!parsed.llm_api_key) parsed = { ...parsed, ...DEFAULT_LLM };
          parsed.config_version = CONFIG_VERSION;
          localStorage.setItem('citelume_config', JSON.stringify(parsed));
        }
        // Open-access full text is always read when it exists, whatever an older saved setting says
        setConfig((prev) => ({ ...prev, ...parsed, enable_fulltext: true }));
      }
      const savedHist = localStorage.getItem('citelume_history');
      if (savedHist) {
        const parsed = JSON.parse(savedHist);
        if (Array.isArray(parsed)) {
          setHistory(parsed);
        }
      }
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => {
    if (mode !== 'deep_research') return;
    setDeepOverride(false);
    const onDemoModel = demo.demo && !config.llm_api_key;
    fetchModelScale(onDemoModel ? 'openrouter' : config.llm_provider, onDemoModel ? demo.default_model : config.llm_model)
      .then(setModelScale)
      .catch(() => setModelScale({ tier: 'unknown', reason: '' }));
  }, [mode, config.llm_provider, config.llm_model, config.llm_api_key, demo.demo, demo.default_model]);

  const hasLlm = !!(
    config.llm_api_key ||
    ['ollama', 'custom'].includes(config.llm_provider) ||
    (demo.demo && demo.server_key_configured)
  );
  const deepBlocked = mode === 'deep_research' && hasLlm && modelScale.tier === 'small' && !deepOverride;

  // Poll the backend for the real pipeline stage while the search runs, and tick an elapsed timer
  useEffect(() => {
    if (!loading || !progressId) return;
    const startedAt = Date.now();
    setProgress(INITIAL_PROGRESS);
    setElapsedSecs(0);
    const poll = setInterval(async () => {
      try {
        const p = await fetchSearchProgress(progressId);
        // Stage numbers only move forward, so a stale poll response can never move the indicator back
        if (p && p.stage > 0) setProgress((prev) => (p.stage >= prev.stage ? p : prev));
      } catch (_) {}
    }, 1000);
    const tick = setInterval(() => setElapsedSecs(Math.floor((Date.now() - startedAt) / 1000)), 1000);
    return () => {
      clearInterval(poll);
      clearInterval(tick);
    };
  }, [loading, progressId]);

  const saveHistoryToStorage = (nextHistory) => {
    setHistory(nextHistory);
    try {
      localStorage.setItem('citelume_history', JSON.stringify(nextHistory.slice(0, 12)));
    } catch (e) {
      // If localStorage quota is tight, keep the most recent 5 full results
      try {
        localStorage.setItem('citelume_history', JSON.stringify(nextHistory.slice(0, 5)));
      } catch (_) {}
    }
  };

  const queryLooksSearchable = () => {
    // A topic needs at least two letters; the server gives fuller advice for vaguer queries
    if (!/\p{L}{2,}/u.test(query) && !/\d{4,}/.test(query)) {
      setError('Please type a research topic, for example "statins after myocardial infarction", or paste a DOI or PubMed link.');
      return false;
    }
    return true;
  };

  // Quick answer: search straight away. Guided review: open the set-up steps first.
  const handleSubmit = (e) => {
    if (e) e.preventDefault();
    if (!query.trim() || !queryLooksSearchable()) return;
    if (mode === 'deep_research') {
      setError('');
      setGuidedOpen(true);
      return;
    }
    if (mode === 'gap_map') {
      setError('');
      setGapSetupOpen(true);
      return;
    }
    handleSearch();
  };

  const handleRunGapMap = async (request) => {
    const pid = startRun();
    try {
      const map = await runGapMap({ ...request, config, progress_id: pid });
      setGapMap(map);
      setGapSetupOpen(false);
      try {
        localStorage.setItem('citelume_gap_map', JSON.stringify(map));
      } catch (_) {}
    } catch (err) {
      setError(err.message || 'The evidence gap map failed');
    } finally {
      setLoading(false);
      if (demo.demo) refreshDemo();
    }
  };

  const showResult = (data) => {
    setResult(data);
    setHistoryOpen(false); // a new result gets the full width; reopening a saved one leaves the panel as it is
    setActiveTab('synthesis');
    scrollToResults();
    const entryId = `hist_${Date.now()}`;
    const newEntry = {
      id: entryId,
      query: query.trim(),
      mode,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', month: 'short', day: 'numeric' }),
      paperCount: data.papers?.length || 0,
      hfCount: data.hf_resources?.length || 0,
      verdict: data.consensus?.consensus_verdict || 'Synthesized',
      resultData: data,
    };
    setActiveHistoryId(entryId);
    const filteredPrev = history.filter(
      (h) => !(h.query.toLowerCase() === newEntry.query.toLowerCase() && h.mode === newEntry.mode)
    );
    saveHistoryToStorage([newEntry, ...filteredPrev].slice(0, 15));
  };

  const startRun = () => {
    const pid = `search_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
    setProgressId(pid);
    setLoading(true);
    setError('');
    return pid;
  };

  // A quick answer searches and analyses in one call. A guided review first builds the corpus (search and
  // selection, no model), then asks how many of the eligible studies to analyse.
  const handleSearch = async (protocol = null, extras = {}) => {
    if (!query.trim() || !queryLooksSearchable()) return;
    const pid = startRun();
    const request = {
      query: query.trim(),
      mode,
      max_per_source: mode === 'deep_research' ? 18 : 10,
      config,
      progress_id: pid,
      domain: domain || null,
      // Review types apply to the guided review (from its protocol); a quick answer is narrative and thematic
      review_framework: mode === 'deep_research' ? (protocol?.review_type || reviewFramework) : 'narrative',
      organization: mode === 'deep_research' ? (protocol?.organization || organization) : 'thematic',
      protocol,
      import_ids: extras.import_ids || [],
      user_pdfs: extras.user_pdfs || [],
      broadened_from: extras.broadened_from || '',
    };
    try {
      if (mode === 'deep_research' && protocol) {
        const summary = await createCorpus(request);
        setGuidedOpen(false);
        setLastGuided({ protocol, extras });
        setPendingCorpus(summary);
        return;
      }
      showResult(await runLiteratureSearch(request));
    } catch (err) {
      setError(err.message || 'Failed to run literature search');
    } finally {
      setLoading(false);
      if (demo.demo) refreshDemo();
    }
  };

  // The user accepted an offer to widen a concept (a species to its genus): same protocol with that concept widened,
  // searched again
  const [lastGuided, setLastGuided] = useState(null);
  const handleBroaden = (concept, broader) => {
    if (!lastGuided || !pendingCorpus) return;
    const protocol = {
      ...lastGuided.protocol,
      concepts: (lastGuided.protocol.concepts || []).map((c) =>
        c.name.toLowerCase() === concept.toLowerCase() ? { ...c, name: broader, synonyms: [], set_by: 'user' } : c
      ),
    };
    const from = pendingCorpus.corpus_id;
    setPendingCorpus(null);
    handleSearch(protocol, { ...lastGuided.extras, broadened_from: from });
  };

  // The user's changes to the model's screening give a new corpus from the same records (no search, no model)
  const handleOverride = async (overrides) => {
    if (!pendingCorpus) return;
    setError('');
    try {
      setPendingCorpus(await overrideScreening(pendingCorpus.corpus_id, overrides));
    } catch (err) {
      setError(err.message || 'Could not save your decisions');
    }
  };

  const handleAnalyse = async (studyCount) => {
    if (!pendingCorpus) return;
    const pid = startRun();
    try {
      let corpusId = pendingCorpus.corpus_id;
      if (studyCount !== pendingCorpus.included.length) {
        corpusId = (await reselectCorpus(corpusId, studyCount)).corpus_id;
      }
      const data = await analyseCorpus(corpusId, { config, progress_id: pid });
      setPendingCorpus(null);
      showResult(data);
    } catch (err) {
      setError(err.message || 'Failed to analyse the studies');
    } finally {
      setLoading(false);
      if (demo.demo) refreshDemo();
    }
  };

  const handleSelectHistoryItem = (item) => {
    if (!item || !item.resultData) return;
    setQuery(item.query);
    setMode(item.mode || 'standard');
    setResult(item.resultData);
    setActiveHistoryId(item.id);
    setError('');
    setActiveTab('synthesis');
    scrollToResults();
  };

  const handleDeleteHistoryItem = (id, e) => {
    if (e) e.stopPropagation();
    const next = history.filter((h) => h.id !== id);
    saveHistoryToStorage(next);
    if (activeHistoryId === id) {
      setActiveHistoryId(null);
    }
  };

  const handleClearHistory = () => {
    saveHistoryToStorage([]);
    setActiveHistoryId(null);
  };

  const [mapBusy, setMapBusy] = useState(false);
  const [mapError, setMapError] = useState('');
  const handleMapView = async (view) => {
    if (!result?.corpus_id || mapBusy) return;
    setMapBusy(true);
    setMapError('');
    try {
      const data = await fetchCorpusMap(result.corpus_id, view, config);
      setResult((prev) => ({ ...prev, graph: data.graph }));
    } catch (e) {
      setMapError(e.message);
    } finally {
      setMapBusy(false);
    }
  };

  const handleGraphExpand = (parentNode, neighbors) => {
    if (!result || !neighbors || neighbors.length === 0) return;
    setResult((prev) => {
      const existingIds = new Set(prev.graph.nodes.map((n) => n.id));
      const newNodes = [...prev.graph.nodes];
      const newEdges = [...prev.graph.edges];

      neighbors.forEach((nb, idx) => {
        if (!existingIds.has(nb.id)) {
          existingIds.add(nb.id);
          const angle = (idx / neighbors.length) * Math.PI * 2;
          newNodes.push({
            id: nb.id,
            label: `${nb.authors?.[0]?.split(' ').pop() || 'Paper'} (${nb.year || 'n.d.'})`,
            full_title: nb.title,
            node_type: 'paper',
            citation_index: null,
            year: nb.year || 2024,
            citations: nb.citation_count || 0,
            source: nb.source || 'Semantic Scholar',
            cluster_id: parentNode.cluster_id,
            cluster_label: parentNode.cluster_label,
            stance: 'supporting',
            url: nb.url,
            x_timeline: Math.min(0.92, Math.max(0.08, parentNode.x_timeline + Math.cos(angle) * 0.08)),
            y_timeline: Math.min(0.90, Math.max(0.10, parentNode.y_timeline + Math.sin(angle) * 0.12)),
            x_force: Math.min(0.92, Math.max(0.08, parentNode.x_force + Math.cos(angle) * 0.09)),
            y_force: Math.min(0.90, Math.max(0.10, parentNode.y_force + Math.sin(angle) * 0.12)),
            pagerank: 0.05,
          });
        }
        newEdges.push({
          id: `exp:${parentNode.id}->${nb.id}`,
          source: parentNode.id,
          target: nb.id,
          edge_type: 'citation',
          weight: 0.9,
          label: 'cites',
        });
      });

      return {
        ...prev,
        graph: {
          ...prev.graph,
          nodes: newNodes,
          edges: newEdges,
        },
      };
    });
  };

  // The databases a search can use (open-access full text is always read where available, so it is not an option)
  const DATABASES = [
    ['enable_pubmed', 'PubMed', 'Biomedical literature (MEDLINE)'],
    ['enable_arxiv', 'arXiv', 'Preprints in physics, mathematics, computer science and quantitative biology'],
    ['enable_biorxiv', 'bioRxiv and medRxiv', 'Biology and health preprints'],
    ['enable_s2', 'Semantic Scholar', 'Cross-discipline literature with citation counts'],
    ['enable_openalex', 'OpenAlex', 'Open catalogue of scholarly works'],
    ['enable_clinicaltrials', 'ClinicalTrials.gov', 'Trial registry records'],
    ['enable_hf', 'Hugging Face', 'Related models and datasets'],
  ];
  const setSource = (fieldKey, checked) =>
    setConfig((prev) => {
      const next = { ...prev, [fieldKey]: checked };
      localStorage.setItem('citelume_config', JSON.stringify(next));
      return next;
    });
  const setSources = (checked) =>
    setConfig((prev) => {
      const next = { ...prev, ...Object.fromEntries(DATABASES.map(([k]) => [k, checked])) };
      localStorage.setItem('citelume_config', JSON.stringify(next));
      return next;
    });
  const MODES = [
    ['standard', 'zap', 'Quick answer', 'up to 20 studies', 'Quick'],
    ['deep_research', 'compass', 'Guided review', 'up to 60 studies', 'Guided'],
    ['gap_map', 'grid', 'Evidence gap map', 'counts by design', 'Gap map'],
  ];
  const showResults = result && !loading && mode !== 'gap_map';
  const shownTab = activeTab === 'huggingface' && !(result?.hf_resources?.length) ? 'synthesis' : activeTab;

  return (
    <div className="min-h-screen bg-[#f5f4f0] text-slate-800">
      <header ref={headerRef} className="border-b border-slate-200 bg-white/95 backdrop-blur sticky top-0 z-30">
        <div className="max-w-[1600px] mx-auto px-4 md:px-6 h-14 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setHistoryOpen((o) => !o)}
              aria-expanded={historyOpen}
              aria-controls="query-history"
              title={historyOpen ? 'Hide history' : 'Show history'}
              className="h-8 px-2 -ml-2 rounded-lg inline-flex items-center gap-2 text-[13px] text-slate-500 hover:text-slate-900 hover:bg-slate-100 transition-colors"
            >
              <Icon name="history" />
              <span className="hidden sm:inline">History</span>
              {history.length > 0 && <span className="font-mono text-[11px] text-slate-400">{history.length}</span>}
            </button>
            <span className="h-5 w-px bg-slate-200" aria-hidden="true" />
            <h1 className="flex items-baseline gap-2 min-w-0">
              <span className="text-[17px] font-semibold text-slate-900 tracking-tight">
                Cite<span className="text-indigo-600">Lume</span>
              </span>
              <span className="hidden lg:inline truncate text-[13px] text-slate-500">
                Cited synthesis, evidence tables, open questions and literature maps
              </span>
            </h1>
          </div>

          <button
            type="button"
            onClick={() => setConfigOpen(true)}
            className="h-9 px-3 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-[13px] font-medium text-slate-800 inline-flex items-center gap-2 transition-colors shrink-0"
          >
            <Icon name="settings" className="text-slate-500" />
            <span className="sm:hidden">API keys</span><span className="hidden sm:inline">API keys and sources</span>
            <span className="hidden md:inline font-mono text-[11px] text-slate-500">{config.llm_provider}</span>
          </button>
        </div>
        {showResults && <ResultsTabStrip result={result} activeTab={shownTab} onSelect={selectTab} />}
      </header>

      <div
        className={`max-w-[1600px] mx-auto px-4 md:px-6 py-4 md:py-6 grid grid-cols-1 gap-4 md:gap-6 items-start ${
          historyOpen ? 'lg:grid-cols-[280px_minmax(0,1fr)]' : ''
        }`}
      >
        {historyOpen && (
        <aside
          id="query-history"
          className="bg-white border border-slate-200 rounded-xl p-4 flex flex-col lg:sticky lg:top-[calc(var(--header-h,56px)+24px)] max-h-[60vh] lg:max-h-[calc(100vh-var(--header-h,56px)-48px)]"
        >
          <div className="flex items-start justify-between gap-2 pb-3 mb-3 border-b border-slate-200">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">History</h2>
              <p className="text-xs text-slate-500 mt-0.5">Kept in this browser</p>
            </div>
            <div className="flex items-center gap-1">
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={handleClearHistory}
                  className="h-7 px-2 rounded-md whitespace-nowrap text-xs text-slate-500 hover:text-rose-700 hover:bg-rose-50 transition-colors"
                >
                  Clear all
                </button>
              )}
              <button
                type="button"
                onClick={() => setHistoryOpen(false)}
                className="h-7 w-7 rounded-md inline-flex items-center justify-center text-slate-400 hover:text-slate-900 hover:bg-slate-100 transition-colors"
                title="Hide history"
                aria-label="Hide history"
              >
                <Icon name="close" />
              </button>
            </div>
          </div>

          {history.length === 0 ? (
            <p className="text-xs text-slate-500 py-2">
              No searches yet. Each search and its full results are kept here.
            </p>
          ) : (
            <div className="space-y-1 overflow-y-auto -mx-2 flex-1">
              {history.map((item) => {
                const isActive = activeHistoryId === item.id;
                return (
                  <div
                    key={item.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => handleSelectHistoryItem(item)}
                    onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && handleSelectHistoryItem(item)}
                    aria-current={isActive ? 'true' : undefined}
                    className={`px-2 py-2 rounded-lg cursor-pointer transition-colors group ${
                      isActive ? 'bg-slate-100 shadow-[inset_2px_0_0_#4f46e5]' : 'hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <p className="text-[13px] leading-5 text-slate-800 line-clamp-2">{item.query}</p>
                      <button
                        type="button"
                        onClick={(e) => handleDeleteHistoryItem(item.id, e)}
                        className="h-5 w-5 rounded inline-flex items-center justify-center text-slate-400 hover:text-rose-700 opacity-60 group-hover:opacity-100 transition-opacity"
                        title="Remove from history"
                        aria-label="Remove from history"
                      >
                        <Icon name="close" size={14} />
                      </button>
                    </div>
                    <div className="flex flex-wrap items-center gap-x-2 mt-1 text-[11px] text-slate-500">
                      <span>{item.mode === 'deep_research' ? 'Guided review' : 'Quick answer'}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono">{item.paperCount} studies</span>
                      {item.hfCount > 0 && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono">{item.hfCount} HF</span>
                        </>
                      )}
                      <span className="ml-auto font-mono text-slate-400">{item.timestamp}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </aside>
        )}

        <main className="min-w-0 space-y-4 md:space-y-6">
          <form onSubmit={handleSubmit} className="bg-white border border-slate-200 rounded-xl p-4 md:p-5 space-y-4">
            <DemoBanner demo={demo} hasOwnKey={!!config.llm_api_key} onOpenConfig={() => setConfigOpen(true)} />
            <div className="flex flex-col sm:flex-row gap-2 sm:gap-3">
              <input
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setGuidedOpen(false); // a changed question needs a new protocol
                  setGapSetupOpen(false);
                  setPendingCorpus(null);
                }}
                aria-label="Research question"
                placeholder="Ask a research question, or paste a DOI, PubMed or arXiv link"
                className="w-full sm:flex-1 min-w-0 h-11 shrink-0 bg-white border border-slate-300 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 rounded-lg px-3.5 text-[15px] text-slate-900 placeholder:text-slate-400 outline-none transition-colors"
              />
              <button
                type="submit"
                disabled={loading || deepBlocked || (mode !== 'gap_map' && DATABASES.every(([k]) => !config[k]))}
                title={deepBlocked ? 'The guided review needs a larger model - see the note below, or tick "Run anyway"' : undefined}
                className="h-11 px-5 rounded-lg bg-indigo-600 hover:bg-indigo-700 active:scale-[0.98] disabled:opacity-60 text-white font-medium text-sm transition-[background-color,transform] shrink-0"
              >
                {loading
                  ? mode === 'deep_research'
                    ? 'Running the guided review'
                    : mode === 'gap_map'
                    ? 'Counting records'
                    : 'Synthesizing up to 20 studies'
                  : mode === 'deep_research'
                  ? 'Set up the guided review'
                  : mode === 'gap_map'
                  ? 'Set up the gap map'
                  : 'Synthesize up to 20 studies'}
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div
                role="radiogroup"
                aria-label="Review type"
                className="flex w-full sm:w-auto overflow-x-auto p-1 gap-1 rounded-lg bg-slate-100"
                style={{ scrollbarWidth: 'none' }}
              >
                {MODES.map(([value, icon, label, hint, short]) => {
                  const on = mode === value;
                  return (
                    <button
                      key={value}
                      type="button"
                      role="radio"
                      aria-checked={on}
                      onClick={() => setMode(value)}
                      aria-describedby={value === 'gap_map' ? 'gap-map-hint' : value === 'deep_research' ? 'guided-review-hint' : undefined}
                      className={`flex-1 sm:flex-none shrink-0 h-8 px-2 sm:px-3 rounded-md inline-flex items-center justify-center gap-2 text-[13px] transition-colors ${
                        on ? 'bg-white text-slate-900 font-medium shadow-[0_1px_2px_rgba(0,0,0,0.06)] ring-1 ring-slate-200' : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <Icon name={icon} className={`hidden sm:block ${on ? 'text-indigo-600' : 'text-slate-400'}`} />
                      <span className="sm:hidden">{short}</span>
                      <span className="hidden sm:inline">{label}</span>
                      <span className="hidden md:inline text-xs text-slate-400">{hint}</span>
                    </button>
                  );
                })}
              </div>
              <span id="gap-map-hint" className="sr-only">
                Count how much research exists for each intervention and outcome, by study design
              </span>
              <span id="guided-review-hint" className="sr-only">
                Set the purpose, the parts of the question and the eligibility criteria before searching
              </span>

              {mode === 'deep_research' && (
                <DeepResearchModelNote
                  model={demo.demo && !config.llm_api_key ? demo.default_model : config.llm_model}
                  hasLlm={hasLlm}
                  scale={modelScale}
                  override={deepOverride}
                  onOverride={setDeepOverride}
                />
              )}
            </div>

            {/* Where to search: always on screen, since the databases chosen decide what can be found */}
            <div className="pt-4 border-t border-slate-200 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
                <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                  <h2 className="text-sm font-semibold text-slate-900">Databases to search</h2>
                  {mode !== 'gap_map' && (
                    <>
                      <span className="font-mono text-xs text-slate-500 tabular">
                        {DATABASES.filter(([k]) => config[k]).length} of {DATABASES.length} selected
                      </span>
                      <button
                        type="button"
                        onClick={() => setSources(DATABASES.every(([k]) => config[k]) ? false : true)}
                        className="text-xs text-indigo-700 hover:text-indigo-900 underline-offset-2 hover:underline"
                      >
                        {DATABASES.every(([k]) => config[k]) ? 'Clear all' : 'Select all'}
                      </button>
                    </>
                  )}
                </div>
                <label className="flex items-center gap-2 text-[13px]">
                  <span className="text-slate-500">Field</span>
                  <select
                    value={domain}
                    onChange={(e) => setDomain(e.target.value)}
                    className="h-8 max-w-[220px] bg-white border border-slate-300 rounded-md px-2 text-[13px] text-slate-800"
                  >
                    {DOMAIN_OPTIONS.map(([val, label]) => (
                      <option key={val || 'auto'} value={val}>{label}</option>
                    ))}
                  </select>
                </label>
              </div>

              {mode === 'gap_map' ? (
                <p className="text-[13px] text-slate-600">
                  An evidence gap map always counts records in PubMed and OpenAlex.
                </p>
              ) : (
                <>
                  <fieldset className="grid grid-cols-2 sm:flex sm:flex-wrap gap-2 text-[13px]">
                    <legend className="sr-only">Databases to search</legend>
                    {DATABASES.map(([fieldKey, label, note]) => {
                      const enabled = !!config[fieldKey];
                      return (
                        <label
                          key={fieldKey}
                          title={note}
                          className={`inline-flex items-center gap-2 min-h-9 px-3 py-1.5 rounded-lg border cursor-pointer select-none transition-colors ${
                            enabled
                              ? 'bg-indigo-50 border-indigo-200 text-slate-900'
                              : 'bg-white border-slate-200 text-slate-500 hover:border-slate-300 hover:text-slate-700'
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={enabled}
                            onChange={(e) => setSource(fieldKey, e.target.checked)}
                            className="accent-indigo-600 cursor-pointer"
                          />
                          <span className="leading-tight">{label}</span>
                        </label>
                      );
                    })}
                  </fieldset>
                  {DATABASES.every(([k]) => !config[k]) && (
                    <p className="text-xs text-amber-700">Select at least one database to search.</p>
                  )}
                  <p className="text-xs text-slate-500">
                    Open-access full text is read for every study where it is available; the rest are read from abstracts.
                  </p>
                </>
              )}
            </div>
          </form>

          {gapSetupOpen && mode === 'gap_map' && !loading && (
            <GapMapSetup
              topic={query.trim()}
              config={config}
              demo={demo}
              running={loading}
              onCancel={() => setGapSetupOpen(false)}
              onRun={handleRunGapMap}
            />
          )}

          {guidedOpen && mode === 'deep_research' && !loading && (
            <GuidedReview
              query={query.trim()}
              domain={domain}
              config={config}
              hasLlm={hasLlm}
              running={loading}
              onCancel={() => setGuidedOpen(false)}
              onRun={(protocol, extras) => handleSearch(protocol, extras)}
            />
          )}

          {pendingCorpus && !loading && (
            <AnalysisChoice
              key={pendingCorpus.corpus_id}
              summary={pendingCorpus}
              running={loading}
              onAnalyse={handleAnalyse}
              onOverride={handleOverride}
              onBroaden={handleBroaden}
              onBack={() => {
                setPendingCorpus(null);
                setGuidedOpen(true);
              }}
            />
          )}

          {/* Live progress, driven by the backend's reported pipeline stage */}
          {loading && (
            <div className="bg-white border border-slate-200 rounded-xl p-4 md:p-5 space-y-3" role="status" aria-live="polite">
              <div className="flex items-start gap-3">
                <div className="mt-0.5 w-5 h-5 rounded-full border-2 border-slate-200 border-t-indigo-600 animate-spin shrink-0" />
                <div className="flex-1 min-w-0">
                  <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                    <span className="text-[13px] font-medium text-slate-900">
                      {mode === 'deep_research'
                        ? 'Guided review running'
                        : mode === 'gap_map'
                        ? 'Evidence gap map: counting records'
                        : 'Quick answer running (up to 20 studies)'}
                    </span>
                    <span className="font-mono text-[11px] text-slate-500 tabular">
                      {progress.stage > 0
                        ? mode === 'gap_map'
                          ? `${progress.stage} of ${progress.total} queries`
                          : `Stage ${progress.stage} of ${progress.total}`
                        : 'Starting'}{' '}
                      · {formatElapsed(elapsedSecs)}
                    </span>
                  </div>
                  <p className="text-sm text-slate-700 mt-1">{progress.label}</p>
                  {progress.detail && <p className="text-xs text-slate-500 mt-0.5">{progress.detail}</p>}
                </div>
              </div>
              <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-indigo-600 rounded-full transition-[width] duration-500"
                  style={{ width: `${Math.min(95, (Math.max(progress.stage, 0.3) / progress.total) * 100)}%` }}
                />
              </div>
            </div>
          )}

          {error && (
            <div className="bg-rose-50 border border-rose-200 text-rose-800 rounded-xl p-4 text-[13px]" role="alert">
              {error}
            </div>
          )}

          {mode === 'gap_map' && gapMap && !loading && !gapSetupOpen && <GapMapView map={gapMap} />}

          {showResults && (
            <div ref={resultsRef} className="space-y-3 scroll-mt-32">
              <ResultsSummary result={result}>
                <SelectionPanel
                  embedded
                  report={result.selection_report}
                  papers={result.papers || []}
                  understanding={result.decomposition_plan?.question_understanding}
                />
              </ResultsSummary>
              <IncompleteReviewBanner report={result.selection_report} />
              <LlmStatusBanner auditTrail={result.evidence_base?.task_audit_trail || []} />
              <ScreeningNotes warnings={result.warnings || []} papers={result.papers || []} />
            </div>
          )}

          {result && (
            <>
              {/* Active Tab View */}
              {shownTab === 'synthesis' && (
                <SynthesisPanel
                  data={result}
                  onRobChange={(recordId, rob) =>
                    setResult((prev) => ({
                      ...prev,
                      papers: prev.papers.map((p) =>
                        p.id === recordId ? { ...p, elicit: { ...p.elicit, risk_of_bias: rob } } : p
                      ),
                    }))
                  }
                />
              )}
              {shownTab === 'evidence' && (
                <EvidenceTable
                  papers={result.papers}
                  evidenceMatrix={result.evidence_matrix}
                  query={result.query}
                />
              )}
              {shownTab === 'gap_matrix' && (
                <KnowledgeGapMatrix gapMatrix={result.gap_matrix} papers={result.papers} />
              )}
              {shownTab === 'network' && (
                <div className="space-y-5">
                  <LiteratureGraph
                    graph={result.graph}
                    papers={result.papers}
                    config={config}
                    onGraphExpand={handleGraphExpand}
                    onViewChange={result.corpus_id ? handleMapView : null}
                    viewBusy={mapBusy}
                    viewError={mapError}
                  />
                  <PoolMap pool={result.graph?.pool} />
                </div>
              )}
              {shownTab === 'huggingface' && <HuggingFacePanel resources={result.hf_resources} />}
            </>
          )}
        </main>
      </div>

      <ApiConfigModal
        isOpen={configOpen}
        onClose={() => setConfigOpen(false)}
        config={config}
        setConfig={setConfig}
      />
    </div>
  );
}
