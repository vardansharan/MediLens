import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  Download,
  Plus,
  Printer,
  Search,
  Sparkles,
  X,
} from "lucide-react";

const QUICK_SYMPTOMS = [
  { id: "high_fever", label: "High Fever" },
  { id: "headache", label: "Headache" },
  { id: "cough", label: "Cough" },
  { id: "throat_irritation", label: "Sore Throat" },
  { id: "stomach_pain", label: "Stomach Pain" },
  { id: "nausea", label: "Nausea" },
  { id: "vomiting", label: "Vomiting" },
  { id: "fatigue", label: "Fatigue" },
  { id: "skin_rash", label: "Skin Rash" },
  { id: "joint_pain", label: "Joint Pain" },
  { id: "dizziness", label: "Dizziness" },
  { id: "breathlessness", label: "Shortness of Breath" },
];

export default function SymptomChecker({
  symptoms,
  categories,
  selectedIds,
  onToggleSymptom,
  onAddSymptom,
  onClearAll,
  pendingAutoRun,
  onConsumeAutoRun,
}) {
  const [inputText, setInputText] = useState("");
  const [suggestions, setSuggestions] = useState([]);
  const [showDropdown, setShowDropdown] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [modelKey, setModelKey] = useState("random_forest");
  const [showBrowse, setShowBrowse] = useState(false);
  const [catalogFilter, setCatalogFilter] = useState("");
  const [activeCategory, setActiveCategory] = useState("All");
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);

  const wrapRef = useRef(null);
  const resultsRef = useRef(null);

  const symptomMap = new Map(symptoms.map((s) => [s.id, s]));

  // Close autocomplete dropdown on outside click
  useEffect(() => {
    const onDocClick = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setShowDropdown(false);
      }
    };
    document.addEventListener("click", onDocClick);
    return () => document.removeEventListener("click", onDocClick);
  }, []);

  // Debounced live autocomplete
  useEffect(() => {
    const trimmed = inputText.trim();
    if (trimmed.length < 2 || trimmed.includes(",") || trimmed.split(/\s+/).length > 4) {
      setSuggestions([]);
      setShowDropdown(false);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/suggest-symptoms?q=${encodeURIComponent(trimmed)}`);
        const data = await res.json();
        if (data.suggestions?.length) {
          setSuggestions(data.suggestions);
          setShowDropdown(true);
        } else {
          setSuggestions([]);
          setShowDropdown(false);
        }
      } catch {
        setShowDropdown(false);
      }
    }, 150);
    return () => clearTimeout(timer);
  }, [inputText]);

  // Trigger prediction automatically if navigated from Conditions Guide
  useEffect(() => {
    if (pendingAutoRun && selectedIds.length > 0) {
      onConsumeAutoRun();
      runPrediction(selectedIds, "");
    }
  }, [pendingAutoRun, selectedIds]);

  async function handleAddFromInput() {
    const raw = inputText.trim();
    setShowDropdown(false);
    if (!raw) return;

    try {
      const res = await fetch("/api/extract-symptoms", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: raw }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not understand input.");

      if (data.extracted_symptoms?.length) {
        data.extracted_symptoms.forEach((s) => onAddSymptom(s.id));
        setInputText("");
        if (data.negated_symptoms?.length || data.unrecognized_phrases?.length) {
          setFeedback({ ...data, raw });
        } else {
          setFeedback(null);
        }
      } else {
        setFeedback({ ...data, raw });
      }
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function runPrediction(overrideIds = null, overrideText = null) {
    const idsToSend = overrideIds ?? selectedIds;
    const textToSend = overrideText !== null ? overrideText : inputText.trim();

    setErrorMsg("");
    setLoading(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms: idsToSend,
          text: textToSend,
          model: modelKey,
          top_k: 5,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.extraction) setFeedback({ ...data.extraction, raw: textToSend });
        throw new Error(data.error || "Unable to identify conditions.");
      }

      if (data.extraction?.extracted_symptoms?.length) {
        data.extraction.extracted_symptoms.forEach((s) => onAddSymptom(s.id));
        setInputText("");
        setShowDropdown(false);
        if (data.extraction.negated_symptoms?.length || data.extraction.unrecognized_phrases?.length) {
          setFeedback({ ...data.extraction, raw: textToSend });
        } else {
          setFeedback(null);
        }
      }

      setPrediction(data);
      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }, 60);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleClear() {
    onClearAll();
    setInputText("");
    setFeedback(null);
    setErrorMsg("");
    setPrediction(null);
  }

  function exportJson() {
    if (!prediction) return;
    const blob = new Blob([JSON.stringify(prediction, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medlens-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredCatalog = symptoms.filter((s) => {
    const matchCat = activeCategory === "All" || s.category === activeCategory;
    const q = catalogFilter.trim().toLowerCase();
    const matchQ = !q || s.label.toLowerCase().includes(q) || s.id.toLowerCase().includes(q);
    return matchCat && matchQ;
  });

  const canCheck = selectedIds.length > 0 || inputText.trim().length > 0;
  const top = prediction?.predictions?.[0];
  const triageLevel = prediction?.severity_summary?.triage_level || "Low";
  const triageStyle =
    triageLevel === "High"
      ? "bg-rose-500/15 text-rose-700 dark:text-rose-300"
      : triageLevel === "Moderate"
        ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
        : "bg-teal-500/15 text-teal-700 dark:text-teal-300";

  return (
    <div className="mx-auto max-w-3xl space-y-5">
      {/* Calm Hero Heading */}
      <div className="no-print text-center">
        <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl dark:text-white">
          What symptoms are you having?
        </h1>
        <p className="mt-1.5 text-sm text-slate-600 sm:text-base dark:text-slate-400">
          Describe them in plain English — like <span className="italic">&ldquo;fever, headache, sore throat&rdquo;</span> — or tap common ones below.
        </p>
      </div>

      {/* Main Input Card */}
      <div className="no-print rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex gap-2.5">
          <div ref={wrapRef} className="relative flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4.5 w-4.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddFromInput();
                }
              }}
              placeholder="Type a symptom or describe several (e.g. fever, chills, throwing up)…"
              className="w-full rounded-xl border border-slate-200 bg-slate-50 py-3 pr-4 pl-10 text-sm text-slate-900 outline-none transition focus:border-teal-600 focus:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:border-teal-400"
            />

            {showDropdown && suggestions.length > 0 && (
              <div className="absolute right-0 left-0 z-30 mt-1.5 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-lg dark:border-slate-700 dark:bg-slate-900">
                {suggestions.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      onAddSymptom(s.id);
                      setInputText("");
                      setShowDropdown(false);
                      setFeedback(null);
                    }}
                    className="flex w-full items-center justify-between border-b border-slate-100 px-4 py-2.5 text-left text-sm transition last:border-b-0 hover:bg-teal-50 dark:border-slate-800 dark:hover:bg-teal-950/50"
                  >
                    <span className="font-semibold text-slate-800 dark:text-slate-100">{s.label}</span>
                    <span className="text-xs text-slate-500 dark:text-slate-400">{s.category}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={handleAddFromInput}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-100 px-4 py-2.5 text-sm font-semibold text-slate-800 transition hover:border-teal-600 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:border-teal-400 dark:hover:text-teal-300"
          >
            <Plus className="h-4 w-4" />
            Add
          </button>
        </div>

        {/* NLP Feedback */}
        {feedback && (
          <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700 dark:border-slate-800 dark:bg-slate-800/70 dark:text-slate-300">
            {feedback.negated_symptoms?.length > 0 && (
              <span>
                Excluded negated: <strong>{feedback.negated_symptoms.map((n) => n.label).join(", ")}</strong>.{" "}
              </span>
            )}
            {feedback.unrecognized_phrases?.length > 0 && (
              <div className="mt-1 flex flex-wrap items-center gap-1.5">
                <span>
                  Didn&rsquo;t recognize &ldquo;{feedback.unrecognized_phrases[0].phrase || feedback.raw}&rdquo;.
                  {feedback.unrecognized_phrases[0].suggestions?.length ? " Did you mean:" : ""}
                </span>
                {feedback.unrecognized_phrases[0].suggestions?.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      onAddSymptom(s.id);
                      setInputText("");
                      setFeedback(null);
                    }}
                    className="rounded-full border border-slate-300 bg-white px-2.5 py-0.5 font-semibold text-slate-800 transition hover:border-teal-600 hover:text-teal-700 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-200"
                  >
                    + {s.label}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Quick Picks */}
        <div className="mt-4 flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-xs font-bold text-slate-500 dark:text-slate-400">Common:</span>
          {QUICK_SYMPTOMS.map((q) => {
            const active = selectedIds.includes(q.id);
            return (
              <button
                key={q.id}
                type="button"
                onClick={() => onToggleSymptom(q.id)}
                className={`inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold transition ${
                  active
                    ? "border-teal-600 bg-teal-600/10 text-teal-800 dark:border-teal-400 dark:bg-teal-400/15 dark:text-teal-300"
                    : "border-slate-200 bg-slate-50 text-slate-700 hover:border-teal-600 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-teal-400"
                }`}
              >
                {active ? <Check className="h-3 w-3" /> : <Plus className="h-3 w-3" />}
                {q.label}
              </button>
            );
          })}
        </div>

        {/* Added Symptoms Pills */}
        {selectedIds.length > 0 && (
          <div className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-600 dark:text-slate-300">
                Your symptoms (<strong>{selectedIds.length}</strong>)
              </span>
              <button
                type="button"
                onClick={handleClear}
                className="font-semibold text-teal-700 hover:underline dark:text-teal-400"
              >
                Clear all
              </button>
            </div>
            <div className="flex flex-wrap gap-2">
              {selectedIds.map((id) => {
                const sym = symptomMap.get(id);
                if (!sym) return null;
                return (
                  <span
                    key={id}
                    className="inline-flex items-center gap-1.5 rounded-full bg-teal-600/10 px-3 py-1 text-xs font-semibold text-teal-800 dark:bg-teal-400/15 dark:text-teal-300"
                  >
                    {sym.label}
                    <button
                      type="button"
                      onClick={() => onToggleSymptom(id)}
                      aria-label={`Remove ${sym.label}`}
                      className="rounded-full p-0.5 hover:bg-teal-600/20"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                );
              })}
            </div>
          </div>
        )}

        {/* Primary Action */}
        <div className="mt-5 space-y-2.5">
          <button
            type="button"
            disabled={!canCheck || loading}
            onClick={() => runPrediction()}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-teal-700 px-5 py-3.5 text-sm font-bold text-white shadow-sm transition hover:bg-teal-600 disabled:cursor-not-allowed disabled:opacity-45 dark:bg-teal-600 dark:hover:bg-teal-500"
          >
            <Sparkles className="h-4 w-4" />
            {loading ? "Checking…" : "Check Possible Conditions"}
          </button>

          <details className="group">
            <summary className="flex cursor-pointer list-none items-center justify-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-200">
              <span>Options</span>
              <ChevronDown className="h-3.5 w-3.5 transition group-open:rotate-180" />
            </summary>
            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-slate-50 px-3.5 py-2.5 text-xs dark:bg-slate-800/80">
              <div className="flex items-center gap-2">
                <label htmlFor="model-select" className="font-semibold text-slate-600 dark:text-slate-300">
                  Prediction model:
                </label>
                <select
                  id="model-select"
                  value={modelKey}
                  onChange={(e) => setModelKey(e.target.value)}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-teal-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                >
                  <option value="random_forest">Random Forest (Recommended)</option>
                  <option value="logistic_regression">Logistic Regression</option>
                  <option value="multinomial_nb">Naive Bayes</option>
                </select>
              </div>
              <button
                type="button"
                onClick={() => setShowBrowse((v) => !v)}
                className="font-semibold text-teal-700 hover:underline dark:text-teal-400"
              >
                {showBrowse ? "Hide full symptom list" : "Browse all 132 symptoms"}
              </button>
            </div>
          </details>
        </div>

        {errorMsg && (
          <div className="mt-3 flex items-center gap-2 rounded-xl bg-rose-500/10 px-3.5 py-2.5 text-xs font-semibold text-rose-700 dark:text-rose-300">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Optional Browse All 132 Drawer */}
        {showBrowse && (
          <div className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
            <input
              type="text"
              value={catalogFilter}
              onChange={(e) => setCatalogFilter(e.target.value)}
              placeholder="Filter all 132 symptoms…"
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-900 outline-none focus:border-teal-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            />
            <div className="my-2.5 flex flex-wrap gap-1.5">
              {categories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setActiveCategory(cat)}
                  className={`rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                    activeCategory === cat
                      ? "bg-teal-700 text-white dark:bg-teal-500"
                      : "bg-slate-100 text-slate-600 hover:text-slate-900 dark:bg-slate-800 dark:text-slate-400"
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
            <div className="grid max-h-64 grid-cols-2 gap-1.5 overflow-y-auto sm:grid-cols-3">
              {filteredCatalog.map((s) => {
                const isSel = selectedIds.includes(s.id);
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => onToggleSymptom(s.id)}
                    className={`rounded-lg border px-2.5 py-1.5 text-left text-xs font-semibold transition ${
                      isSel
                        ? "border-teal-600 bg-teal-600/10 text-teal-800 dark:border-teal-400 dark:text-teal-300"
                        : "border-slate-200 bg-slate-50 text-slate-700 hover:border-teal-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                    }`}
                  >
                    {s.label}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Results Card */}
      {prediction && top && (
        <div
          ref={resultsRef}
          className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6 dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <span className="text-xs font-bold tracking-wider text-teal-700 uppercase dark:text-teal-400">
                Most likely match
              </span>
              <h2 className="mt-0.5 text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                {top.disease}
              </h2>
            </div>
            <div className="flex flex-wrap gap-2">
              <span className="rounded-full bg-teal-600/10 px-3 py-1 text-xs font-bold text-teal-800 dark:bg-teal-400/15 dark:text-teal-300">
                {top.confidence_pct}% match
              </span>
              <span className={`rounded-full px-3 py-1 text-xs font-bold ${triageStyle}`}>
                {triageLevel} attention
              </span>
            </div>
          </div>

          <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
            {prediction.severity_summary.triage_note}
          </p>

          <div className="mt-5 border-t border-slate-200 pt-4 dark:border-slate-800">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">About this condition</h3>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-700 dark:text-slate-300">
              {top.description}
            </p>
          </div>

          <div className="mt-5 border-t border-slate-200 pt-4 dark:border-slate-800">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Recommended care &amp; precautions
            </h3>
            <ul className="mt-2 grid list-disc gap-1.5 pl-5 text-sm capitalize text-slate-700 sm:grid-cols-2 dark:text-slate-300">
              {top.precautions?.length ? (
                top.precautions.map((p, idx) => <li key={idx}>{p}</li>)
              ) : (
                <li>Consult a doctor for personalized care advice.</li>
              )}
            </ul>
          </div>

          {top.typical_missing_symptoms?.length > 0 && (
            <div className="mt-5 border-t border-slate-200 pt-4 dark:border-slate-800">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Are you also experiencing any of these?{" "}
                <span className="font-normal text-slate-500 dark:text-slate-400">(tap to refine)</span>
              </h3>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {top.typical_missing_symptoms.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      const next = [...selectedIds, m.id];
                      onAddSymptom(m.id);
                      runPrediction(next, "");
                    }}
                    className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-semibold text-slate-800 transition hover:border-teal-600 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-teal-400"
                  >
                    + {m.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="mt-5 border-t border-slate-200 pt-4 dark:border-slate-800">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Other possibilities</h3>
            <div className="mt-2.5 space-y-2.5">
              {prediction.predictions.map((p) => (
                <div key={p.disease} className="grid grid-cols-[140px_1fr_54px] items-center gap-3 text-xs sm:grid-cols-[180px_1fr_58px] sm:text-sm">
                  <span className="truncate font-semibold text-slate-800 dark:text-slate-200" title={p.disease}>
                    {p.disease}
                  </span>
                  <div className="h-2.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full rounded-full bg-teal-600 dark:bg-teal-400"
                      style={{ width: `${Math.max(3, p.confidence_pct)}%` }}
                    />
                  </div>
                  <span className="text-right font-bold tabular-nums text-slate-700 dark:text-slate-300">
                    {p.confidence_pct}%
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-4 dark:border-slate-800">
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Educational tool only — not a medical diagnosis. Please consult a qualified doctor.
            </p>
            <div className="no-print flex gap-2">
              <button
                type="button"
                onClick={exportJson}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:border-teal-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Download className="h-3.5 w-3.5" />
                Save JSON
              </button>
              <button
                type="button"
                onClick={() => window.print()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:border-teal-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Printer className="h-3.5 w-3.5" />
                Print
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
