import { useEffect, useState } from "react";
import { Moon, Plus, Sun } from "lucide-react";
import SymptomChecker from "./components/SymptomChecker.jsx";
import ConditionsGuide from "./components/ConditionsGuide.jsx";
import AboutAccuracy from "./components/AboutAccuracy.jsx";

export default function App() {
  const [tab, setTab] = useState("checker");
  const [dark, setDark] = useState(() => localStorage.getItem("medlens-theme") === "dark");
  const [symptoms, setSymptoms] = useState([]);
  const [categories, setCategories] = useState(["All"]);
  const [diseases, setDiseases] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [selectedIds, setSelectedIds] = useState([]);
  const [pendingAutoRun, setPendingAutoRun] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("medlens-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    async function load() {
      try {
        const [symRes, disRes, metRes] = await Promise.all([
          fetch("/api/symptoms"),
          fetch("/api/diseases"),
          fetch("/api/metrics"),
        ]);
        const symData = await symRes.json();
        const disData = await disRes.json();
        const metData = await metRes.json();
        setSymptoms(symData.symptoms || []);
        setCategories(["All", ...(symData.categories || [])]);
        setDiseases(disData.diseases || []);
        setMetrics(metData);
      } catch (err) {
        console.error("Failed to fetch initial data:", err);
      }
    }
    load();
  }, []);

  const toggleSymptom = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const addSymptom = (id) => {
    setSelectedIds((prev) => (prev.includes(id) ? prev : [...prev, id]));
  };

  const handleCheckDiseaseSymptoms = (ids) => {
    setSelectedIds(ids);
    setPendingAutoRun(true);
    setTab("checker");
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Top Navbar */}
      <header className="no-print sticky top-0 z-40 border-b border-slate-200 bg-white/85 backdrop-blur-md dark:border-slate-800 dark:bg-slate-900/85">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-5 py-3">
          <div className="flex items-center gap-2.5">
            <div className="grid h-8.5 w-8.5 place-items-center rounded-xl bg-teal-700 text-white dark:bg-teal-500">
              <Plus className="h-5 w-5 stroke-[2.5]" />
            </div>
            <span className="text-lg font-extrabold tracking-tight">MedLens</span>
          </div>

          <nav className="flex rounded-full border border-slate-200 bg-slate-100 p-1 dark:border-slate-700 dark:bg-slate-800">
            {[
              ["checker", "Check Symptoms"],
              ["explorer", "Conditions"],
              ["about", "About & Accuracy"],
            ].map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`rounded-full px-4 py-1.5 text-xs font-semibold transition sm:text-sm ${
                  tab === key
                    ? "bg-white text-teal-700 shadow-xs dark:bg-slate-900 dark:text-teal-300"
                    : "text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <button
            type="button"
            onClick={() => setDark((d) => !d)}
            aria-label="Toggle theme"
            className="grid h-9 w-9 place-items-center rounded-full border border-slate-200 bg-white text-slate-700 transition hover:border-teal-600 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-teal-400"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      <main className="px-4 py-7 pb-16 sm:px-6">
        {tab === "checker" && (
          <SymptomChecker
            symptoms={symptoms}
            categories={categories}
            selectedIds={selectedIds}
            onToggleSymptom={toggleSymptom}
            onAddSymptom={addSymptom}
            onClearAll={() => setSelectedIds([])}
            pendingAutoRun={pendingAutoRun}
            onConsumeAutoRun={() => setPendingAutoRun(false)}
          />
        )}
        {tab === "explorer" && (
          <ConditionsGuide
            diseases={diseases}
            onCheckDiseaseSymptoms={handleCheckDiseaseSymptoms}
          />
        )}
        {tab === "about" && <AboutAccuracy metrics={metrics} />}
      </main>
    </div>
  );
}
