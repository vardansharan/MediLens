import { useState } from "react";

export default function AboutAccuracy({ metrics }) {
  const [split, setSplit] = useState("test_set");
  const [evalModel, setEvalModel] = useState("random_forest");
  const [filter, setFilter] = useState("");

  if (!metrics) {
    return (
      <div className="mx-auto max-w-5xl py-12 text-center text-sm text-slate-500">
        Loading evaluation metrics…
      </div>
    );
  }

  const audit = metrics.dataset_audit;
  const evalMap = metrics.evaluation;
  const perClass = evalMap[evalModel][split].per_class.filter(
    (r) => !filter.trim() || r.disease.toLowerCase().includes(filter.trim().toLowerCase())
  );

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
          About &amp; Accuracy
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Real dataset provenance, evaluation metrics, and important medical limitations.
        </p>
      </div>

      <div className="grid gap-5 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-base font-bold text-slate-900 dark:text-white">Medical Disclaimer</h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            MedLens is an educational machine learning project. A model trained on a public dataset is{" "}
            <strong>not</strong> medically validated and must not be used to diagnose, rule out, or treat
            any disease. Always consult a qualified healthcare professional.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-base font-bold text-slate-900 dark:text-white">Real Dataset Source</h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            Trained exclusively on the <strong>Disease Symptom Description Dataset</strong> (<code>itachi9604</code>)
            with 41 conditions, 132 symptoms, severity weights (1–7), descriptions, and precautions. No dummy data is used.
          </p>
          <div className="mt-2.5 flex gap-2 text-xs font-semibold text-teal-700 dark:text-teal-400">
            <a
              href="https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:underline"
            >
              Kaggle Dataset
            </a>
            <span>·</span>
            <a
              href="https://github.com/itachi9604/healthcare-chatbot"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:underline"
            >
              Source Repository
            </a>
          </div>
        </div>
      </div>

      {/* Audit Tiles */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        {[
          ["Conditions", audit.num_diseases],
          ["Symptoms", audit.num_features],
          ["Training Rows", audit.training_rows.toLocaleString()],
          ["Unique Profiles", audit.training_unique_rows],
          ["Test Cases", audit.testing_rows],
        ].map(([label, val]) => (
          <div
            key={label}
            className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
          >
            <div className="text-xs font-medium text-slate-500 dark:text-slate-400">{label}</div>
            <div className="mt-1 text-2xl font-extrabold text-slate-900 dark:text-white">{val}</div>
          </div>
        ))}
      </div>

      {/* Model Comparison */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-white">Model Performance</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Evaluated on Testing.csv (41 held-out cases) and deduplicated 5-fold CV (304 unique profiles).
            </p>
          </div>
          <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-1 dark:border-slate-700 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setSplit("test_set")}
              className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                split === "test_set"
                  ? "bg-white text-teal-700 shadow-sm dark:bg-slate-900 dark:text-teal-300"
                  : "text-slate-500 dark:text-slate-400"
              }`}
            >
              Testing.csv (41)
            </button>
            <button
              type="button"
              onClick={() => setSplit("dedup_cv")}
              className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                split === "dedup_cv"
                  ? "bg-white text-teal-700 shadow-sm dark:bg-slate-900 dark:text-teal-300"
                  : "text-slate-500 dark:text-slate-400"
              }`}
            >
              5-Fold CV (304 unique)
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800 dark:text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Classifier</th>
                <th className="px-3 py-2.5">Accuracy</th>
                <th className="px-3 py-2.5">Precision</th>
                <th className="px-3 py-2.5">Recall</th>
                <th className="px-3 py-2.5">F1-Score</th>
                <th className="px-3 py-2.5">Errors</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {Object.values(evalMap).map((m) => {
                const res = m[split];
                return (
                  <tr key={m.key}>
                    <td className="px-3 py-2.5 font-semibold">{m.short_name}</td>
                    <td className="px-3 py-2.5">{(res.accuracy * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2.5">{(res.macro_precision * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2.5">{(res.macro_recall * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2.5">{(res.macro_f1 * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2.5">
                      {res.misclassified.length} / {res.n_samples}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-Condition Metrics */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-white">Per-Condition Metrics</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Precision, recall, and F1-score across all 41 conditions.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <select
              value={evalModel}
              onChange={(e) => setEvalModel(e.target.value)}
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium outline-none dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="random_forest">Random Forest</option>
              <option value="logistic_regression">Logistic Regression</option>
              <option value="multinomial_nb">Naive Bayes</option>
            </select>
            <input
              type="text"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter condition…"
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs outline-none focus:border-teal-600 dark:border-slate-700 dark:bg-slate-800"
            />
          </div>
        </div>

        <div className="max-h-96 overflow-y-auto">
          <table className="w-full text-left text-sm">
            <thead className="sticky top-0 bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800 dark:text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Condition</th>
                <th className="px-3 py-2.5">Precision</th>
                <th className="px-3 py-2.5">Recall</th>
                <th className="px-3 py-2.5">F1-Score</th>
                <th className="px-3 py-2.5">Support</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {perClass.map((r) => (
                <tr key={r.disease}>
                  <td className="px-3 py-2 font-semibold">{r.disease}</td>
                  <td className="px-3 py-2">{(r.precision * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2">{(r.recall * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2">{(r.f1_score * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2">{r.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
