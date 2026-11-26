import { useState } from "react";
import { Search } from "lucide-react";

export default function ConditionsGuide({ diseases, onCheckDiseaseSymptoms }) {
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(null);

  const filtered = diseases.filter(
    (d) => !query.trim() || d.name.toLowerCase().includes(query.trim().toLowerCase())
  );

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <div>
        <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
          Conditions Guide
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Browse all {diseases.length} conditions in the dataset to inspect their descriptions, precautions, and symptoms.
        </p>
      </div>

      <div className="grid gap-5 md:grid-cols-[290px_1fr]">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search condition…"
              className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2.5 pr-3 pl-9 text-sm outline-none focus:border-teal-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            />
          </div>
          <div className="mt-3 flex max-h-[520px] flex-col gap-1.5 overflow-y-auto pr-1">
            {filtered.map((d) => {
              const active = selected?.name === d.name;
              return (
                <button
                  key={d.name}
                  type="button"
                  onClick={() => setSelected(d)}
                  className={`rounded-xl border px-3 py-2.5 text-left text-sm font-semibold transition ${
                    active
                      ? "border-teal-600 bg-teal-600/10 text-teal-800 dark:border-teal-400 dark:bg-teal-400/15 dark:text-teal-300"
                      : "border-slate-200 bg-slate-50 text-slate-700 hover:border-teal-600 dark:border-slate-800 dark:bg-slate-800/70 dark:text-slate-200"
                  }`}
                >
                  {d.name}
                </button>
              );
            })}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          {selected ? (
            <div className="space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2 className="text-xl font-extrabold text-slate-900 dark:text-white">{selected.name}</h2>
                  <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                    {selected.symptoms.length} associated symptoms in dataset
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onCheckDiseaseSymptoms(selected.symptoms.slice(0, 6).map((s) => s.id))}
                  className="rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-bold text-white transition hover:bg-teal-600 dark:bg-teal-600"
                >
                  Check these symptoms
                </button>
              </div>

              <div className="border-t border-slate-200 pt-4 dark:border-slate-800">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">About</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                  {selected.description}
                </p>
              </div>

              <div className="border-t border-slate-200 pt-4 dark:border-slate-800">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Recommended precautions</h3>
                <ul className="mt-2 grid list-disc gap-1.5 pl-5 text-sm capitalize text-slate-700 sm:grid-cols-2 dark:text-slate-300">
                  {selected.precautions.map((p, i) => (
                    <li key={i}>{p}</li>
                  ))}
                </ul>
              </div>

              <div className="border-t border-slate-200 pt-4 dark:border-slate-800">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">Common symptoms</h3>
                <div className="mt-2 flex flex-wrap gap-2">
                  {selected.symptoms.map((s) => (
                    <span
                      key={s.id}
                      className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-semibold text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      {s.label}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="py-16 text-center text-sm text-slate-500 dark:text-slate-400">
              Choose a condition on the left to view its description, precautions, and common symptoms.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
