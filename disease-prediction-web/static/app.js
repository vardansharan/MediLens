(() => {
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

  const state = {
    symptoms: [],
    categories: [],
    diseases: [],
    metrics: null,
    selectedIds: new Set(),
    activeCategory: "All",
    catalogQuery: "",
    diseaseQuery: "",
    evalSplit: "test_set",
    evalModel: "random_forest",
    evalDiseaseFilter: "",
    lastPrediction: null,
    suggestTimer: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function initTheme() {
    const saved = localStorage.getItem("medlens-theme") || "light";
    document.documentElement.setAttribute("data-theme", saved);
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("medlens-theme", next);
    });
  }

  function initTabs() {
    $$(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
  }

  function switchTab(tabName) {
    $$(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  }

  async function loadAllData() {
    try {
      const [symRes, disRes, metRes] = await Promise.all([
        fetch("/api/symptoms"),
        fetch("/api/diseases"),
        fetch("/api/metrics"),
      ]);
      const symData = await symRes.json();
      const disData = await disRes.json();
      const metData = await metRes.json();

      state.symptoms = symData.symptoms;
      state.categories = ["All", ...symData.categories];
      state.diseases = disData.diseases;
      state.metrics = metData;

      renderQuickPills();
      renderCategories();
      renderCatalogSymptoms();
      renderSelectedChips();
      renderDiseaseList();
      renderEvaluation();
    } catch (err) {
      console.error("Failed to load app data:", err);
    }
  }

  function renderQuickPills() {
    const container = $("#quick-pills");
    container.innerHTML = QUICK_SYMPTOMS.map((item) => {
      const active = state.selectedIds.has(item.id);
      return `<button type="button" class="quick-pill ${active ? "active" : ""}" data-quick-id="${escapeHtml(item.id)}">${active ? "✓ " : "+ "}${escapeHtml(item.label)}</button>`;
    }).join("");

    container.querySelectorAll(".quick-pill").forEach((btn) => {
      btn.addEventListener("click", () => toggleSymptom(btn.dataset.quickId));
    });
  }

  function renderCategories() {
    const container = $("#category-pills");
    container.innerHTML = state.categories
      .map(
        (cat) =>
          `<button type="button" class="cat-pill ${cat === state.activeCategory ? "active" : ""}" data-cat="${escapeHtml(cat)}">${escapeHtml(cat)}</button>`
      )
      .join("");

    container.querySelectorAll(".cat-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeCategory = btn.dataset.cat;
        renderCategories();
        renderCatalogSymptoms();
      });
    });
  }

  function renderCatalogSymptoms() {
    const q = state.catalogQuery.trim().toLowerCase();
    const filtered = state.symptoms.filter((s) => {
      const matchCat = state.activeCategory === "All" || s.category === state.activeCategory;
      const matchQ = !q || s.label.toLowerCase().includes(q) || s.id.toLowerCase().includes(q);
      return matchCat && matchQ;
    });

    const listEl = $("#symptom-list");
    if (!filtered.length) {
      listEl.innerHTML = `<div class="muted" style="grid-column: 1 / -1; padding: 12px;">No matching symptoms.</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map((s) => {
        const isSel = state.selectedIds.has(s.id);
        return `<button type="button" class="symptom-item ${isSel ? "selected" : ""}" data-id="${escapeHtml(s.id)}">${escapeHtml(s.label)}</button>`;
      })
      .join("");

    listEl.querySelectorAll(".symptom-item").forEach((btn) => {
      btn.addEventListener("click", () => toggleSymptom(btn.dataset.id));
    });
  }

  function toggleSymptom(id) {
    if (state.selectedIds.has(id)) {
      state.selectedIds.delete(id);
    } else {
      state.selectedIds.add(id);
    }
    syncSymptomViews();
  }

  function addSymptom(id) {
    state.selectedIds.add(id);
    syncSymptomViews();
  }

  function syncSymptomViews() {
    renderQuickPills();
    renderCatalogSymptoms();
    renderSelectedChips();
  }

  function updatePredictButton() {
    const hasChips = state.selectedIds.size > 0;
    const hasText = $("#symptom-input").value.trim().length > 0;
    $("#predict-btn").disabled = !hasChips && !hasText;
  }

  function renderSelectedChips() {
    const ids = Array.from(state.selectedIds);
    $("#added-section").hidden = ids.length === 0;
    $("#added-count").textContent = String(ids.length);
    updatePredictButton();

    const symById = new Map(state.symptoms.map((s) => [s.id, s]));
    $("#selected-chips").innerHTML = ids
      .map((id) => {
        const s = symById.get(id);
        if (!s) return "";
        return `
          <span class="chip">
            <span>${escapeHtml(s.label)}</span>
            <button type="button" data-remove="${escapeHtml(id)}" aria-label="Remove ${escapeHtml(s.label)}">&times;</button>
          </span>
        `;
      })
      .join("");

    $("#selected-chips")
      .querySelectorAll("button[data-remove]")
      .forEach((btn) => btn.addEventListener("click", () => toggleSymptom(btn.dataset.remove)));
  }

  async function fetchAutocomplete(query) {
    const dropdown = $("#autocomplete-dropdown");
    const trimmed = query.trim();
    if (trimmed.length < 2 || trimmed.includes(",") || trimmed.split(/\s+/).length > 4) {
      dropdown.hidden = true;
      dropdown.innerHTML = "";
      return;
    }
    try {
      const res = await fetch(`/api/suggest-symptoms?q=${encodeURIComponent(trimmed)}`);
      const data = await res.json();
      if (!data.suggestions || !data.suggestions.length) {
        dropdown.hidden = true;
        return;
      }
      dropdown.innerHTML = data.suggestions
        .map(
          (s) => `
            <button type="button" class="autocomplete-item" data-id="${escapeHtml(s.id)}">
              <span><strong>${escapeHtml(s.label)}</strong></span>
              <span class="muted">${escapeHtml(s.category)}</span>
            </button>
          `
        )
        .join("");
      dropdown.hidden = false;

      dropdown.querySelectorAll(".autocomplete-item").forEach((btn) => {
        btn.addEventListener("click", () => {
          addSymptom(btn.dataset.id);
          $("#symptom-input").value = "";
          dropdown.hidden = true;
          $("#input-feedback").hidden = true;
        });
      });
    } catch {
      dropdown.hidden = true;
    }
  }

  async function addFromInput() {
    const input = $("#symptom-input");
    const feedback = $("#input-feedback");
    const raw = input.value.trim();
    $("#autocomplete-dropdown").hidden = true;
    if (!raw) return false;

    try {
      const res = await fetch("/api/extract-symptoms", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: raw }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not read symptoms.");

      if (data.extracted_symptoms.length) {
        data.extracted_symptoms.forEach((s) => addSymptom(s.id));
        input.value = "";
        if (data.negated_symptoms.length || data.unrecognized_phrases.length) {
          showFeedback(data);
        } else {
          feedback.hidden = true;
        }
        return true;
      }

      showFeedback(data, raw);
      return false;
    } catch (err) {
      feedback.textContent = err.message;
      feedback.hidden = false;
      return false;
    }
  }

  function showFeedback(data, raw = "") {
    const box = $("#input-feedback");
    const parts = [];
    if (data.negated_symptoms && data.negated_symptoms.length) {
      parts.push(`Excluded: ${data.negated_symptoms.map((n) => escapeHtml(n.label)).join(", ")}.`);
    }
    if (data.unrecognized_phrases && data.unrecognized_phrases.length) {
      const u = data.unrecognized_phrases[0];
      const sug = (u.suggestions || [])
        .map((s) => `<button type="button" class="mini-chip addable" data-sug-id="${escapeHtml(s.id)}">+ ${escapeHtml(s.label)}</button>`)
        .join(" ");
      parts.push(
        sug
          ? `Didn&rsquo;t recognize &ldquo;${escapeHtml(u.phrase || raw)}&rdquo;. Did you mean: ${sug}`
          : `Couldn&rsquo;t match &ldquo;${escapeHtml(u.phrase || raw)}&rdquo;. Try words like fever, cough, headache, or stomach pain.`
      );
    }
    if (!parts.length) {
      box.hidden = true;
      return;
    }
    box.innerHTML = parts.join(" ");
    box.hidden = false;
    box.querySelectorAll("button[data-sug-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        addSymptom(btn.dataset.sugId);
        $("#symptom-input").value = "";
        box.hidden = true;
      });
    });
  }

  async function runPrediction() {
    const errorEl = $("#predict-error");
    errorEl.hidden = true;

    const btn = $("#predict-btn");
    btn.disabled = true;
    btn.textContent = "Checking…";

    const pendingText = $("#symptom-input").value.trim();

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms: Array.from(state.selectedIds),
          text: pendingText,
          model: $("#model-select").value,
          top_k: 5,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.extraction) showFeedback(data.extraction, pendingText);
        throw new Error(data.error || "Unable to check conditions.");
      }

      if (data.extraction && data.extraction.extracted_symptoms.length) {
        data.extraction.extracted_symptoms.forEach((s) => addSymptom(s.id));
        $("#symptom-input").value = "";
        $("#autocomplete-dropdown").hidden = true;
        if (data.extraction.negated_symptoms.length || data.extraction.unrecognized_phrases.length) {
          showFeedback(data.extraction);
        } else {
          $("#input-feedback").hidden = true;
        }
      }

      state.lastPrediction = data;
      renderResults(data);
    } catch (err) {
      errorEl.textContent = err.message;
      errorEl.hidden = false;
    } finally {
      updatePredictButton();
      btn.textContent = "Check Possible Conditions";
    }
  }

  function renderResults(data) {
    const card = $("#results-card");
    card.hidden = false;

    const top = data.predictions[0];
    const level = data.severity_summary.triage_level;

    $("#primary-disease-title").textContent = top.disease;
    $("#primary-confidence").textContent = `${top.confidence_pct}% match`;
    const triageEl = $("#triage-badge");
    triageEl.textContent = `${level} attention`;
    triageEl.className = `pill-badge triage-${level.toLowerCase()}`;

    $("#triage-note").textContent = data.severity_summary.triage_note;
    $("#primary-description").textContent = top.description;

    $("#primary-precautions").innerHTML = top.precautions.length
      ? top.precautions.map((p) => `<li>${escapeHtml(p)}</li>`).join("")
      : "<li>Consult a doctor for personalized care advice.</li>";

    const refineSec = $("#refine-section");
    if (top.typical_missing_symptoms.length) {
      refineSec.hidden = false;
      $("#missing-typical-chips").innerHTML = top.typical_missing_symptoms
        .map(
          (m) =>
            `<button type="button" class="mini-chip addable" data-add-sym="${escapeHtml(m.id)}">+ ${escapeHtml(m.label)}</button>`
        )
        .join("");
      $("#missing-typical-chips")
        .querySelectorAll("button[data-add-sym]")
        .forEach((btn) => {
          btn.addEventListener("click", () => {
            addSymptom(btn.dataset.addSym);
            runPrediction();
          });
        });
    } else {
      refineSec.hidden = true;
    }

    $("#differential-list").innerHTML = data.predictions
      .map(
        (p) => `
          <div class="diff-row">
            <div class="diff-name" title="${escapeHtml(p.disease)}">${escapeHtml(p.disease)}</div>
            <div class="diff-bar-track">
              <div class="diff-bar-fill" style="width: ${Math.max(3, p.confidence_pct)}%"></div>
            </div>
            <div class="diff-pct">${p.confidence_pct}%</div>
          </div>
        `
      )
      .join("");

    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // Conditions Guide
  function renderDiseaseList() {
    const q = state.diseaseQuery.trim().toLowerCase();
    const filtered = state.diseases.filter((d) => !q || d.name.toLowerCase().includes(q));
    const listEl = $("#disease-list");
    listEl.innerHTML = filtered
      .map(
        (d) =>
          `<button type="button" class="disease-btn" data-disease="${escapeHtml(d.name)}">${escapeHtml(d.name)}</button>`
      )
      .join("");

    listEl.querySelectorAll(".disease-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        listEl.querySelectorAll(".disease-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const disease = state.diseases.find((d) => d.name === btn.dataset.disease);
        if (disease) renderDiseaseDetail(disease);
      });
    });
  }

  function renderDiseaseDetail(d) {
    const panel = $("#disease-detail-panel");
    panel.innerHTML = `
      <div class="card-header-flex">
        <div>
          <h2 style="margin:0; font-size:1.4rem;">${escapeHtml(d.name)}</h2>
          <p class="muted" style="margin:4px 0 0;">${d.symptoms.length} associated symptoms in dataset</p>
        </div>
        <button type="button" class="btn btn-primary btn-sm" id="load-disease-syms-btn">Check these symptoms</button>
      </div>
      <div class="result-section" style="margin-top:8px;">
        <h3>About</h3>
        <p class="body-text">${escapeHtml(d.description)}</p>
      </div>
      <div class="result-section">
        <h3>Recommended precautions</h3>
        <ul class="care-list">
          ${d.precautions.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}
        </ul>
      </div>
      <div class="result-section">
        <h3>Common symptoms</h3>
        <div class="refine-chips">
          ${d.symptoms.map((s) => `<span class="mini-chip">${escapeHtml(s.label)}</span>`).join("")}
        </div>
      </div>
    `;

    $("#load-disease-syms-btn").addEventListener("click", () => {
      state.selectedIds = new Set(d.symptoms.slice(0, 6).map((s) => s.id));
      syncSymptomViews();
      switchTab("checker");
      runPrediction();
    });
  }

  // About & Accuracy
  function renderEvaluation() {
    if (!state.metrics) return;
    const audit = state.metrics.dataset_audit;

    $("#dataset-audit-cards").innerHTML = `
      <div class="audit-card"><div class="muted">Conditions</div><div class="audit-val">${audit.num_diseases}</div></div>
      <div class="audit-card"><div class="muted">Symptoms</div><div class="audit-val">${audit.num_features}</div></div>
      <div class="audit-card"><div class="muted">Training Rows</div><div class="audit-val">${audit.training_rows.toLocaleString()}</div></div>
      <div class="audit-card"><div class="muted">Unique Profiles</div><div class="audit-val">${audit.training_unique_rows}</div></div>
      <div class="audit-card"><div class="muted">Test Cases</div><div class="audit-val">${audit.testing_rows}</div></div>
    `;

    const evalMap = state.metrics.evaluation;
    $("#model-comparison-table tbody").innerHTML = Object.values(evalMap)
      .map((m) => {
        const res = m[state.evalSplit];
        return `
          <tr>
            <td><strong>${escapeHtml(m.short_name)}</strong></td>
            <td>${(res.accuracy * 100).toFixed(2)}%</td>
            <td>${(res.macro_precision * 100).toFixed(2)}%</td>
            <td>${(res.macro_recall * 100).toFixed(2)}%</td>
            <td>${(res.macro_f1 * 100).toFixed(2)}%</td>
            <td>${res.misclassified.length} / ${res.n_samples}</td>
          </tr>
        `;
      })
      .join("");

    renderPerClassTable();
  }

  function renderPerClassTable() {
    if (!state.metrics) return;
    const modelEval = state.metrics.evaluation[state.evalModel][state.evalSplit];
    const q = state.evalDiseaseFilter.trim().toLowerCase();
    const rows = modelEval.per_class.filter((r) => !q || r.disease.toLowerCase().includes(q));

    $("#per-class-table tbody").innerHTML = rows
      .map(
        (r) => `
          <tr>
            <td><strong>${escapeHtml(r.disease)}</strong></td>
            <td>${(r.precision * 100).toFixed(1)}%</td>
            <td>${(r.recall * 100).toFixed(1)}%</td>
            <td>${(r.f1_score * 100).toFixed(1)}%</td>
            <td>${r.support}</td>
          </tr>
        `
      )
      .join("");
  }

  function bindEvents() {
    const input = $("#symptom-input");

    input.addEventListener("input", (e) => {
      updatePredictButton();
      clearTimeout(state.suggestTimer);
      state.suggestTimer = setTimeout(() => fetchAutocomplete(e.target.value), 140);
    });

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        addFromInput();
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".autocomplete-wrap")) {
        $("#autocomplete-dropdown").hidden = true;
      }
    });

    $("#add-symptom-btn").addEventListener("click", addFromInput);
    $("#predict-btn").addEventListener("click", runPrediction);

    $("#clear-symptoms-btn").addEventListener("click", () => {
      state.selectedIds.clear();
      $("#symptom-input").value = "";
      $("#input-feedback").hidden = true;
      $("#predict-error").hidden = true;
      $("#results-card").hidden = true;
      syncSymptomViews();
    });

    $("#toggle-browse-btn").addEventListener("click", () => {
      const drawer = $("#browse-drawer");
      drawer.hidden = !drawer.hidden;
      $("#toggle-browse-btn").textContent = drawer.hidden ? "Browse all 132 symptoms" : "Hide symptom list";
    });

    $("#catalog-filter").addEventListener("input", (e) => {
      state.catalogQuery = e.target.value;
      renderCatalogSymptoms();
    });

    $("#export-json-btn").addEventListener("click", () => {
      if (!state.lastPrediction) return;
      const blob = new Blob([JSON.stringify(state.lastPrediction, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `medlens-report-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    $("#print-report-btn").addEventListener("click", () => window.print());

    $("#disease-search").addEventListener("input", (e) => {
      state.diseaseQuery = e.target.value;
      renderDiseaseList();
    });

    $$(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.evalSplit = btn.dataset.split;
        renderEvaluation();
      });
    });

    $("#eval-model-select").addEventListener("change", (e) => {
      state.evalModel = e.target.value;
      renderPerClassTable();
    });

    $("#eval-disease-filter").addEventListener("input", (e) => {
      state.evalDiseaseFilter = e.target.value;
      renderPerClassTable();
    });
  }

  initTheme();
  initTabs();
  bindEvents();
  loadAllData();
})();
