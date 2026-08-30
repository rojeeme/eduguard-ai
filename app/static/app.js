"use strict";

const $ = (selector) => document.querySelector(selector);
const make = (tag, classes = "", text = "") => {
  const node = document.createElement(tag);
  if (classes) node.className = classes;
  if (text !== "") node.textContent = text;
  return node;
};
const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const titleCase = (value) => String(value).replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());

let currentSchema = null;
let batchReport = null;

function setTab(mode) {
  const individual = mode === "individual";
  $("#individual-panel").classList.toggle("hidden", !individual);
  $("#batch-panel").classList.toggle("hidden", individual);
  for (const [button, active] of [["#individual-tab", individual], ["#batch-tab", !individual]]) {
    $(button).setAttribute("aria-selected", String(active));
    $(button).className = active
      ? "rounded-lg bg-ink px-5 py-2.5 text-sm font-bold text-white"
      : "rounded-lg px-5 py-2.5 text-sm font-bold text-slate-600";
  }
}

$("#individual-tab").addEventListener("click", () => setTab("individual"));
$("#batch-tab").addEventListener("click", () => setTab("batch"));

async function api(url, options = {}) {
  const response = await fetch(url, options);
  let body;
  try { body = await response.json(); } catch { body = {}; }
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map(item => item.msg).join("; ")
      : body.detail;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return body;
}

function normaliseOptions(feature) {
  const raw = feature.options || feature.categories || feature.enum || [];
  return raw.map(option => typeof option === "object"
    ? { value: option.value, label: option.label ?? String(option.value) }
    : { value: option, label: String(option) });
}

function renderFeatureForm(schema) {
  const container = $("#feature-form");
  container.replaceChildren();
  const notice = $("#model-notice");
  notice.classList.remove("hidden", "border-red-200", "bg-red-50", "text-red-800", "border-cyan-200", "bg-cyan-50", "text-cyan-900");
  if (!schema.model_available) {
    notice.classList.add("border-red-200", "bg-red-50", "text-red-800");
    notice.textContent = schema.model_error || "The model for this stage is unavailable.";
  } else {
    notice.classList.add("hidden");
  }
  $("#predict-button").disabled = !schema.model_available || !schema.features.length;

  if (!schema.features.length) {
    container.append(make("p", "sm:col-span-2 rounded-xl bg-slate-50 p-4 text-sm text-slate-600", "No feature definitions are available yet."));
    return;
  }

  for (const feature of schema.features) {
    const wrapper = make("label", "block text-sm font-bold text-slate-700");
    wrapper.append(document.createTextNode(feature.label || titleCase(feature.name)));
    if (feature.description) wrapper.append(make("span", "mt-1 block text-xs font-normal leading-5 text-slate-500", feature.description));
    const options = normaliseOptions(feature);
    let input;
    if (options.length) {
      input = make("select", "mt-2 w-full rounded-xl border border-slate-300 bg-white px-4 py-3 font-medium");
      input.append(new Option("Select…", ""));
      options.forEach(option => {
        const node = new Option(option.label, JSON.stringify(option.value));
        input.append(node);
      });
    } else if (feature.type === "boolean") {
      input = make("select", "mt-2 w-full rounded-xl border border-slate-300 bg-white px-4 py-3 font-medium");
      input.append(new Option("Select…", ""), new Option("Yes", "true"), new Option("No", "false"));
    } else {
      input = make("input", "mt-2 w-full rounded-xl border border-slate-300 px-4 py-3 font-medium");
      input.type = ["integer", "number", "float"].includes(feature.type) ? "number" : "text";
      if (input.type === "number") {
        input.step = feature.step ?? (feature.type === "integer" ? "1" : "any");
        if (feature.min !== undefined) input.min = feature.min;
        if (feature.max !== undefined) input.max = feature.max;
      }
      if (feature.placeholder) input.placeholder = feature.placeholder;
    }
    input.name = feature.name;
    input.required = feature.required !== false;
    input.dataset.featureType = feature.type || "number";
    wrapper.append(input);
    container.append(wrapper);
  }
}

async function loadSchema() {
  $("#form-error").classList.add("hidden");
  $("#feature-form").replaceChildren(make("p", "sm:col-span-2 text-sm text-slate-500", "Loading fields…"));
  try {
    currentSchema = await api(`/api/v1/schema/${$("#stage").value}`);
    renderFeatureForm(currentSchema);
  } catch (error) {
    $("#feature-form").replaceChildren();
    showError("#form-error", error.message);
  }
}

function sampleValue(feature) {
  if (feature.example !== undefined) return feature.example;
  if (feature.default !== undefined) return feature.default;
  const options = normaliseOptions(feature);
  if (options.length) return options[0].value;
  if (feature.type === "boolean") return false;
  if (["integer", "number", "float"].includes(feature.type)) {
    if (feature.min !== undefined && feature.max !== undefined) return (Number(feature.min) + Number(feature.max)) / 2;
    return feature.min ?? 1;
  }
  return "Example";
}

function setInputValue(input, value) {
  if (input.tagName === "SELECT") {
    const encoded = JSON.stringify(value);
    input.value = [...input.options].some(option => option.value === encoded) ? encoded : String(value);
  } else {
    input.value = value;
  }
}

$("#example-button").addEventListener("click", () => {
  if (!currentSchema) return;
  currentSchema.features.forEach(feature => setInputValue(
    document.querySelector(`[name="${CSS.escape(feature.name)}"]`),
    sampleValue(feature)
  ));
});
$("#stage").addEventListener("change", loadSchema);

function collectFeatures() {
  const values = {};
  for (const feature of currentSchema.features) {
    const input = document.querySelector(`[name="${CSS.escape(feature.name)}"]`);
    if (!input.reportValidity()) throw new Error(`Check ${feature.label || feature.name}.`);
    let value = input.value;
    if (input.tagName === "SELECT") {
      try { value = JSON.parse(value); } catch { /* retain categorical text */ }
    } else if (input.type === "number") {
      value = Number(value);
    }
    values[feature.name] = value;
  }
  return values;
}

function showError(selector, message) {
  const node = $(selector);
  node.textContent = message;
  node.classList.remove("hidden");
}

function renderProbabilities(probabilities) {
  const container = $("#probabilities");
  container.replaceChildren();
  Object.entries(probabilities).forEach(([label, value]) => {
    const card = make("div", "rounded-xl bg-slate-50 p-3");
    card.append(make("p", "truncate text-xs font-bold text-slate-500", titleCase(label)));
    card.append(make("p", "mt-1 text-lg font-black", percent(value)));
    container.append(card);
  });
}

function renderFactors(result) {
  const container = $("#factors");
  container.replaceChildren();
  const factors = [...result.risk_factors, ...result.protective_factors];
  if (!factors.length) {
    container.append(make("p", "rounded-xl bg-slate-50 p-3 text-sm text-slate-500", "No factors could be calculated from the model's reference values."));
    return;
  }
  factors.forEach(factor => {
    const risk = factor.kind === "risk";
    const row = make("div", `rounded-xl border p-3 ${risk ? "border-red-100 bg-red-50" : "border-emerald-100 bg-emerald-50"}`);
    const heading = make("div", "flex items-center justify-between gap-3");
    heading.append(make("span", "text-sm font-bold", factor.label));
    heading.append(make("span", `text-xs font-black ${risk ? "text-red-700" : "text-emerald-700"}`, `${risk ? "+" : ""}${percent(factor.probability_change)}`));
    row.append(heading, make("p", "mt-1 text-xs text-slate-600", `Current: ${factor.value} · Reference: ${factor.reference_value}`));
    container.append(row);
  });
}

function renderSuggestions(suggestions) {
  const container = $("#suggestions");
  container.replaceChildren();
  if (!suggestions.length) {
    container.append(make("p", "rounded-xl bg-slate-50 p-3 text-sm text-slate-500", "No rule-based suggestion applies. Use professional judgement and speak with the student."));
    return;
  }
  suggestions.forEach(item => {
    const card = make("div", "rounded-xl border border-cyan-100 bg-cyan-50 p-3");
    card.append(make("p", "text-sm font-bold text-cyan-950", item.title));
    card.append(make("p", "mt-1 text-xs leading-5 text-cyan-900", item.action));
    container.append(card);
  });
}

function renderResult(result) {
  $("#result-empty").classList.add("hidden");
  $("#result-content").classList.remove("hidden");
  const risk = result.risk_level;
  $("#risk-heading").textContent = `${titleCase(risk)} risk`;
  $("#gauge").style.setProperty("--risk", result.dropout_probability * 100);
  $("#gauge").style.setProperty("--gauge-color", risk === "high" ? "#e85d4a" : risk === "moderate" ? "#f59e0b" : "#10b981");
  $("#gauge-value").textContent = percent(result.dropout_probability);
  $("#predicted-outcome").textContent = titleCase(result.predicted_class);
  $("#prediction-confidence").textContent = percent(result.confidence);
  $("#model-version").textContent = result.model_version;
  renderProbabilities(result.probabilities);
  renderFactors(result);
  renderSuggestions(result.interventions);
  $("#disclaimer").textContent = result.disclaimer;
}

$("#assessment-form").addEventListener("submit", async event => {
  event.preventDefault();
  $("#form-error").classList.add("hidden");
  const button = $("#predict-button");
  button.disabled = true;
  button.textContent = "Assessing…";
  try {
    const result = await api("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stage: $("#stage").value, features: collectFeatures() })
    });
    renderResult(result);
  } catch (error) {
    showError("#form-error", error.message);
  } finally {
    button.disabled = !currentSchema?.model_available;
    button.textContent = "Generate assessment";
  }
});

$("#csv-file").addEventListener("change", event => {
  $("#file-label").textContent = event.target.files[0]?.name || "UTF-8, within configured upload limits";
});

function card(label, value, accent = "text-ink") {
  const node = make("div", "rounded-2xl border border-slate-200 bg-white p-5 shadow-sm");
  node.append(make("p", "text-xs font-bold uppercase tracking-wide text-slate-500", label));
  node.append(make("p", `mt-2 text-3xl font-black ${accent}`, value));
  return node;
}

function renderChart(selector, data) {
  const container = $(selector);
  container.replaceChildren();
  const total = Object.values(data).reduce((sum, value) => sum + value, 0) || 1;
  Object.entries(data).sort((a, b) => b[1] - a[1]).forEach(([label, value]) => {
    const row = make("div");
    const heading = make("div", "mb-1 flex justify-between text-sm");
    heading.append(make("span", "font-semibold", titleCase(label)), make("span", "text-slate-500", `${value} · ${Math.round(value / total * 100)}%`));
    const track = make("div", "h-2.5 overflow-hidden rounded-full bg-slate-100");
    const bar = make("div", "h-full rounded-full bg-ocean");
    bar.style.width = `${value / total * 100}%`;
    track.append(bar);
    row.append(heading, track);
    container.append(row);
  });
}

function renderRows() {
  const filter = $("#row-filter").value;
  const body = $("#batch-rows");
  body.replaceChildren();
  batchReport.rows.filter(row => filter === "all" || (filter === "error" ? row.status === "error" : row.risk_level === filter)).forEach(row => {
    const tr = make("tr");
    const cells = [
      row.record_id || row.row, row.status, row.predicted_class ?? "—",
      row.dropout_probability === undefined ? "—" : percent(row.dropout_probability),
      row.risk_level ? titleCase(row.risk_level) : "—",
      row.top_risk_factor || row.error || "—"
    ];
    cells.forEach(value => tr.append(make("td", "whitespace-nowrap px-5 py-4", String(value))));
    body.append(tr);
  });
}

function renderBatch(report) {
  batchReport = report;
  $("#batch-results").classList.remove("hidden");
  const cards = $("#aggregate-cards");
  cards.replaceChildren(
    card("Rows assessed", String(report.successful_rows)),
    card("Average dropout", report.aggregate.average_dropout_probability === null ? "—" : percent(report.aggregate.average_dropout_probability), "text-ocean"),
    card("High risk", String(report.aggregate.risk_levels.high || 0), "text-coral"),
    card("Rows with errors", String(report.failed_rows), report.failed_rows ? "text-amber-600" : "text-emerald-600")
  );
  renderChart("#risk-chart", report.aggregate.risk_levels);
  renderChart("#outcome-chart", report.aggregate.predicted_classes);
  renderRows();
  if (report.ignored_sensitive_columns.length) {
    showError("#batch-error", `Ignored sensitive columns: ${report.ignored_sensitive_columns.join(", ")}`);
    $("#batch-error").classList.remove("bg-red-50", "text-red-800");
    $("#batch-error").classList.add("bg-amber-50", "text-amber-900");
  }
}

$("#batch-form").addEventListener("submit", async event => {
  event.preventDefault();
  $("#batch-error").className = "mt-4 hidden rounded-xl bg-red-50 px-4 py-3 text-sm font-medium text-red-800";
  const file = $("#csv-file").files[0];
  if (!file) return showError("#batch-error", "Choose a CSV file.");
  const data = new FormData();
  data.append("stage", $("#batch-stage").value);
  data.append("file", file);
  const button = event.submitter;
  button.disabled = true;
  button.textContent = "Analysing…";
  try {
    renderBatch(await api("/api/v1/batch", { method: "POST", body: data }));
  } catch (error) {
    showError("#batch-error", error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Analyse cohort";
  }
});

$("#row-filter").addEventListener("change", renderRows);
$("#download-button").addEventListener("click", () => {
  if (!batchReport) return;
  const url = URL.createObjectURL(new Blob([batchReport.csv_report], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `eduguard-${batchReport.stage}-report.csv`;
  link.click();
  URL.revokeObjectURL(url);
});

loadSchema();
