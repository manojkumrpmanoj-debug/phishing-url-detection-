const scanForm = document.getElementById("scan-form");
const urlInput = document.getElementById("url-input");
const errorBox = document.getElementById("error-box");
const resultPanel = document.getElementById("result-panel");
const modelPill = document.getElementById("model-pill");

let loadedMetrics = null;

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    urlInput.value = btn.dataset.url;
    scanUrl(btn.dataset.url);
  });
});

scanForm.addEventListener("submit", (event) => {
  event.preventDefault();
  scanUrl(urlInput.value);
});

async function scanUrl(rawUrl) {
  errorBox.classList.add("hidden");
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: rawUrl }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Failed to analyze URL.");
    }
    renderPrediction(data);
  } catch (err) {
    resultPanel.classList.add("hidden");
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  }
}

function renderPrediction(data) {
  const isPhishing = data.label === "PHISHING";
  const badge = document.getElementById("verdict-badge");
  badge.textContent = data.label;
  badge.className = `verdict-badge ${isPhishing ? "phishing" : "safe"}`;

  document.getElementById("verdict-url").textContent = data.url;
  const riskPct = (data.phishing_probability * 100).toFixed(1);
  document.getElementById("phish-score").textContent = `${riskPct}%`;

  const meter = document.getElementById("meter-fill");
  meter.style.width = `${Math.max(4, Number(riskPct))}%`;
  meter.style.background = isPhishing ? "#e85d35" : "#0d9488";

  document.getElementById("safe-prob").textContent = `${(data.safe_probability * 100).toFixed(1)}%`;
  document.getElementById("latency-ms").textContent = `${data.latency_ms} ms`;
  document.getElementById("active-model").textContent = data.model_name;

  const signalsList = document.getElementById("signals-list");
  signalsList.innerHTML = "";
  if (data.signals && data.signals.length > 0) {
    data.signals.forEach((sig) => {
      const li = document.createElement("li");
      li.innerHTML = `<strong>${escapeHtml(sig.category)}:</strong> ${escapeHtml(sig.detail)}`;
      signalsList.appendChild(li);
    });
  } else {
    const li = document.createElement("li");
    li.textContent = "No high-risk structural anomalies detected.";
    signalsList.appendChild(li);
  }

  const featuresGrid = document.getElementById("features-grid");
  featuresGrid.innerHTML = "";
  const keyFeatures = [
    ["url_length", "URL Length"],
    ["domain_length", "Domain Length"],
    ["path_length", "Path Length"],
    ["is_https", "HTTPS"],
    ["subdomain_count", "Subdomains"],
    ["keyword_count", "Bait Keywords"],
    ["count_hyphen", "Hyphens (-)"],
    ["count_digits", "Digits"],
    ["has_ip_address", "IP Host"],
    ["has_lookalike_digits", "Look-alike"],
  ];
  keyFeatures.forEach(([key, label]) => {
    const div = document.createElement("div");
    div.className = "feat-item";
    const val = data.features[key];
    div.innerHTML = `<span class="feat-name">${label}</span><strong>${val}</strong>`;
    featuresGrid.appendChild(div);
  });

  resultPanel.classList.remove("hidden");
}

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    loadedMetrics = await res.json();

    modelPill.textContent = `Active: ${loadedMetrics.best_model}`;
    const ds = loadedMetrics.dataset;
    document.getElementById("dataset-summary").textContent =
      `${ds.source_name} — ${loadedMetrics.split.train_size.toLocaleString()} training / ${loadedMetrics.split.test_size.toLocaleString()} testing (80/20 stratified)`;
    document.getElementById("total-urls").textContent = ds.total_urls.toLocaleString();
    document.getElementById("legit-urls").textContent = `${ds.legitimate_count.toLocaleString()} (${ds.legitimate_pct}%)`;
    document.getElementById("phish-urls").textContent = `${ds.phishing_count.toLocaleString()} (${ds.phishing_pct}%)`;

    const tbody = document.getElementById("models-tbody");
    const select = document.getElementById("cm-model-select");
    tbody.innerHTML = "";
    select.innerHTML = "";

    loadedMetrics.models.forEach((m) => {
      const tr = document.createElement("tr");
      const bestTag = m.is_best ? `<span class="best-tag">Best</span>` : "";
      tr.innerHTML = `
        <td><strong>${escapeHtml(m.name)}</strong>${bestTag}</td>
        <td>${(m.accuracy * 100).toFixed(2)}%</td>
        <td>${(m.precision * 100).toFixed(2)}%</td>
        <td>${(m.recall * 100).toFixed(2)}%</td>
        <td>${(m.f1_score * 100).toFixed(2)}%</td>
        <td>${m.roc_auc.toFixed(4)}</td>
      `;
      tbody.appendChild(tr);

      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = m.name + (m.is_best ? " (Best)" : "");
      if (m.is_best) opt.selected = true;
      select.appendChild(opt);
    });

    select.addEventListener("change", () => renderConfusionMatrix(select.value));
    renderConfusionMatrix(select.value);
  } catch (err) {
    modelPill.textContent = "Model Ready";
  }
}

function renderConfusionMatrix(modelName) {
  if (!loadedMetrics) return;
  const entry = loadedMetrics.models.find((m) => m.name === modelName);
  if (!entry) return;
  const cm = entry.confusion_matrix;
  document.getElementById("cm-tp").textContent = cm.true_positive.toLocaleString();
  document.getElementById("cm-fn").textContent = cm.false_negative.toLocaleString();
  document.getElementById("cm-fp").textContent = cm.false_positive.toLocaleString();
  document.getElementById("cm-tn").textContent = cm.true_negative.toLocaleString();
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

loadMetrics();
