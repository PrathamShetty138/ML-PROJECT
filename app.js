function updateVal(input) {
  input.nextElementSibling.textContent = input.value;
}

window.addEventListener("DOMContentLoaded", async () => {
  try {
    const res    = await fetch("http://127.0.0.1:5000/models");
    const data   = await res.json();
    const select = document.getElementById("modelSelect");
    const label  = document.getElementById("modelAccLabel");
    const accMap = {};
    data.models.forEach(m => { accMap[m.name] = m.accuracy; });
    const updateLabel = () => {
      const acc = accMap[select.value];
      label.textContent = acc !== undefined ? (acc * 100).toFixed(1) + "% accuracy" : "";
    };
    select.addEventListener("change", updateLabel);
    updateLabel();
  } catch (e) {
    document.getElementById("modelAccLabel").textContent = "Start app.py first";
  }
});

document.getElementById("predictionForm").addEventListener("submit", async function(e) {
  e.preventDefault();
  const get = id => parseFloat(document.getElementById(id).value);
  const payload = {
    model:                      document.getElementById("modelSelect").value,
    patientName:                document.getElementById("patientName").value.trim(),
    Age:                        get("age"),
    Gender:                     get("gender"),
    "Air Pollution":            get("airPollution"),
    "Alcohol use":              get("alcoholUse"),
    "Dust Allergy":             get("dustAllergy"),
    "OccuPational Hazards":     get("occupationalHazards"),
    "Genetic Risk":             get("geneticRisk"),
    "chronic Lung Disease":     get("chronicLungDisease"),
    "Balanced Diet":            get("balancedDiet"),
    Obesity:                    get("obesity"),
    Smoking:                    get("smoking"),
    "Smoking.1":                get("smoking"),
    "Passive Smoker":           get("passiveSmoker"),
    "Chest Pain":               get("chestPain"),
    "Coughing of Blood":        get("coughingBlood"),
    Fatigue:                    get("fatigue"),
    "Weight Loss":              get("weightLoss"),
    "Shortness of Breath":      get("shortnessBreath"),
    Wheezing:                   get("wheezing"),
    "Swallowing Difficulty":    get("swallowingDifficulty"),
    "Swallowing Difficulty.1":  get("swallowingDifficulty"),
    "Clubbing of Finger Nails": get("clubbingFingerNails"),
    "Frequent Cold":            get("frequentCold"),
    "Dry Cough":                get("dryCough"),
    Snoring:                    get("snoring")
  };

  const btn = document.querySelector(".btn-predict");
  btn.textContent = "Running prediction...";
  btn.disabled = true;

  try {
    const response = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!response.ok) throw new Error("Server error");
    showResult(await response.json());
  } catch (err) {
    alert("Could not connect to the prediction server.\nMake sure app.py is running:\n  python app.py");
    console.error(err);
  } finally {
    btn.textContent = "Run Prediction";
    btn.disabled = false;
  }
});

function showResult(result) {
  const level       = result.level;
  const confidence  = result.confidence;
  const class_probs = result.class_probs;

  const colors = { Low: "#4ade80", Medium: "#facc15", High: "#f87171" };
  const icons  = { Low: "&#x2705;", Medium: "&#x26A0;&#xFE0F;", High: "&#x1F6A8;" };
  const descs  = {
    Low:    "The assessment indicates a low risk profile. Encourage continued healthy habits and routine check-ups.",
    Medium: "Moderate risk factors detected. A clinical consultation is recommended to evaluate further.",
    High:   "High-risk indicators present. Immediate medical consultation is strongly advised."
  };

  document.getElementById("predictionForm").style.display = "none";
  document.getElementById("result").classList.remove("hidden");

  document.getElementById("resultIcon").innerHTML = icons[level];
  document.getElementById("resultTitle").textContent = level + " Risk";
  document.getElementById("resultTitle").className   = level.toLowerCase();
  document.getElementById("resultDesc").textContent  = descs[level];

  const bar = document.getElementById("riskBar");
  bar.style.width      = "0%";
  bar.style.background = colors[level];
  setTimeout(function() { bar.style.width = confidence + "%"; }, 80);

  document.getElementById("riskMeta").innerHTML =
    "<span class='risk-chip'>Confidence: " + confidence + "%</span>" +
    "<span class='risk-chip'>Model: " + result.model_used + "</span>" +
    "<span class='risk-chip'>Accuracy: " + (result.accuracy * 100).toFixed(1) + "%</span>";

  const bd = document.getElementById("classBreakdown");
  bd.innerHTML =
    probBar("Low",    class_probs.Low,    "#4ade80") +
    probBar("Medium", class_probs.Medium, "#facc15") +
    probBar("High",   class_probs.High,   "#f87171");

  document.getElementById("breakdownWrap").style.display = "block";
}

function probBar(label, pct, color) {
  return "<div style='margin-bottom:10px;'>" +
    "<div style='display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;margin-bottom:5px;'>" +
    "<span style='color:#aaa;'>" + label + "</span>" +
    "<span style='color:#fff;font-weight:600;'>" + pct + "%</span></div>" +
    "<div style='background:#2c2c2c;border-radius:50px;height:6px;overflow:hidden;'>" +
    "<div style='width:" + pct + "%;height:100%;background:" + color +
    ";border-radius:50px;transition:width 1.2s ease;'></div></div></div>";
}

function resetForm() {
  document.getElementById("predictionForm").style.display = "block";
  document.getElementById("result").classList.add("hidden");
  document.getElementById("breakdownWrap").style.display = "none";
  document.querySelectorAll("input[type='range']").forEach(function(input) {
    input.value = 1;
    input.nextElementSibling.textContent = 1;
  });
  document.getElementById("predictionForm").reset();
}

async function toggleHistory() {
  const panel = document.getElementById("historyPanel");
  if (panel.classList.contains("hidden")) {
    panel.classList.remove("hidden");
    await loadHistory();
  } else {
    panel.classList.add("hidden");
  }
}

async function loadHistory() {
  const list = document.getElementById("historyList");
  try {
    const res     = await fetch("http://127.0.0.1:5000/history");
    const records = await res.json();
    if (!records.length) {
      list.innerHTML = "<p class='no-history'>No prediction records yet.</p>";
      return;
    }
    list.innerHTML = records.map(function(r) {
      const lc = r.level.toLowerCase();
      return "<div class='history-item'>" +
        "<div class='history-header'>" +
        "<span class='history-name'>" + r.name + "</span>" +
        "<span class='history-level " + lc + "'>" + r.level + "</span></div>" +
        "<div class='history-meta'>" +
        r.timestamp + "<br>" + r.model + " &nbsp;&middot;&nbsp; " + r.confidence + "% confidence</div>" +
        "<div class='history-bars'>" +
        miniBar("Low",    r.class_probs.Low,    "#4ade80") +
        miniBar("Medium", r.class_probs.Medium, "#facc15") +
        miniBar("High",   r.class_probs.High,   "#f87171") +
        "</div></div>";
    }).join("");
  } catch (e) {
    list.innerHTML = "<p class='no-history'>Could not load history. Is app.py running?</p>";
  }
}

function miniBar(label, pct, color) {
  return "<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px;'>" +
    "<span style='font-size:0.68rem;color:#666;width:46px;flex-shrink:0;'>" + label + "</span>" +
    "<div style='flex:1;background:#2c2c2c;border-radius:4px;height:5px;overflow:hidden;'>" +
    "<div style='width:" + pct + "%;height:100%;background:" + color + ";border-radius:4px;'></div></div>" +
    "<span style='font-size:0.68rem;color:#666;width:32px;text-align:right;flex-shrink:0;'>" + pct + "%</span></div>";
}

async function clearHistory() {
  if (!confirm("Clear all prediction history?")) return;
  await fetch("http://127.0.0.1:5000/history", { method: "DELETE" });
  document.getElementById("historyList").innerHTML = "<p class='no-history'>No prediction records yet.</p>";
}