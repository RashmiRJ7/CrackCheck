
(function () {
  "use strict";

  // Prevent the content script from installing twice in the same frame.
  if (window.__crackCheckInstalled) return;
  window.__crackCheckInstalled = true;

  const assets = {};
  let assetsPromise = null;

  const TIER_COLORS = {
    "Weak": "#dc2626",
    "Moderate": "#d97706",
    "Strong": "#16a34a",
    "Very Strong": "#15803d"
  };

  function loadJson(file) {
    if (typeof chrome === "undefined" || !chrome.runtime || typeof chrome.runtime.getURL !== "function") {
      return Promise.reject(new Error("Extension was reloaded — please refresh this page."));
    }
    const url = chrome.runtime.getURL("data/" + file);

    return fetch(url).then(function (response) {
      if (!response.ok) {
        throw new Error("Could not load " + file);
      }
      return response.json();
    });
  }

  function loadAssets() {
    if (assetsPromise) return assetsPromise;

    assetsPromise = Promise.all([
      loadJson("model.json"),
      loadJson("lexicon.json"),
      loadJson("rules.json"),
      loadJson("dict_ranks.json").catch(() => ({})),
      loadJson("indic_trigrams.json").catch(() => ({}))
    ]).then(function (values) {
      assets.model = values[0];
      assets.lexicon = values[1];
      assets.rules = values[2];
      assets.dictRanks = values[3];
      assets.indicTrigrams = values[4];

      // Prepare once when the model has loaded.
      assets.preparedModel = CrackModel.prepareModel(assets.model);

      return assets;
    }).catch(function (error) {
      assetsPromise = null;
      throw error;
    });

    return assetsPromise;
  }

  function createPanel() {
    const host = document.createElement("div");
    host.className = "crackcheck-host";

    const shadow = host.attachShadow({ mode: "open" });

    shadow.innerHTML = `
      <style>
        :host {
          display: block;
          width: 100%;
          margin-top: 12px;
          font-family: Arial, sans-serif;
          color: #1f2937;
        }

        .panel {
          box-sizing: border-box;
          width: 100%;
          padding: 16px;
          border: 1px solid #e5e7eb;
          border-radius: 12px;
          background: #ffffff;
          box-shadow: 0 3px 12px rgba(0,0,0,.07);
          font-size: 13px;
        }

        .header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 12px;
        }

        .brand {
          font-weight: 700;
          font-size: 15px;
        }

        .status {
          color: #64748b;
          font-size: 12px;
        }

        .tier-row {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 8px;
        }

        .tier {
          font-size: 18px;
          font-weight: 700;
        }

        .bars {
          display: flex;
          gap: 5px;
          margin-bottom: 10px;
        }

        .bar {
          height: 7px;
          flex: 1;
          border-radius: 20px;
          background: #e5e7eb;
        }

        .section {
          border-top: 1px solid #e5e7eb;
          padding-top: 12px;
          margin-top: 12px;
        }

        .section-title {
          font-weight: 700;
          margin-bottom: 8px;
        }

        .checks {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 8px;
        }

        .check {
          color: #475569;
          line-height: 1.4;
        }

        .yes {
          color: #15803d;
          font-weight: 700;
          margin-right: 5px;
        }

        .no {
          color: #94a3b8;
          font-weight: 700;
          margin-right: 5px;
        }

        .reasons {
          margin: 0;
          padding-left: 18px;
          color: #475569;
          line-height: 1.55;
        }

        .reason {
          margin-bottom: 6px;
        }

        .meta {
          color: #64748b;
          font-size: 11px;
          line-height: 1.5;
        }

        .error {
          color: #b91c1c;
        }

        .hidden {
          display: none;
        }

        @media (max-width: 380px) {
          .checks {
            grid-template-columns: 1fr;
          }
        }
      </style>

      <div class="panel hidden">
        <div class="header">
          <span class="brand">CrackCheck</span>
          <span class="status">Local analysis</span>
        </div>

        <div class="tier-row">
          <span>Password strength</span>
          <span class="tier">Waiting...</span>
        </div>

        <div class="bars">
          <div class="bar"></div>
          <div class="bar"></div>
          <div class="bar"></div>
          <div class="bar"></div>
        </div>

        <div class="meta band"></div>

        <div class="section">
          <div class="section-title">Password characteristics</div>
          <div class="checks"></div>
        </div>

        <div class="section">
          <div class="section-title">Why this result?</div>
          <ul class="reasons"></ul>
        </div>

        <div class="section meta technical"></div>
      </div>
    `;

    return {
      host: host,
      shadow: shadow
    };
  }

  function setChecks(container, features) {
    const checks = [
      ["Length", features[0] >= 12],
      ["Lowercase letters", features[2] > 0],
      ["Uppercase letters", features[3] > 0],
      ["Numbers", features[4] > 0],
      ["Symbols", features[5] > 0],
      ["Character variety", features[6] >= 3],
      ["Repeated characters", features[8] >= 3],
      ["Keyboard sequence", features[11] >= 3],
      ["Year detected", features[12] > 0 || features[13] > 0],
      ["Leetspeak substitutions", features[15] > 0],
      ["Word + suffix pattern", features[16] > 0 || features[18] > 0],
      ["Common/Indic token detected", features[21] > 0 || features[24] > 0]
    ];

    container.innerHTML = checks.map(function (item) {
      const passed = item[1];

      return `
        <div class="check">
          <span class="${passed ? "yes" : "no"}">
            ${passed ? "✓" : "•"}
          </span>
          ${item[0]}
        </div>
      `;
    }).join("");
  }

  function renderResult(panel, result) {
    const shadow = panel.shadow;
    const box = shadow.querySelector(".panel");
    const tier = shadow.querySelector(".tier");
    const bars = shadow.querySelectorAll(".bar");
    const reasons = shadow.querySelector(".reasons");

    const order = {
      "Weak": 1,
      "Moderate": 2,
      "Strong": 3,
      "Very Strong": 4
    };

    const level = order[result.tier] || 1;

    box.classList.remove("hidden");
    tier.textContent = result.tier;
    tier.style.color = TIER_COLORS[result.tier] || "#334155";

    bars.forEach(function (bar, index) {
      bar.style.background =
        index < level
          ? TIER_COLORS[result.tier]
          : "#e5e7eb";
    });

    shadow.querySelector(".band").textContent =
      "Guessability band: " + result.band;

    setChecks(shadow.querySelector(".checks"), result.features);

    reasons.innerHTML = "";

    result.reasons.forEach(function (reason) {
      const li = document.createElement("li");
      li.className = "reason";
      li.textContent =
        (reason.source === "rule" ? "Rule: " : "Model analysis: ") +
        reason.text;
      reasons.appendChild(li);
    });

    const confidence = result.confidence === null
      ? "Not shown because a rule downgraded the prediction."
      : (result.confidence * 100).toFixed(1) + "%";

    shadow.querySelector(".technical").textContent =
      "Model: XGBoost · 38 features · 13 feature groups" +
      "\nModel confidence: " + confidence +
      "\nProcessing: locally in this browser.";
  }

  function showLoading(panel) {
    const box = panel.shadow.querySelector(".panel");
    box.classList.remove("hidden");

    panel.shadow.querySelector(".tier").textContent = "Checking...";
    panel.shadow.querySelector(".band").textContent =
      "Analysing password locally...";
    panel.shadow.querySelector(".checks").innerHTML = "";
    panel.shadow.querySelector(".reasons").innerHTML = "";
    panel.shadow.querySelector(".technical").textContent = "";
  }

  function showError(panel, error) {
    const box = panel.shadow.querySelector(".panel");
    box.classList.remove("hidden");

    panel.shadow.querySelector(".tier").textContent = "Unavailable";
    panel.shadow.querySelector(".tier").style.color = "#b91c1c";
    panel.shadow.querySelector(".band").textContent =
      "CrackCheck could not complete the analysis.";
    panel.shadow.querySelector(".reasons").textContent =
      error.message || "Unknown error";
    panel.shadow.querySelector(".checks").innerHTML = "";
  }


  function isConfirmationField(input) {
    const details = [
      input.name || "",
      input.id || "",
      input.getAttribute("aria-label") || "",
      input.placeholder || ""
    ].join(" ").toLowerCase();

    return (
      details.includes("confirm") ||
      details.includes("repeat") ||
      details.includes("retype")
    );
  }


  function getPrimaryPasswordFields() {
    const inputs = Array.from(
      document.querySelectorAll('input[type="password"]')
    ).filter(function (input) {
      return input.isConnected && !input.disabled && !input.readOnly;
    });

    const forms = new Map();

    inputs.forEach(function (input) {
      const form = input.form || document;
      if (!forms.has(form)) forms.set(form, []);
      forms.get(form).push(input);
    });

    const primary = [];

    forms.forEach(function (fields) {
      const eligible = fields.filter(function (input) {
        return !isConfirmationField(input);
      });

      if (!eligible.length) return;

      const preferred = eligible.find(function (input) {
        return input.autocomplete === "new-password";
      });

      primary.push(preferred || eligible[0]);
    });

    return primary;
  }

  const attached = new WeakSet();

  function attachToField(input) {
    if (attached.has(input)) return;
    attached.add(input);

    const panel = createPanel();

    // Put one panel directly after the password field.
    input.insertAdjacentElement("afterend", panel.host);

    let debounceTimer = null;
    let requestNumber = 0;

    function update() {
      const password = input.value;
      const currentRequest = ++requestNumber;

      clearTimeout(debounceTimer);

      if (!password) {
        panel.shadow.querySelector(".panel").classList.add("hidden");
        return;
      }

      showLoading(panel);

      debounceTimer = setTimeout(function () {
        loadAssets()
          .then(function (loadedAssets) {
            if (currentRequest !== requestNumber) return;

            const result = CrackAnalyze.analyze(
              password,
              loadedAssets
            );

            if (currentRequest !== requestNumber) return;
            renderResult(panel, result);
          })
          .catch(function (error) {
            if (currentRequest !== requestNumber) return;
            showError(panel, error);
          });
      }, 300);
    }


    input.addEventListener("input", update);
    input.addEventListener("change", update);

    input.addEventListener("focus", function () {
      if (input.value) {
        update();
      }
    });

    input.addEventListener("blur", function () {
      setTimeout(function () {
        if (document.activeElement !== input) {
          panel.shadow.querySelector(".panel").classList.add("hidden");
        }
      }, 150);
    });


    // Also handle autofilled values.
    if (input.value) update();
  }

  function scanPage() {
    getPrimaryPasswordFields().forEach(attachToField);
  }

  scanPage();

  const observer = new MutationObserver(function () {
    scanPage();
  });

  observer.observe(document.documentElement, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: [
      "type",
      "autocomplete",
      "name",
      "id",
      "placeholder"
    ]
  });

  document.addEventListener("click", function () {
    setTimeout(scanPage, 250);
  });

})();
