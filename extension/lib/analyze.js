
(function (root) {
  "use strict";

  const TIERS = ["Weak", "Moderate", "Strong", "Very Strong"];

  const BANDS = {
    "Weak": "< 10^6 guesses",
    "Moderate": "10^6 - 10^8 guesses",
    "Strong": "10^8 - 10^10 guesses",
    "Very Strong": ">= 10^10 guesses"
  };

  function analyze(password, assets) {
    if (!root.CrackFeatures || !root.CrackModel) {
      throw new Error("CrackCheck feature extractor or model is not loaded.");
    }

    if (!assets || !assets.model || !assets.lexicon) {
      throw new Error("Required CrackCheck model assets are missing.");
    }

    // Prepare the model once and reuse it for subsequent passwords.
    if (!assets.preparedModel) {
      assets.preparedModel = root.CrackModel.prepareModel(assets.model);
    }

    const prepared = assets.preparedModel;

    const lexicon = root.CrackFeatures.prepareLexicon(assets.lexicon);
    const dictRanks = root.CrackFeatures.prepareDictRanks(
      assets.dictRanks || {}
    );
    const indicTrigrams = root.CrackFeatures.prepareIndicTrigrams(
      assets.indicTrigrams || {}
    );

    const features = root.CrackFeatures.extract(
      password,
      lexicon,
      dictRanks,
      indicTrigrams
    );

    const prediction = root.CrackModel.predict(features, prepared);

    const mlTier = prediction.mlTier;
    const mlIndex = prediction.mlTierIndex;
    let finalIndex = mlIndex;

    const reasons = [];

    // Apply configured downgrade-only rules, if the rules engine exists.
    if (
      root.CrackRules &&
      typeof root.CrackRules.evaluate === "function" &&
      assets.rules
    ) {
      const ruleResult = root.CrackRules.evaluate(
        password,
        assets.rules,
        assets.lexicon,
        features
      );

      if (ruleResult && Array.isArray(ruleResult.ruleReasons)) {
        ruleResult.ruleReasons.forEach(function (reason) {
          if (reason && typeof reason === "object" && typeof reason.text === "string") {
            reasons.push({
              source: reason.source || "rule",
              text: reason.text
            });
          } else if (typeof reason === "string") {
            reasons.push({
              source: "rule",
              text: reason
            });
          }
        });
      }

      if (ruleResult && Number.isInteger(ruleResult.ruleCapIndex)) {
        finalIndex = Math.min(finalIndex, ruleResult.ruleCapIndex);
      }
    }

    // Approximate feature-group influence using the model's neutral values.
    // This is explanatory analysis, not a causal explanation of the model.
    const groups = prepared.featureGroups || {};
    const changedGroups = [];

    Object.keys(groups).forEach(function (groupName) {
      const group = groups[groupName];

      if (
        !group ||
        !Array.isArray(group.indices) ||
        !Array.isArray(group.neutral)
      ) {
        return;
      }

      const modified = features.slice();

      group.indices.forEach(function (featureIndex, i) {
        modified[featureIndex] = group.neutral[i];
      });

      const ablated = root.CrackModel.predict(modified, prepared);
      const ablatedIndex = ablated.mlTierIndex;

      if (ablatedIndex !== mlIndex) {
        changedGroups.push({
          name: groupName,
          index: ablatedIndex
        });
      }
    });

    changedGroups.slice(0, 4).forEach(function (item) {
      let direction;

      if (item.index < mlIndex) {
        direction = "lowered";
      } else {
        direction = "raised";
      }

      reasons.push({
        source: "ablation",
        text:
          item.name +
          " features had an approximate influence: removing this group " +
          direction +
          " the model's predicted tier."
      });
    });

    if (reasons.length === 0) {
      reasons.push({
        source: "ablation",
        text:
          "No individual feature group changed the predicted tier in the approximate ablation check."
      });
    }

    const finalTier = TIERS[finalIndex];
    const wasDowngraded = finalIndex < mlIndex;

    return {
      tier: finalTier,
      mlTier: mlTier,
      band: BANDS[finalTier],
      confidence: wasDowngraded
        ? null
        : prediction.probabilities[mlIndex],
      probabilities: prediction.probabilities,
      reasons: reasons,
      features: features,
      zxcvbnTier: "Not connected"
    };
  }

  root.CrackAnalyze = { analyze: analyze };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = root.CrackAnalyze;
  }

})(globalThis);
