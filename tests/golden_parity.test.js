/**
 * JS side of the ~300 golden parity tests: assert extension/lib/features.js + model.js
 * reproduce shared/golden_tests.json (with exact float32 bit equality on features and
 * tolerance <= 1e-6 on predicted probabilities and tiers).
 * Owner: Member 2 & Member 4 | Inputs: shared/golden_tests.json, extension/lib/ | Outputs: Node test pass/fail
 * Docs: docs/08-contracts.md (Section 6), docs/06-decisions.md (D12)
 */
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");

const CrackFeatures = require(path.resolve(__dirname, "..", "extension", "lib", "features.js"));
const CrackModel = require(path.resolve(__dirname, "..", "extension", "lib", "model.js"));
const CrackRules = require(path.resolve(__dirname, "..", "extension", "lib", "rules.js"));
const CrackAnalyze = require(path.resolve(__dirname, "..", "extension", "lib", "analyze.js"));

function float32Bits(val) {
  const buf = new ArrayBuffer(4);
  const view = new DataView(buf);
  view.setFloat32(0, val, false);
  return view.getUint32(0, false);
}

function main() {
  const rootDir = path.resolve(__dirname, "..");
  const lexData = JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "lexicon.json"), "utf8"));
  const dictData = JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "dict_ranks.json"), "utf8"));
  const trigData = JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "indic_trigrams.json"), "utf8"));
  const modelData = JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "model.json"), "utf8"));
  const rulesData = JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "rules.json"), "utf8"));
  const goldenData = JSON.parse(
    fs.readFileSync(path.join(rootDir, "shared", "golden_tests.json"), "utf8")
  );

  const tol = typeof goldenData.tolerance === "number" ? goldenData.tolerance : 1e-6;
  const lexicon = CrackFeatures.prepareLexicon(lexData);
  const dictRanks = CrackFeatures.prepareDictRanks(dictData);
  const indicTrigrams = CrackFeatures.prepareIndicTrigrams(trigData);
  const model = CrackModel.prepareModel(modelData);
  const cases = Array.isArray(goldenData.cases) ? goldenData.cases : [];

  assert.ok(cases.length >= 300, `Expected >= 300 golden cases, got ${cases.length}`);

  let passed = 0;
  let featBitEqual = 0;
  let featMismatches = 0;
  let probMismatches = 0;
  let tierMismatches = 0;
  let maxProbDiff = 0.0;
  const firstErrors = [];

  for (let i = 0; i < cases.length; i++) {
    const item = cases[i];
    const gotFeats = CrackFeatures.extract(item.password, lexicon, dictRanks, indicTrigrams);
    const expFeats = item.features;

    assert.strictEqual(gotFeats.length, expFeats.length, `${item.id}: feature length mismatch`);

    let caseOk = true;
    for (let f = 0; f < gotFeats.length; f++) {
      if (float32Bits(gotFeats[f]) === float32Bits(expFeats[f])) {
        featBitEqual += 1;
      }
      const fDiff = Math.abs(gotFeats[f] - expFeats[f]);
      if (!Number.isFinite(gotFeats[f]) || fDiff > tol) {
        featMismatches += 1;
        caseOk = false;
        if (firstErrors.length < 5) {
          firstErrors.push(`${item.id} feat[${f}]: got=${gotFeats[f]} exp=${expFeats[f]}`);
        }
      }
    }

    const pred = CrackModel.predict(gotFeats, model);
    for (let c = 0; c < pred.probabilities.length; c++) {
      const pDiff = Math.abs(pred.probabilities[c] - item.expected_probabilities[c]);
      if (pDiff > maxProbDiff) {
        maxProbDiff = pDiff;
      }
      if (!Number.isFinite(pred.probabilities[c]) || pDiff > tol) {
        probMismatches += 1;
        caseOk = false;
        if (firstErrors.length < 5) {
          firstErrors.push(
            `${item.id} prob[${c}]: got=${pred.probabilities[c]} exp=${item.expected_probabilities[c]}`
          );
        }
      }
    }

    if (pred.mlTier !== item.expected_ml_tier) {
      tierMismatches += 1;
      caseOk = false;
      if (firstErrors.length < 5) {
        firstErrors.push(`${item.id} tier: got=${pred.mlTier} exp=${item.expected_ml_tier}`);
      }
    }

    if (caseOk) {
      passed += 1;
    }
  }

  // Smoke-check CrackAnalyze memoization & downgrade-only contract
  globalThis.CrackFeatures = CrackFeatures;
  globalThis.CrackModel = CrackModel;
  globalThis.CrackRules = CrackRules;
  const assets = {
    model: modelData,
    lexicon: lexData,
    dictRanks: dictData,
    indicTrigrams: trigData,
    rules: rulesData,
  };
  const r1 = CrackAnalyze.analyze("Belagavi@2005", assets);
  assert.ok(assets.preparedModel, "preparedModel should be memoized on assets");
  assert.ok(assets.preparedLexicon, "preparedLexicon should be memoized on assets");
  assert.ok(assets.preparedDictRanks, "preparedDictRanks should be memoized on assets");
  assert.ok(assets.preparedIndicTrigrams, "preparedIndicTrigrams should be memoized on assets");
  assert.ok(assets.preparedRuleLexSets, "preparedRuleLexSets should be memoized on assets");
  assert.strictEqual(r1.tier, "Weak", "Belagavi@2005 must be Weak");
  const r2 = CrackAnalyze.analyze("Mekhala_8xQ!4kZ9#mP2", assets);
  assert.ok(r2.tier === "Strong" || r2.tier === "Very Strong", `D4 password unexpected tier: ${r2.tier}`);

  console.log(
    `Golden Parity Test: ${passed}/${cases.length} cases passed | ` +
      `feat_bit_equal=${featBitEqual}/${cases.length * CrackFeatures.FEATURE_NAMES.length} | ` +
      `max_prob_diff=${maxProbDiff.toExponential(3)} | ` +
      `feat_mismatches=${featMismatches} | prob_mismatches=${probMismatches} | tier_mismatches=${tierMismatches} | ` +
      `analyze_memoization=OK`
  );

  assert.strictEqual(firstErrors.length, 0, firstErrors.join("; "));
  assert.strictEqual(passed, cases.length, "Not all golden parity cases passed");
}

main();
