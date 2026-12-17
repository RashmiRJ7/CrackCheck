/**
 * Node parity checker: verifies extension/lib/features.js matches Python ml/features.py
 * within 1e-6 and exact IEEE-754 float32 bit equality across a JSON fixture.
 * Usage: node tests/js_features_parity_check.js <path-to-fixture.json>
 */
"use strict";

const fs = require("fs");
const path = require("path");
const CrackFeatures = require(path.resolve(__dirname, "..", "extension", "lib", "features.js"));

const TOLERANCE = 1e-6;

function float32Bits(val) {
  const buf = new ArrayBuffer(4);
  const view = new DataView(buf);
  view.setFloat32(0, val, false);
  return view.getUint32(0, false);
}

function main() {
  const fixturePath = process.argv[2];
  if (!fixturePath) {
    console.error("Usage: node tests/js_features_parity_check.js <fixture.json>");
    process.exit(2);
  }

  const rootDir = path.resolve(__dirname, "..");
  const rawText = fs.readFileSync(path.resolve(fixturePath), "utf8");
  const fixture = JSON.parse(rawText);
  const lexicon = CrackFeatures.prepareLexicon(fixture.lexicon || {});

  const dictSource =
    fixture.dict_ranks ||
    JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "dict_ranks.json"), "utf8"));
  const trigSource =
    fixture.indic_trigrams ||
    JSON.parse(fs.readFileSync(path.join(rootDir, "shared", "indic_trigrams.json"), "utf8"));
  const dictRanks = CrackFeatures.prepareDictRanks(dictSource);
  const indicTrigrams = CrackFeatures.prepareIndicTrigrams(trigSource);
  const cases = Array.isArray(fixture.cases) ? fixture.cases : [];

  let passedCases = 0;
  let totalFeaturesChecked = 0;
  let bitEqualCount = 0;
  const mismatches = [];

  for (let idx = 0; idx < cases.length; idx++) {
    const item = cases[idx];
    const expected = item.features;
    const got = CrackFeatures.extract(item.password, lexicon, dictRanks, indicTrigrams);

    if (!Array.isArray(got) || got.length !== CrackFeatures.FEATURE_NAMES.length || got.length !== expected.length) {
      mismatches.push({
        caseIndex: idx,
        name: "<length>",
        expected: expected.length,
        got: Array.isArray(got) ? got.length : typeof got,
      });
      continue;
    }

    let caseOk = true;
    for (let f = 0; f < got.length; f++) {
      totalFeaturesChecked += 1;
      const expVal = expected[f];
      const gotVal = got[f];
      const diff = Math.abs(gotVal - expVal);
      const bitsMatch = float32Bits(gotVal) === float32Bits(expVal);
      if (bitsMatch) {
        bitEqualCount += 1;
      }
      if (!Number.isFinite(gotVal) || diff > TOLERANCE || !bitsMatch) {
        caseOk = false;
        if (mismatches.length < 5) {
          mismatches.push({
            caseIndex: idx,
            name: CrackFeatures.FEATURE_NAMES[f],
            expected: expVal,
            got: gotVal,
            diff,
            bitsMatch,
          });
        }
      }
    }
    if (caseOk) {
      passedCases += 1;
    }
  }

  console.log(
    `Parity summary: ${passedCases}/${cases.length} cases passed | ` +
      `${bitEqualCount}/${totalFeaturesChecked} float32 values bit-equal | ` +
      `mismatches=${cases.length - passedCases}`
  );

  if (mismatches.length > 0) {
    console.log("First mismatches (up to 5):");
    for (const m of mismatches.slice(0, 5)) {
      console.log(
        `  case #${m.caseIndex} (${m.name}): expected=${m.expected}, got=${m.got}` +
          (m.diff !== undefined ? `, diff=${m.diff}, bitEqual=${m.bitsMatch}` : "")
      );
    }
    process.exit(1);
  }
}

main();
