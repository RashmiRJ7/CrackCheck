/**
 * Copies shared/*.json into extension/data/ before loading or packaging the unpacked Chrome extension.
 * Owner: Member 4 | Inputs: shared/*.json | Outputs: extension/data/*.json
 * Docs: docs/03-architecture.md, docs/05-roles.md
 */


/* Copy canonical shared JSON contracts into extension/data. Run: node extension/sync_shared.js */
"use strict";
const fs = require("fs");
const path = require("path");
const root = path.resolve(__dirname, "..");
const source = path.join(root, "shared");
const destination = path.join(__dirname, "data");
const required = ["model.json","golden_tests.json","rules.json","lexicon.json","dict_ranks.json","indic_trigrams.json"];
fs.mkdirSync(destination, {recursive:true});
for (const name of required) {
  const from = path.join(source, name);
  if (!fs.existsSync(from)) {
    console.error("Missing required shared file:", from);
    process.exitCode = 1;
    continue;
  }
  const raw = fs.readFileSync(from, "utf8");
  JSON.parse(raw); // Fail early on invalid JSON.
  fs.copyFileSync(from, path.join(destination, name));
  console.log("Synced", name);
}

