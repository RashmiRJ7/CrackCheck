/**
 * Step H Step 2: Model size, load time, per-password extract/predict latency, and 10-group ablation latency in Node.
 */
"use strict";

const fs = require("fs");
const path = require("path");
const zlib = require("zlib");

const CrackFeatures = require(path.resolve(__dirname, "..", "extension", "lib", "features.js"));
const CrackModel = require(path.resolve(__dirname, "..", "extension", "lib", "model.js"));

function quantile(sorted, q) {
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))));
  return sorted[idx];
}

function summarizeMs(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < s.length; i++) sum += s[i];
  return {
    mean: sum / s.length,
    p50: quantile(s, 0.50),
    p95: quantile(s, 0.95),
    p99: quantile(s, 0.99),
  };
}

function parseCsvPasswords(csvPath) {
  const lines = fs.readFileSync(csvPath, "utf8").split(/\r?\n/);
  const pws = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    // CSV minimal quoting: handle quoted password or plain comma-separated
    let pw = "";
    if (line[0] === '"') {
      let j = 1;
      while (j < line.length) {
        if (line[j] === '"' && line[j + 1] === '"') {
          pw += '"';
          j += 2;
        } else if (line[j] === '"') {
          break;
        } else {
          pw += line[j];
          j += 1;
        }
      }
    } else {
      const comma = line.indexOf(",");
      pw = comma >= 0 ? line.slice(0, comma) : line;
    }
    pws.push(pw);
  }
  return pws;
}

function main() {
  const rootDir = path.resolve(__dirname, "..");
  const modelPath = path.join(rootDir, "shared", "model.json");
  const lexPath = path.join(rootDir, "shared", "lexicon.json");
  const valPath = path.join(rootDir, "data", "processed", "val.csv");

  const modelBuf = fs.readFileSync(modelPath);
  const rawBytes = modelBuf.length;
  const gzipBytes = zlib.gzipSync(modelBuf).length;

  const parseTimes = [];
  let modelJson = null;
  for (let r = 0; r < 5; r++) {
    const t0 = process.hrtime.bigint();
    modelJson = JSON.parse(modelBuf.toString("utf8"));
    const t1 = process.hrtime.bigint();
    parseTimes.push(Number(t1 - t0) / 1e6);
  }

  const prepTimes = [];
  let model = null;
  for (let r = 0; r < 5; r++) {
    const t0 = process.hrtime.bigint();
    model = CrackModel.prepareModel(modelJson);
    const t1 = process.hrtime.bigint();
    prepTimes.push(Number(t1 - t0) / 1e6);
  }

  const lexJson = JSON.parse(fs.readFileSync(lexPath, "utf8"));
  const lexicon = CrackFeatures.prepareLexicon(lexJson);

  // Deterministic LCG shuffle (seed 42) of val.csv passwords -> 1000 warmup + 10000 timed
  const allValPws = parseCsvPasswords(valPath);
  let state = 42;
  for (let i = allValPws.length - 1; i > 0; i--) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const j = state % (i + 1);
    const tmp = allValPws[i];
    allValPws[i] = allValPws[j];
    allValPws[j] = tmp;
  }
  const warmup = allValPws.slice(0, 1000);
  const timed = allValPws.slice(1000, 11000);

  // Length distribution of timed 10,000 passwords
  const lens = timed.map((p) => p.length).sort((a, b) => a - b);
  let bin1_7 = 0, bin8_12 = 0, bin13_20 = 0, bin21p = 0;
  for (const l of lens) {
    if (l <= 7) bin1_7++;
    else if (l <= 12) bin8_12++;
    else if (l <= 20) bin13_20++;
    else bin21p++;
  }

  // Warmup
  for (const pw of warmup) {
    const fv = CrackFeatures.extract(pw, lexicon);
    CrackModel.predict(fv, model);
  }

  const extractMs = new Array(timed.length);
  const predictMs = new Array(timed.length);
  const combinedMs = new Array(timed.length);

  for (let i = 0; i < timed.length; i++) {
    const pw = timed[i];
    const t0 = process.hrtime.bigint();
    const fv = CrackFeatures.extract(pw, lexicon);
    const t1 = process.hrtime.bigint();
    CrackModel.predict(fv, model);
    const t2 = process.hrtime.bigint();

    const e = Number(t1 - t0) / 1e6;
    const p = Number(t2 - t1) / 1e6;
    extractMs[i] = e;
    predictMs[i] = p;
    combinedMs[i] = e + p;
  }

  // 10-group leave-one-group-neutral ablation latency (on 2,000 timed passwords after warmup)
  const groupList = Object.values(model.featureGroups);
  const ablateN = 2000;
  const ablateMs = new Array(ablateN);
  for (let i = 0; i < ablateN; i++) {
    const fv = CrackFeatures.extract(timed[i], lexicon);
    const t0 = process.hrtime.bigint();
    const baseProbs = CrackModel.predictProba(fv, model);
    const work = fv.slice();
    for (let g = 0; g < groupList.length; g++) {
      const idx = groupList[g].indices;
      const neu = groupList[g].neutral;
      const saved = new Array(idx.length);
      for (let k = 0; k < idx.length; k++) {
        saved[k] = work[idx[k]];
        work[idx[k]] = neu[k];
      }
      CrackModel.predictProba(work, model);
      for (let k = 0; k < idx.length; k++) {
        work[idx[k]] = saved[k];
      }
    }
    const t1 = process.hrtime.bigint();
    ablateMs[i] = Number(t1 - t0) / 1e6;
    void baseProbs;
  }

  const eStat = summarizeMs(extractMs);
  const pStat = summarizeMs(predictMs);
  const cStat = summarizeMs(combinedMs);
  const aStat = summarizeMs(ablateMs);

  console.log(`Node version: ${process.version}`);
  console.log(`model.json raw bytes: ${rawBytes} (${(rawBytes / (1024 * 1024)).toFixed(3)} MB)`);
  console.log(`model.json gzip bytes: ${gzipBytes} (${(gzipBytes / 1024).toFixed(1)} KB)`);
  console.log(`JSON.parse ms (5 runs): cold=${parseTimes[0].toFixed(3)}, median=${summarizeMs(parseTimes).p50.toFixed(3)}`);
  console.log(`prepareModel ms (5 runs): cold=${prepTimes[0].toFixed(3)}, median=${summarizeMs(prepTimes).p50.toFixed(3)}`);
  console.log(
    `Timed 10k val length dist: min=${lens[0]}, p50=${quantile(lens, 0.5)}, p95=${quantile(lens, 0.95)}, max=${lens[lens.length - 1]} | ` +
    `bins: 1-7=${bin1_7}, 8-12=${bin8_12}, 13-20=${bin13_20}, 21+=${bin21p}`
  );
  console.log(`extract (ms):  mean=${eStat.mean.toFixed(4)} p50=${eStat.p50.toFixed(4)} p95=${eStat.p95.toFixed(4)} p99=${eStat.p99.toFixed(4)}`);
  console.log(`predict (ms):  mean=${pStat.mean.toFixed(4)} p50=${pStat.p50.toFixed(4)} p95=${pStat.p95.toFixed(4)} p99=${pStat.p99.toFixed(4)}`);
  console.log(`combined (ms): mean=${cStat.mean.toFixed(4)} p50=${cStat.p50.toFixed(4)} p95=${cStat.p95.toFixed(4)} p99=${cStat.p99.toFixed(4)}`);
  console.log(`10-group ablation (ms, n=${ablateN}): mean=${aStat.mean.toFixed(4)} p50=${aStat.p50.toFixed(4)} p95=${aStat.p95.toFixed(4)} p99=${aStat.p99.toFixed(4)}`);
}

main();
