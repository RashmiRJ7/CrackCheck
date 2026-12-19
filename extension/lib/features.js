/**
 * Deterministic JS feature extractor mirroring ml/features.py with Math.fround() parity.
 * Uses only shared/lexicon.json (70% split), shared/dict_ranks.json, and shared/indic_trigrams.json;
 * zero network, storage, or password logging.
 * Owner: Member 2 | Docs: docs/08-contracts.md (Sections 2.1-2.5, 5.3-5.4)
 */
(function (root) {
  "use strict";

  const FEATURE_SPEC_VERSION = "1.2";
  const MAX_LEN = 128;
  const DICT_RANK_SENTINEL = 6.0;
  const LOG10_2 = Math.log10(2.0);
  const FACTORIALS = Object.freeze([1, 1, 2, 6, 24, 120, 720]);
  const DAYS_IN_MONTH = Object.freeze([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]);
  const VOWELS = new Set(["a", "e", "i", "o", "u"]);

  const LEET_MAP = Object.freeze({
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "i",
    "3": "e",
    "$": "s",
    "5": "s",
    "7": "t",
  });

  const KEYBOARD_ROWS = Object.freeze([
    "1234567890",
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
  ]);

  const KEYBOARD_POS = new Map();
  for (let r = 0; r < KEYBOARD_ROWS.length; r++) {
    const row = KEYBOARD_ROWS[r];
    for (let c = 0; c < row.length; c++) {
      KEYBOARD_POS.set(row[c], [r, c]);
    }
  }

  const FEATURE_NAMES = Object.freeze([
    "length",
    "naive_entropy_bits",
    "n_lower",
    "n_upper",
    "n_digit",
    "n_symbol",
    "n_classes",
    "shannon_entropy",
    "max_repeat_run",
    "unique_char_ratio",
    "longest_sequence_run",
    "longest_keyboard_walk",
    "ends_with_year",
    "has_year_anywhere",
    "trailing_digit_len",
    "leet_count",
    "word_plus_suffix",
    "capitalised_first_only",
    "norm_word_plus_suffix",
    "is_alpha_only",
    "n_class_transitions",
    "has_indic_token",
    "indic_coverage",
    "longest_indic_token_len",
    "has_common_token",
    "common_coverage",
    "longest_common_token_len",
    "dict_best_log10_rank",
    "dict_char_coverage",
    "est_log10_guesses",
    "uncovered_bruteforce_bits",
    "has_dob_pattern",
    "digit_unique_ratio",
    "max_chunk_repeat",
    "indic_trigram_llr",
    "longest_alpha_run_len",
    "indic_trigram_max_window_llr",
    "pronounceability_cv_ratio",
  ]);

  const FEATURE_GROUPS = Object.freeze({
    Length: [0, 1],
    CharClasses: [2, 3, 4, 5, 6],
    Entropy: [7],
    RepeatsSequences: [8, 9, 10],
    KeyboardWalk: [11],
    YearsSuffix: [12, 13, 14],
    Leetspeak: [15],
    Structure: [16, 17, 18, 19, 20],
    IndicLexicon: [21, 22, 23],
    CommonTokens: [24, 25, 26],
    DictFrequency: [27, 28, 29, 30],
    NumericPatterns: [31, 32, 33],
    IndicNameLikeness: [34, 35, 36, 37],
  });

  function isAsciiLowerCode(code) {
    return code >= 0x61 && code <= 0x7a;
  }

  function isAsciiUpperCode(code) {
    return code >= 0x41 && code <= 0x5a;
  }

  function isAsciiDigitCode(code) {
    return code >= 0x30 && code <= 0x39;
  }

  function isAsciiLetterCode(code) {
    return isAsciiLowerCode(code) || isAsciiUpperCode(code);
  }

  function toAsciiLower(text) {
    let out = "";
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      if (isAsciiUpperCode(code)) {
        out += String.fromCharCode(code + 32);
      } else {
        out += text[i];
      }
    }
    return out;
  }

  function sanitizeAndCap(pw) {
    if (typeof pw !== "string" || pw.length === 0) {
      return "";
    }
    const codePoints = Array.from(pw);
    const limit = codePoints.length < MAX_LEN ? codePoints.length : MAX_LEN;
    let out = "";
    for (let i = 0; i < limit; i++) {
      const cp = codePoints[i].codePointAt(0);
      if (cp >= 0x20 && cp <= 0x7e) {
        out += codePoints[i];
      } else {
        out += "?";
      }
    }
    return out;
  }

  function normaliseLeet(raw) {
    const lowered = toAsciiLower(raw);
    let out = "";
    for (let i = 0; i < lowered.length; i++) {
      const ch = lowered[i];
      out += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
    }
    return out;
  }

  function cleanTokenList(rawTokens) {
    const result = new Set();
    if (!Array.isArray(rawTokens)) {
      return result;
    }
    for (let i = 0; i < rawTokens.length; i++) {
      const item = rawTokens[i];
      if (typeof item === "string") {
        const tok = toAsciiLower(item);
        if (tok.length >= 4) {
          result.add(tok);
        }
      }
    }
    return result;
  }

  function maxTokenLen(tokens) {
    let maxTok = 0;
    for (const tok of tokens) {
      if (tok.length > maxTok) {
        maxTok = tok.length;
      }
    }
    return maxTok;
  }

  function prepareLexicon(jsonData) {
    const data = jsonData && typeof jsonData === "object" ? jsonData : {};
    const indicSet = new Set();
    const categories = data.categories;
    if (categories && typeof categories === "object" && !Array.isArray(categories)) {
      const lists = Object.values(categories);
      for (let i = 0; i < lists.length; i++) {
        const cleaned = cleanTokenList(lists[i]);
        for (const tok of cleaned) {
          indicSet.add(tok);
        }
      }
    }
    const commonSet = cleanTokenList(data.common_tokens);
    return {
      indic: indicSet,
      common: commonSet,
      indicMax: maxTokenLen(indicSet),
      commonMax: maxTokenLen(commonSet),
    };
  }

  function prepareDictRanks(jsonData) {
    const data = jsonData && typeof jsonData === "object" ? jsonData : {};
    const rawRanks = data.ranks && typeof data.ranks === "object" ? data.ranks : {};
    const ranks = new Map();
    let maxTok = 0;
    const entries = Object.entries(rawRanks);
    for (let i = 0; i < entries.length; i++) {
      const k = entries[i][0];
      const v = entries[i][1];
      if (typeof k === "string" && typeof v === "number" && v >= 1) {
        const tok = toAsciiLower(k);
        if (tok.length >= 3) {
          let allLower = true;
          for (let j = 0; j < tok.length; j++) {
            if (!isAsciiLowerCode(tok.charCodeAt(j))) {
              allLower = false;
              break;
            }
          }
          if (allLower) {
            ranks.set(tok, v | 0);
            if (tok.length > maxTok) {
              maxTok = tok.length;
            }
          }
        }
      }
    }
    return { ranks, maxTok };
  }

  function prepareIndicTrigrams(jsonData) {
    const data = jsonData && typeof jsonData === "object" ? jsonData : {};
    const rawLlr = data.llr && typeof data.llr === "object" ? data.llr : {};
    const llr = new Map();
    const entries = Object.entries(rawLlr);
    for (let i = 0; i < entries.length; i++) {
      const k = entries[i][0];
      const v = entries[i][1];
      if (typeof k === "string" && k.length === 3 && typeof v === "number") {
        llr.set(k, v);
      }
    }
    const defaultLlr = typeof data.default_llr === "number" ? data.default_llr : 0.0;
    return { llr, defaultLlr };
  }

  function computeShannonEntropy(raw) {
    const n = raw.length;
    if (n === 0) {
      return 0.0;
    }
    const counts = new Map();
    for (let i = 0; i < n; i++) {
      const ch = raw[i];
      counts.set(ch, (counts.get(ch) || 0) + 1);
    }
    const distinctChars = Array.from(counts.keys()).sort(
      (a, b) => a.charCodeAt(0) - b.charCodeAt(0)
    );
    let entropy = 0.0;
    for (let i = 0; i < distinctChars.length; i++) {
      const p = counts.get(distinctChars[i]) / n;
      entropy -= p * Math.log2(p);
    }
    return entropy === 0 ? 0.0 : entropy;
  }

  function computeMaxRepeatRun(raw) {
    const n = raw.length;
    if (n === 0) {
      return 0;
    }
    let best = 1;
    let current = 1;
    for (let i = 1; i < n; i++) {
      if (raw[i] === raw[i - 1]) {
        current += 1;
        if (current > best) {
          best = current;
        }
      } else {
        current = 1;
      }
    }
    return best;
  }

  function computeLongestSequenceRun(lowerRaw) {
    const n = lowerRaw.length;
    if (n === 0) {
      return 0;
    }
    let best = 1;
    let current = 1;
    let direction = 0;
    for (let i = 1; i < n; i++) {
      const codeA = lowerRaw.charCodeAt(i - 1);
      const codeB = lowerRaw.charCodeAt(i);
      const sameType =
        (isAsciiLowerCode(codeA) && isAsciiLowerCode(codeB)) ||
        (isAsciiDigitCode(codeA) && isAsciiDigitCode(codeB));
      const step = codeB - codeA;
      if (sameType && (step === 1 || step === -1)) {
        if (direction === step) {
          current += 1;
        } else {
          current = 2;
          direction = step;
        }
        if (current > best) {
          best = current;
        }
      } else {
        current = 1;
        direction = 0;
      }
    }
    return best;
  }

  function computeLongestKeyboardWalk(lowerRaw) {
    const n = lowerRaw.length;
    if (n === 0) {
      return 0;
    }
    let best = 1;
    let current = 1;
    let direction = 0;
    for (let i = 1; i < n; i++) {
      const posA = KEYBOARD_POS.get(lowerRaw[i - 1]);
      const posB = KEYBOARD_POS.get(lowerRaw[i]);
      if (posA !== undefined && posB !== undefined && posA[0] === posB[0]) {
        const step = posB[1] - posA[1];
        if (step === 1 || step === -1) {
          if (direction === step) {
            current += 1;
          } else {
            current = 2;
            direction = step;
          }
          if (current > best) {
            best = current;
          }
          continue;
        }
      }
      current = 1;
      direction = 0;
    }
    return best;
  }

  function isYearWindow(raw, start) {
    for (let offset = 0; offset < 4; offset++) {
      if (!isAsciiDigitCode(raw.charCodeAt(start + offset))) {
        return false;
      }
    }
    const yearVal = Number.parseInt(raw.slice(start, start + 4), 10);
    return yearVal >= 1900 && yearVal <= 2099;
  }

  function computeYearFeatures(raw) {
    const n = raw.length;
    const endsWithYear = n >= 4 && isYearWindow(raw, n - 4) ? 1 : 0;

    let hasYearAnywhere = 0;
    if (n >= 4) {
      for (let i = 0; i <= n - 4; i++) {
        if (isYearWindow(raw, i)) {
          hasYearAnywhere = 1;
          break;
        }
      }
    }

    let trailingDigitLen = 0;
    for (let idx = n - 1; idx >= 0; idx--) {
      if (isAsciiDigitCode(raw.charCodeAt(idx))) {
        trailingDigitLen += 1;
      } else {
        break;
      }
    }

    return { endsWithYear, hasYearAnywhere, trailingDigitLen };
  }

  function computeLeetCount(raw) {
    const n = raw.length;
    if (n < 3) {
      return 0;
    }
    let count = 0;
    for (let i = 1; i < n - 1; i++) {
      const ch = raw[i];
      if (
        Object.prototype.hasOwnProperty.call(LEET_MAP, ch) &&
        isAsciiLetterCode(raw.charCodeAt(i - 1)) &&
        isAsciiLetterCode(raw.charCodeAt(i + 1))
      ) {
        count += 1;
      }
    }
    return count;
  }

  function computeWordPlusSuffix(raw) {
    const n = raw.length;
    if (n < 2) {
      return 0;
    }
    let i = 0;
    while (i < n && isAsciiLetterCode(raw.charCodeAt(i))) {
      i += 1;
    }
    if (i === 0 || i === n) {
      return 0;
    }
    for (let j = i; j < n; j++) {
      if (isAsciiLetterCode(raw.charCodeAt(j))) {
        return 0;
      }
    }
    return 1;
  }

  function matchLexicon(norm, tokens, maxTok) {
    const n = norm.length;
    if (n < 4 || !tokens || tokens.size === 0) {
      return { covered: 0, longest: 0 };
    }
    const resolvedMax =
      typeof maxTok === "number" && Number.isFinite(maxTok) ? maxTok : maxTokenLen(tokens);
    if (resolvedMax < 4) {
      return { covered: 0, longest: 0 };
    }

    let i = 0;
    let covered = 0;
    let longest = 0;
    while (i < n) {
      let found = 0;
      const limit = resolvedMax < n - i ? resolvedMax : n - i;
      for (let len = limit; len >= 4; len--) {
        if (tokens.has(norm.slice(i, i + len))) {
          found = len;
          break;
        }
      }
      if (found > 0) {
        covered += found;
        if (found > longest) {
          longest = found;
        }
        i += found;
      } else {
        i += 1;
      }
    }
    return { covered, longest };
  }

  function charPoolSize(text) {
    let hasL = false;
    let hasU = false;
    let hasD = false;
    let hasS = false;
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i);
      if (isAsciiLowerCode(code)) {
        hasL = true;
      } else if (isAsciiUpperCode(code)) {
        hasU = true;
      } else if (isAsciiDigitCode(code)) {
        hasD = true;
      } else {
        hasS = true;
      }
    }
    return (hasL ? 26 : 0) + (hasU ? 26 : 0) + (hasD ? 10 : 0) + (hasS ? 33 : 0);
  }

  function isSeparatorCode(code) {
    return !isAsciiLetterCode(code) && !isAsciiDigitCode(code);
  }

  function isCleanCaseSpan(raw, start, end) {
    let hasUp = false;
    let hasLo = false;
    let nonFirstUp = false;
    for (let k = start; k < end; k++) {
      const code = raw.charCodeAt(k);
      if (isAsciiUpperCode(code)) {
        hasUp = true;
        if (k > start) {
          nonFirstUp = true;
        }
      } else if (isAsciiLowerCode(code)) {
        hasLo = true;
      }
    }
    return !(hasUp && hasLo && nonFirstUp);
  }

  function scorePhoneticRun(runNorm, indicTrigrams) {
    const rlen = runNorm.length;
    if (rlen < 2) {
      return { meanLlr: 0.0, maxWinLlr: 0.0, cvRatio: 0.0 };
    }
    const llrMap =
      indicTrigrams && indicTrigrams.llr instanceof Map ? indicTrigrams.llr : new Map();
    const defaultLlr =
      indicTrigrams && typeof indicTrigrams.defaultLlr === "number"
        ? indicTrigrams.defaultLlr
        : 0.0;
    const padded = `^${runNorm}$`;
    const count = padded.length - 2;
    const triVals = new Array(count);
    let total = 0.0;
    for (let idx = 0; idx < count; idx++) {
      const tri = padded.slice(idx, idx + 3);
      const val = llrMap.has(tri) ? llrMap.get(tri) : defaultLlr;
      triVals[idx] = val;
      total += val;
    }
    const meanLlr = total / count;

    let maxWinLlr = meanLlr;
    if (count > 4) {
      let winSum = triVals[0] + triVals[1] + triVals[2] + triVals[3];
      let maxSum = winSum;
      for (let idx = 4; idx < count; idx++) {
        winSum += triVals[idx] - triVals[idx - 4];
        if (winSum > maxSum) {
          maxSum = winSum;
        }
      }
      maxWinLlr = maxSum / 4.0;
    }

    let cvPairs = 0;
    for (let idx = 0; idx < rlen - 1; idx++) {
      const v1 = VOWELS.has(runNorm[idx]);
      const v2 = VOWELS.has(runNorm[idx + 1]);
      if (v1 !== v2) {
        cvPairs += 1;
      }
    }
    const cvRatio = cvPairs / (rlen - 1);
    return { meanLlr, maxWinLlr, cvRatio };
  }

  function evalPhoneticSpan(raw, normClean, start, end, indicTrigrams) {
    let s = start;
    let e = end;
    while (
      e > s &&
      e < raw.length &&
      (raw[e - 1] === "@" || raw[e - 1] === "$") &&
      isAsciiDigitCode(raw.charCodeAt(e))
    ) {
      e -= 1;
    }
    const rlen = e - s;
    if (rlen < 5 || !isCleanCaseSpan(raw, s, e)) {
      return null;
    }
    let leetN = 0;
    for (let k = s; k < e; k++) {
      const ch = raw[k];
      if (
        Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ||
        !isAsciiLetterCode(raw.charCodeAt(k))
      ) {
        leetN += 1;
      }
    }
    if (leetN > 2) {
      return null;
    }
    const sc = scorePhoneticRun(normClean.slice(s, e), indicTrigrams);
    if (
      (sc.meanLlr >= 0.45 || (sc.meanLlr >= 0.25 && sc.maxWinLlr >= 0.9)) &&
      sc.cvRatio >= 0.5
    ) {
      let priorBits = 12.0 + 0.5 * (rlen - 5);
      if (priorBits > 16.0) {
        priorBits = 16.0;
      }
      return { start: s, end: e, priorBits, hasLeet: leetN > 0 };
    }
    return null;
  }

  function findPhoneticStems(raw, indicTrigrams) {
    if (
      !raw ||
      !indicTrigrams ||
      !(indicTrigrams.llr instanceof Map) ||
      indicTrigrams.llr.size === 0
    ) {
      return [];
    }
    const normClean = normLeetSingleDigits(raw);
    const n = normClean.length;
    const stems = [];
    let i = 0;
    while (i < n) {
      if (isAsciiLowerCode(normClean.charCodeAt(i))) {
        let j = i + 1;
        while (j < n && isAsciiLowerCode(normClean.charCodeAt(j))) {
          j += 1;
        }
        const splitPoints = [];
        for (let k = i; k < j; k++) {
          if (raw[k] === "@" || raw[k] === "$") {
            splitPoints.push(k);
          }
        }
        let hasWordBoundary = false;
        for (let idx = 0; idx < splitPoints.length; idx++) {
          const k = splitPoints[idx];
          if (
            k > i &&
            k + 1 < j &&
            isAsciiLowerCode(raw.charCodeAt(k - 1)) &&
            isAsciiUpperCode(raw.charCodeAt(k + 1))
          ) {
            hasWordBoundary = true;
            break;
          }
        }
        const whole = hasWordBoundary
          ? null
          : evalPhoneticSpan(raw, normClean, i, j, indicTrigrams);
        if (whole !== null) {
          stems.push(whole);
        } else if (splitPoints.length > 0) {
          const parts = [i];
          for (let idx = 0; idx < splitPoints.length; idx++) {
            const k = splitPoints[idx];
            parts.push(k);
            parts.push(k + 1);
          }
          parts.push(j);
          for (let pIdx = 0; pIdx < parts.length; pIdx += 2) {
            const subStem = evalPhoneticSpan(
              raw,
              normClean,
              parts[pIdx],
              parts[pIdx + 1],
              indicTrigrams
            );
            if (subStem !== null) {
              stems.push(subStem);
            }
          }
        }
        i = j;
      } else {
        i += 1;
      }
    }
    return stems;
  }

  function computeDictAndEstimator(raw, norm, lowerRaw, dictRanks, lexicon, indicTrigrams) {
    const n = raw.length;
    if (n === 0) {
      return {
        dictBestLog10Rank: 0.0,
        dictCharCoverage: 0.0,
        estLog10Guesses: 0.0,
        uncoveredBruteforceBits: 0.0,
      };
    }

    const ranks = dictRanks && dictRanks.ranks instanceof Map ? dictRanks.ranks : new Map();
    let dictMax = 0;
    if (dictRanks && typeof dictRanks.maxTok === "number") {
      dictMax = dictRanks.maxTok;
    } else {
      for (const k of ranks.keys()) {
        if (k.length > dictMax) {
          dictMax = k.length;
        }
      }
    }
    const indicSet = lexicon && lexicon.indic instanceof Set ? lexicon.indic : new Set();
    const commonSet = lexicon && lexicon.common instanceof Set ? lexicon.common : new Set();
    const indicMax =
      lexicon && typeof lexicon.indicMax === "number" ? lexicon.indicMax : maxTokenLen(indicSet);
    const commonMax =
      lexicon && typeof lexicon.commonMax === "number" ? lexicon.commonMax : maxTokenLen(commonSet);
    const maxTok = Math.max(dictMax, indicMax, commonMax);

    function lookupRank(sub, len) {
      const r = ranks.get(sub);
      if (len >= 4 && (indicSet.has(sub) || commonSet.has(sub))) {
        if (r === undefined || r > 500) {
          return 500;
        }
      }
      return r;
    }

    const poolAll = charPoolSize(raw);
    const bfCharLog10 = poolAll > 1 ? Math.log10(poolAll) : LOG10_2;

    const stems = findPhoneticStems(raw, indicTrigrams);
    const stemByStart = new Map();
    for (let sIdx = 0; sIdx < stems.length; sIdx++) {
      stemByStart.set(stems[sIdx].start, stems[sIdx]);
    }

    let bestLog10Rank = DICT_RANK_SENTINEL;
    const INF = 1e18;

    // DP pass 1: boundary-aware minimum-cost segmentation for est_log10_guesses
    const dpCost = new Array(n + 1).fill(INF);
    dpCost[0] = 0.0;
    const dpPrev = new Array(n + 1).fill(0);
    const dpKind = new Array(n + 1).fill(0);
    const dpSegCost = new Array(n + 1).fill(0.0);

    for (let i = 0; i < n; i++) {
      const base = dpCost[i];
      // 0) Uncovered single character
      const c0 = base + bfCharLog10;
      if (c0 < dpCost[i + 1]) {
        dpCost[i + 1] = c0;
        dpPrev[i + 1] = i;
        dpKind[i + 1] = 0;
        dpSegCost[i + 1] = 0.0;
      }

      // 1) Year (4 digits 1900..2099)
      if (i + 4 <= n && isYearWindow(raw, i)) {
        const cost = Math.log10(200.0);
        if (cost < 4.0 * bfCharLog10 && base + cost < dpCost[i + 4]) {
          dpCost[i + 4] = base + cost;
          dpPrev[i + 4] = i;
          dpKind[i + 4] = 1;
          dpSegCost[i + 4] = cost;
        }
      }

      // 2) Repeat run >= 3 in raw
      let rLen = 1;
      while (i + rLen < n && raw[i + rLen] === raw[i]) {
        rLen += 1;
      }
      if (rLen >= 3) {
        const cost = Math.log10((poolAll > 2 ? poolAll : 2) * rLen);
        if (cost < rLen * bfCharLog10 && base + cost < dpCost[i + rLen]) {
          dpCost[i + rLen] = base + cost;
          dpPrev[i + rLen] = i;
          dpKind[i + rLen] = 2;
          dpSegCost[i + rLen] = cost;
        }
      }

      // 3) Monotonic sequence run >= 3 on lowerRaw
      if (i + 3 <= n) {
        const aCode = lowerRaw.charCodeAt(i);
        const bCode = lowerRaw.charCodeAt(i + 1);
        const sameT =
          (isAsciiLowerCode(aCode) && isAsciiLowerCode(bCode)) ||
          (isAsciiDigitCode(aCode) && isAsciiDigitCode(bCode));
        const step = bCode - aCode;
        if (sameT && (step === 1 || step === -1)) {
          let sLen = 2;
          while (i + sLen < n) {
            const paCode = lowerRaw.charCodeAt(i + sLen - 1);
            const pbCode = lowerRaw.charCodeAt(i + sLen);
            const same2 =
              (isAsciiLowerCode(paCode) && isAsciiLowerCode(pbCode)) ||
              (isAsciiDigitCode(paCode) && isAsciiDigitCode(pbCode));
            if (same2 && pbCode - paCode === step) {
              sLen += 1;
            } else {
              break;
            }
          }
          if (sLen >= 3) {
            const cost = Math.log10(26.0 * sLen);
            if (cost < sLen * bfCharLog10 && base + cost < dpCost[i + sLen]) {
              dpCost[i + sLen] = base + cost;
              dpPrev[i + sLen] = i;
              dpKind[i + sLen] = 3;
              dpSegCost[i + sLen] = cost;
            }
          }
        }
      }

      // 4) Lexicon-aware dictionary substring match len >= 3 on norm
      if (maxTok >= 3) {
        const lim = maxTok < n - i ? maxTok : n - i;
        for (let len = lim; len >= 3; len--) {
          if (
            len <= 4 &&
            (isSeparatorCode(raw.charCodeAt(i)) || isSeparatorCode(raw.charCodeAt(i + len - 1)))
          ) {
            continue;
          }
          const rank = lookupRank(norm.slice(i, i + len), len);
          if (rank !== undefined) {
            const lr = Math.log10(rank);
            if (lr < bestLog10Rank) {
              bestLog10Rank = lr;
            }
            let hasUp = false;
            let hasLo = false;
            let hasLt = false;
            for (let pos = i; pos < i + len; pos++) {
              const ch = raw[pos];
              const code = raw.charCodeAt(pos);
              if (isAsciiUpperCode(code)) {
                hasUp = true;
              } else if (isAsciiLowerCode(code)) {
                hasLo = true;
              }
              if (Object.prototype.hasOwnProperty.call(LEET_MAP, ch)) {
                hasLt = true;
              }
            }
            const pen = (hasUp && hasLo ? 0.45 : 0.0) + (hasLt ? 0.6 : 0.0);
            const cost = lr + pen;
            if (cost < len * bfCharLog10 && base + cost < dpCost[i + len]) {
              dpCost[i + len] = base + cost;
              dpPrev[i + len] = i;
              dpKind[i + len] = 4;
              dpSegCost[i + len] = cost;
            }
          }
        }
      }

      // 5) Unseen phonetic Indic stem discount (len >= 5, clean case, <= 2 leet)
      const stemInfo = stemByStart.get(i);
      if (stemInfo !== undefined) {
        const cost = stemInfo.priorBits * LOG10_2 + (stemInfo.hasLeet ? 0.6 : 0.0);
        if (cost < (stemInfo.end - i) * bfCharLog10 && base + cost < dpCost[stemInfo.end]) {
          dpCost[stemInfo.end] = base + cost;
          dpPrev[stemInfo.end] = i;
          dpKind[stemInfo.end] = 5;
          dpSegCost[stemInfo.end] = cost;
        }
      }
    }

    let estSegLog10 = 0.0;
    let nSegs = 0;
    const uncoveredChars = [];
    let bt = n;
    while (bt > 0) {
      const prev = dpPrev[bt];
      if (dpKind[bt] === 0) {
        uncoveredChars.push(raw[prev]);
      } else {
        estSegLog10 += dpSegCost[bt];
        nSegs += 1;
      }
      bt = prev;
    }

    // DP pass 2: boundary-aware max-coverage dictionary/lexicon scan (tie-break: lower rank sum)
    const covDp = new Array(n + 1).fill(-1);
    const rankDp = new Array(n + 1).fill(INF);
    const cPrev = new Array(n + 1).fill(0);
    const cMatched = new Array(n + 1).fill(false);
    covDp[0] = 0;
    rankDp[0] = 0.0;

    for (let j = 0; j < n; j++) {
      if (
        covDp[j] > covDp[j + 1] ||
        (covDp[j] === covDp[j + 1] && rankDp[j] < rankDp[j + 1])
      ) {
        covDp[j + 1] = covDp[j];
        rankDp[j + 1] = rankDp[j];
        cPrev[j + 1] = j;
        cMatched[j + 1] = false;
      }
      if (maxTok >= 3) {
        const lim = maxTok < n - j ? maxTok : n - j;
        for (let len = lim; len >= 3; len--) {
          if (
            len <= 4 &&
            (isSeparatorCode(raw.charCodeAt(j)) || isSeparatorCode(raw.charCodeAt(j + len - 1)))
          ) {
            continue;
          }
          const rank = lookupRank(norm.slice(j, j + len), len);
          if (rank !== undefined) {
            const lr = Math.log10(rank);
            if (lr < bestLog10Rank) {
              bestLog10Rank = lr;
            }
            const nextCov = covDp[j] + len;
            const nextRank = rankDp[j] + lr;
            if (
              nextCov > covDp[j + len] ||
              (nextCov === covDp[j + len] && nextRank < rankDp[j + len])
            ) {
              covDp[j + len] = nextCov;
              rankDp[j + len] = nextRank;
              cPrev[j + len] = j;
              cMatched[j + len] = true;
            }
          }
        }
      }
    }

    const dictMask = new Array(n).fill(false);
    let cbt = n;
    while (cbt > 0) {
      const prev = cPrev[cbt];
      if (cMatched[cbt]) {
        for (let k = prev; k < cbt; k++) {
          dictMask[k] = true;
        }
      }
      cbt = prev;
    }

    const dictCharCoverage = covDp[n] / n;

    // Phonetic stem discount on uncovered_bruteforce_bits (does NOT inflate dict_char_coverage)
    let phoneticBits = 0.0;
    const phonMask = new Array(n).fill(false);
    for (let sIdx = 0; sIdx < stems.length; sIdx++) {
      const st = stems[sIdx];
      const uncovIn = [];
      for (let k = st.start; k < st.end; k++) {
        if (!dictMask[k]) {
          uncovIn.push(k);
        }
      }
      if (uncovIn.length >= 4) {
        phoneticBits += st.priorBits * (uncovIn.length / (st.end - st.start));
        for (let uIdx = 0; uIdx < uncovIn.length; uIdx++) {
          phonMask[uncovIn[uIdx]] = true;
        }
      }
    }

    let f1UncovStr = "";
    for (let k = 0; k < n; k++) {
      if (!dictMask[k] && !phonMask[k]) {
        f1UncovStr += raw[k];
      }
    }

    let remBits = 0.0;
    if (f1UncovStr.length > 0) {
      const poolUncov = charPoolSize(f1UncovStr);
      remBits = poolUncov > 0 ? f1UncovStr.length * Math.log2(poolUncov) : 0.0;
    }
    const uncoveredBruteforceBits = phoneticBits + remBits;

    if (uncoveredChars.length > 0) {
      const poolU = charPoolSize(uncoveredChars.join(""));
      estSegLog10 += uncoveredChars.length * Math.log10(poolU > 2 ? poolU : 2);
      nSegs += 1;
    }
    if (nSegs > 1) {
      const idx = nSegs < 6 ? nSegs : 6;
      estSegLog10 += Math.log10(FACTORIALS[idx]);
    }
    const bfAll = n * Math.log10(poolAll > 2 ? poolAll : 2);
    const estLog10Guesses = estSegLog10 < bfAll ? estSegLog10 : bfAll;

    return {
      dictBestLog10Rank: bestLog10Rank,
      dictCharCoverage,
      estLog10Guesses,
      uncoveredBruteforceBits,
    };
  }

  function normLeetSingleDigits(raw) {
    const lower = toAsciiLower(raw);
    let out = "";
    const n = lower.length;
    let i = 0;
    while (i < n) {
      const ch = lower[i];
      if (isAsciiDigitCode(lower.charCodeAt(i))) {
        let j = i;
        while (j < n && isAsciiDigitCode(lower.charCodeAt(j))) {
          j += 1;
        }
        if (j - i >= 2) {
          out += lower.slice(i, j);
        } else {
          out += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
        }
        i = j;
      } else {
        out += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
        i += 1;
      }
    }
    return out;
  }

  function computeIndicExtended(raw, indicTrigrams) {
    if (!raw) {
      return {
        indicTrigramLlr: 0.0,
        longestAlphaRunLen: 0,
        indicTrigramMaxWindowLlr: 0.0,
        pronounceabilityCvRatio: 0.0,
      };
    }
    const normClean = normLeetSingleDigits(raw);
    const n = normClean.length;
    let bestRun = "";
    let i = 0;
    while (i < n) {
      if (isAsciiLowerCode(normClean.charCodeAt(i))) {
        let j = i + 1;
        while (j < n && isAsciiLowerCode(normClean.charCodeAt(j))) {
          j += 1;
        }
        if (j - i > bestRun.length) {
          bestRun = normClean.slice(i, j);
        }
        i = j;
      } else {
        i += 1;
      }
    }

    const rlen = bestRun.length;
    if (rlen < 2) {
      return {
        indicTrigramLlr: 0.0,
        longestAlphaRunLen: rlen,
        indicTrigramMaxWindowLlr: 0.0,
        pronounceabilityCvRatio: 0.0,
      };
    }

    const sc = scorePhoneticRun(bestRun, indicTrigrams);
    return {
      indicTrigramLlr: sc.meanLlr,
      longestAlphaRunLen: rlen,
      indicTrigramMaxWindowLlr: sc.maxWinLlr,
      pronounceabilityCvRatio: sc.cvRatio,
    };
  }

  function computeIndicNameLikeness(raw, indicTrigrams) {
    const ext = computeIndicExtended(raw, indicTrigrams);
    return {
      indicTrigramLlr: ext.indicTrigramLlr,
      longestAlphaRunLen: ext.longestAlphaRunLen,
    };
  }

  function computeNormWordPlusSuffix(raw) {
    const n = raw.length;
    if (n < 2 || !isAsciiLetterCode(raw.charCodeAt(0))) {
      return 0;
    }
    if (computeWordPlusSuffix(raw) === 1) {
      return 1;
    }
    const lower = toAsciiLower(raw);
    let normClean = "";
    let p = 0;
    while (p < n) {
      const ch = lower[p];
      if (isAsciiDigitCode(ch.charCodeAt(0))) {
        let q = p;
        while (q < n && isAsciiDigitCode(lower.charCodeAt(q))) {
          q += 1;
        }
        if (q - p >= 2) {
          normClean += lower.slice(p, q);
        } else {
          normClean += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
        }
        p = q;
      } else if (
        (raw[p] === "@" || raw[p] === "$") &&
        p > 0 &&
        p + 1 < n &&
        isAsciiLowerCode(raw.charCodeAt(p - 1)) &&
        isAsciiUpperCode(raw.charCodeAt(p + 1))
      ) {
        normClean += raw[p];
        p += 1;
      } else {
        normClean += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
        p += 1;
      }
    }
    const m = normClean.length;
    let i = 0;
    while (i < m && isAsciiLowerCode(normClean.charCodeAt(i))) {
      i += 1;
    }
    if (i === 0 || i === m) {
      return 0;
    }
    for (let j = i; j < m; j++) {
      if (isAsciiLowerCode(normClean.charCodeAt(j))) {
        return 0;
      }
    }
    return 1;
  }

  function charClassId(code) {
    if (isAsciiLowerCode(code)) {
      return 0;
    }
    if (isAsciiUpperCode(code)) {
      return 1;
    }
    if (isAsciiDigitCode(code)) {
      return 2;
    }
    return 3;
  }

  function computeNClassTransitions(raw) {
    const n = raw.length;
    if (n <= 1) {
      return 0.0;
    }
    let changes = 0;
    let prev = charClassId(raw.charCodeAt(0));
    for (let i = 1; i < n; i++) {
      const cur = charClassId(raw.charCodeAt(i));
      if (cur !== prev) {
        changes += 1;
        prev = cur;
      }
    }
    return changes / (n - 1);
  }

  function isValidDm(day, month) {
    return month >= 1 && month <= 12 && day >= 1 && day <= DAYS_IN_MONTH[month];
  }

  function parseDigits(s, start, len) {
    let val = 0;
    for (let k = 0; k < len; k++) {
      val = val * 10 + (s.charCodeAt(start + k) - 0x30);
    }
    return val;
  }

  function computeHasDobPattern(raw) {
    const n = raw.length;
    if (n < 6) {
      return 0;
    }

    let i = 0;
    while (i < n) {
      if (isAsciiDigitCode(raw.charCodeAt(i))) {
        let j = i + 1;
        while (j < n && isAsciiDigitCode(raw.charCodeAt(j))) {
          j += 1;
        }
        const rlen = j - i;
        if (rlen === 8) {
          const dd = parseDigits(raw, i, 2);
          const mm = parseDigits(raw, i + 2, 2);
          const yyyy = parseDigits(raw, i + 4, 4);
          if (isValidDm(dd, mm) && yyyy >= 1940 && yyyy <= 2029) {
            return 1;
          }
          const yyyy2 = parseDigits(raw, i, 4);
          const mm2 = parseDigits(raw, i + 4, 2);
          const dd2 = parseDigits(raw, i + 6, 2);
          if (yyyy2 >= 1940 && yyyy2 <= 2029 && isValidDm(dd2, mm2)) {
            return 1;
          }
        } else if (rlen === 6) {
          const dd = parseDigits(raw, i, 2);
          const mm = parseDigits(raw, i + 2, 2);
          if (isValidDm(dd, mm)) {
            return 1;
          }
        }
        i = j;
      } else {
        i += 1;
      }
    }

    for (let idx = 0; idx < n; idx++) {
      if (!isAsciiDigitCode(raw.charCodeAt(idx))) {
        continue;
      }
      if (idx > 0 && isAsciiDigitCode(raw.charCodeAt(idx - 1))) {
        continue;
      }
      const sep1 = raw[idx + 2];
      if (
        idx + 7 < n &&
        (sep1 === "/" || sep1 === "-" || sep1 === ".") &&
        raw[idx + 5] === sep1
      ) {
        if (
          isAsciiDigitCode(raw.charCodeAt(idx + 1)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 3)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 4)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 6)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 7))
        ) {
          const dd = parseDigits(raw, idx, 2);
          const mm = parseDigits(raw, idx + 3, 2);
          if (isValidDm(dd, mm)) {
            if (
              idx + 9 < n &&
              isAsciiDigitCode(raw.charCodeAt(idx + 8)) &&
              isAsciiDigitCode(raw.charCodeAt(idx + 9)) &&
              (idx + 10 === n || !isAsciiDigitCode(raw.charCodeAt(idx + 10)))
            ) {
              const yyyy = parseDigits(raw, idx + 6, 4);
              if (yyyy >= 1940 && yyyy <= 2029) {
                return 1;
              }
            } else if (idx + 8 === n || !isAsciiDigitCode(raw.charCodeAt(idx + 8))) {
              return 1;
            }
          }
        }
      }
      const sep2 = raw[idx + 4];
      if (
        idx + 9 < n &&
        (sep2 === "/" || sep2 === "-" || sep2 === ".") &&
        raw[idx + 7] === sep2
      ) {
        if (
          isAsciiDigitCode(raw.charCodeAt(idx + 1)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 2)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 3)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 5)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 6)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 8)) &&
          isAsciiDigitCode(raw.charCodeAt(idx + 9)) &&
          (idx + 10 === n || !isAsciiDigitCode(raw.charCodeAt(idx + 10)))
        ) {
          const yyyy = parseDigits(raw, idx, 4);
          const mm = parseDigits(raw, idx + 5, 2);
          const dd = parseDigits(raw, idx + 8, 2);
          if (yyyy >= 1940 && yyyy <= 2029 && isValidDm(dd, mm)) {
            return 1;
          }
        }
      }
    }
    return 0;
  }

  function computeMaxChunkRepeat(lowerRaw) {
    const n = lowerRaw.length;
    if (n < 4) {
      return 0;
    }
    let best = 0;
    for (const unitLen of [2, 3]) {
      if (n < 2 * unitLen) {
        continue;
      }
      for (let i = 0; i <= n - 2 * unitLen; i++) {
        const unit = lowerRaw.slice(i, i + unitLen);
        let pos = i + unitLen;
        while (pos + unitLen <= n && lowerRaw.slice(pos, pos + unitLen) === unit) {
          pos += unitLen;
        }
        const cov = pos - i;
        if (cov >= 2 * unitLen && cov > best) {
          best = cov;
        }
      }
    }
    return best;
  }

  function toF32(value) {
    if (value === 0) {
      return 0;
    }
    return Math.fround(value);
  }

  function extract(pw, lexicon, dictRanks, indicTrigrams) {
    const lex = lexicon && typeof lexicon === "object" ? lexicon : {};
    const resolvedDict = dictRanks || lex.dictRanks || { ranks: new Map(), maxTok: 0 };
    const resolvedTrig =
      indicTrigrams || lex.indicTrigrams || { llr: new Map(), defaultLlr: 0.0 };
    const indicSet = lex.indic instanceof Set ? lex.indic : new Set();
    const commonSet = lex.common instanceof Set ? lex.common : new Set();
    const indicMax = typeof lex.indicMax === "number" ? lex.indicMax : undefined;
    const commonMax = typeof lex.commonMax === "number" ? lex.commonMax : undefined;

    const raw = sanitizeAndCap(pw);
    const n = raw.length;
    if (n === 0) {
      return new Array(38).fill(0);
    }

    let nLower = 0;
    let nUpper = 0;
    let nDigit = 0;
    const distinctChars = new Set();
    const distinctDigits = new Set();
    for (let i = 0; i < n; i++) {
      const ch = raw[i];
      distinctChars.add(ch);
      const code = raw.charCodeAt(i);
      if (isAsciiLowerCode(code)) {
        nLower += 1;
      } else if (isAsciiUpperCode(code)) {
        nUpper += 1;
      } else if (isAsciiDigitCode(code)) {
        nDigit += 1;
        distinctDigits.add(ch);
      }
    }

    const nSymbol = n - nLower - nUpper - nDigit;
    const nClasses =
      (nLower > 0 ? 1 : 0) +
      (nUpper > 0 ? 1 : 0) +
      (nDigit > 0 ? 1 : 0) +
      (nSymbol > 0 ? 1 : 0);
    const pool =
      26 * (nLower > 0 ? 1 : 0) +
      26 * (nUpper > 0 ? 1 : 0) +
      10 * (nDigit > 0 ? 1 : 0) +
      33 * (nSymbol > 0 ? 1 : 0);
    const naiveEntropyBits = pool > 0 ? n * Math.log2(pool) : 0.0;

    const shannonEntropy = computeShannonEntropy(raw);
    const maxRepeatRun = computeMaxRepeatRun(raw);
    const uniqueCharRatio = distinctChars.size / n;

    const lowerRaw = toAsciiLower(raw);
    const longestSequenceRun = computeLongestSequenceRun(lowerRaw);
    const longestKeyboardWalk = computeLongestKeyboardWalk(lowerRaw);

    const yearFeats = computeYearFeatures(raw);
    const leetCount = computeLeetCount(raw);
    const wordPlusSuffix = computeWordPlusSuffix(raw);
    const capitalisedFirstOnly = n >= 2 && isAsciiUpperCode(raw.charCodeAt(0)) && nUpper === 1 ? 1 : 0;

    const normWordPlusSuffix = computeNormWordPlusSuffix(raw);
    const isAlphaOnly = n > 0 && nDigit === 0 && nSymbol === 0 ? 1 : 0;
    const nClassTransitions = computeNClassTransitions(raw);

    const norm = normaliseLeet(raw);
    const indicMatch = matchLexicon(norm, indicSet, indicMax);
    const hasIndicToken = indicMatch.longest > 0 ? 1 : 0;
    const indicCoverage = indicMatch.covered / n;

    const commonMatch = matchLexicon(norm, commonSet, commonMax);
    const hasCommonToken = commonMatch.longest > 0 ? 1 : 0;
    const commonCoverage = commonMatch.covered / n;

    const dictEst = computeDictAndEstimator(
      raw,
      norm,
      lowerRaw,
      resolvedDict,
      {
        indic: indicSet,
        common: commonSet,
        indicMax,
        commonMax,
      },
      resolvedTrig
    );
    const hasDobPattern = computeHasDobPattern(raw);
    const digitUniqueRatio = nDigit > 0 ? distinctDigits.size / nDigit : 0.0;
    const maxChunkRepeat = computeMaxChunkRepeat(lowerRaw);
    const nameLike = computeIndicExtended(raw, resolvedTrig);

    const rawValues = [
      n,
      naiveEntropyBits,
      nLower,
      nUpper,
      nDigit,
      nSymbol,
      nClasses,
      shannonEntropy,
      maxRepeatRun,
      uniqueCharRatio,
      longestSequenceRun,
      longestKeyboardWalk,
      yearFeats.endsWithYear,
      yearFeats.hasYearAnywhere,
      yearFeats.trailingDigitLen,
      leetCount,
      wordPlusSuffix,
      capitalisedFirstOnly,
      normWordPlusSuffix,
      isAlphaOnly,
      nClassTransitions,
      hasIndicToken,
      indicCoverage,
      indicMatch.longest,
      hasCommonToken,
      commonCoverage,
      commonMatch.longest,
      dictEst.dictBestLog10Rank,
      dictEst.dictCharCoverage,
      dictEst.estLog10Guesses,
      dictEst.uncoveredBruteforceBits,
      hasDobPattern,
      digitUniqueRatio,
      maxChunkRepeat,
      nameLike.indicTrigramLlr,
      nameLike.longestAlphaRunLen,
      nameLike.indicTrigramMaxWindowLlr,
      nameLike.pronounceabilityCvRatio,
    ];

    const out = new Array(38);
    for (let i = 0; i < 38; i++) {
      out[i] = toF32(rawValues[i]);
    }
    return out;
  }

  const CrackFeatures = {
    FEATURE_SPEC_VERSION,
    MAX_LEN,
    DICT_RANK_SENTINEL,
    LEET_MAP,
    KEYBOARD_ROWS,
    FEATURE_NAMES,
    FEATURE_GROUPS,
    sanitizeAndCap,
    normaliseLeet,
    prepareLexicon,
    prepareDictRanks,
    prepareIndicTrigrams,
    matchLexicon,
    extract,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = CrackFeatures;
  } else {
    root.CrackFeatures = CrackFeatures;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
