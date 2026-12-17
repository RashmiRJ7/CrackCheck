/**
 * Deterministic JS feature extractor mirroring ml/features.py with Math.fround() parity.
 * Uses only shared/lexicon.json (70% split), shared/dict_ranks.json, and shared/indic_trigrams.json;
 * zero network, storage, or password logging.
 * Owner: Member 2 | Docs: docs/08-contracts.md (Sections 2.1-2.5, 5.3-5.4)
 */
(function (root) {
  "use strict";

  const FEATURE_SPEC_VERSION = "1.1";
  const MAX_LEN = 128;
  const DICT_RANK_SENTINEL = 6.0;
  const FACTORIALS = Object.freeze([1, 1, 2, 6, 24, 120, 720]);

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
    "indic_trigram_llr",
    "longest_alpha_run_len",
  ]);

  const FEATURE_GROUPS = Object.freeze({
    Length: [0, 1],
    CharClasses: [2, 3, 4, 5, 6],
    Entropy: [7],
    RepeatsSequences: [8, 9, 10],
    KeyboardWalk: [11],
    YearsSuffix: [12, 13, 14],
    Leetspeak: [15],
    Structure: [16, 17],
    IndicLexicon: [18, 19, 20],
    CommonTokens: [21, 22, 23],
    DictFrequency: [24, 25, 26, 27],
    IndicNameLikeness: [28, 29],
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

  function computeDictAndEstimator(raw, norm, lowerRaw, dictRanks) {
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
    let maxTok = 0;
    if (dictRanks && typeof dictRanks.maxTok === "number") {
      maxTok = dictRanks.maxTok;
    } else {
      for (const k of ranks.keys()) {
        if (k.length > maxTok) {
          maxTok = k.length;
        }
      }
    }

    const poolAll = charPoolSize(raw);
    const bfCharLog10 = poolAll > 1 ? Math.log10(poolAll) : Math.log10(2.0);

    let bestLog10Rank = DICT_RANK_SENTINEL;
    let estSegLog10 = 0.0;
    let nSegs = 0;
    const uncoveredChars = [];

    let i = 0;
    while (i < n) {
      let bestGain = 0.0;
      let bestLen = 0;
      let bestCost = 0.0;

      // 1) Year (4 digits 1900..2099)
      if (i + 4 <= n && isYearWindow(raw, i)) {
        const cost = Math.log10(200.0);
        const gain = 4.0 * bfCharLog10 - cost;
        if (gain > bestGain) {
          bestGain = gain;
          bestLen = 4;
          bestCost = cost;
        }
      }

      // 2) Repeat run >= 3 in raw
      let rLen = 1;
      while (i + rLen < n && raw[i + rLen] === raw[i]) {
        rLen += 1;
      }
      if (rLen >= 3) {
        const cost = Math.log10((poolAll > 2 ? poolAll : 2) * rLen);
        const gain = rLen * bfCharLog10 - cost;
        if (gain > bestGain) {
          bestGain = gain;
          bestLen = rLen;
          bestCost = cost;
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
            const gain = sLen * bfCharLog10 - cost;
            if (gain > bestGain) {
              bestGain = gain;
              bestLen = sLen;
              bestCost = cost;
            }
          }
        }
      }

      // 4) Cleaned dictionary substring match len >= 3 on norm (longest down to 3)
      if (ranks.size > 0 && maxTok >= 3) {
        const lim = maxTok < n - i ? maxTok : n - i;
        for (let len = lim; len >= 3; len--) {
          const rank = ranks.get(norm.slice(i, i + len));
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
            const gain = len * bfCharLog10 - cost;
            if (gain > bestGain) {
              bestGain = gain;
              bestLen = len;
              bestCost = cost;
            }
          }
        }
      }

      if (bestLen > 0) {
        estSegLog10 += bestCost;
        nSegs += 1;
        i += bestLen;
      } else {
        uncoveredChars.push(raw[i]);
        i += 1;
      }
    }

    // Pure longest-first non-overlapping dictionary scan for coverage and remainder bits
    let f1Covered = 0;
    let f1UncovStr = "";
    if (ranks.size > 0 && maxTok >= 3) {
      let j = 0;
      while (j < n) {
        let found = 0;
        const lim = maxTok < n - j ? maxTok : n - j;
        for (let len = lim; len >= 3; len--) {
          const rank = ranks.get(norm.slice(j, j + len));
          if (rank !== undefined) {
            const lr = Math.log10(rank);
            if (lr < bestLog10Rank) {
              bestLog10Rank = lr;
            }
            found = len;
            break;
          }
        }
        if (found > 0) {
          f1Covered += found;
          j += found;
        } else {
          f1UncovStr += raw[j];
          j += 1;
        }
      }
    } else {
      f1UncovStr = raw;
    }

    const dictCharCoverage = f1Covered / n;
    let uncoveredBruteforceBits = 0.0;
    if (f1UncovStr.length > 0) {
      const poolUncov = charPoolSize(f1UncovStr);
      uncoveredBruteforceBits = poolUncov > 0 ? f1UncovStr.length * Math.log2(poolUncov) : 0.0;
    }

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

  function computeIndicNameLikeness(raw, indicTrigrams) {
    if (!raw) {
      return { indicTrigramLlr: 0.0, longestAlphaRunLen: 0 };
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
      return { indicTrigramLlr: 0.0, longestAlphaRunLen: rlen };
    }

    const llrMap =
      indicTrigrams && indicTrigrams.llr instanceof Map ? indicTrigrams.llr : new Map();
    const defaultLlr =
      indicTrigrams && typeof indicTrigrams.defaultLlr === "number"
        ? indicTrigrams.defaultLlr
        : 0.0;
    const padded = `^${bestRun}$`;
    const count = padded.length - 2;
    let total = 0.0;
    for (let idx = 0; idx < count; idx++) {
      const tri = padded.slice(idx, idx + 3);
      total += llrMap.has(tri) ? llrMap.get(tri) : defaultLlr;
    }
    return { indicTrigramLlr: total / count, longestAlphaRunLen: rlen };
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
      return new Array(30).fill(0);
    }

    let nLower = 0;
    let nUpper = 0;
    let nDigit = 0;
    const distinctChars = new Set();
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

    const norm = normaliseLeet(raw);
    const indicMatch = matchLexicon(norm, indicSet, indicMax);
    const hasIndicToken = indicMatch.longest > 0 ? 1 : 0;
    const indicCoverage = indicMatch.covered / n;

    const commonMatch = matchLexicon(norm, commonSet, commonMax);
    const hasCommonToken = commonMatch.longest > 0 ? 1 : 0;
    const commonCoverage = commonMatch.covered / n;

    const dictEst = computeDictAndEstimator(raw, norm, lowerRaw, resolvedDict);
    const nameLike = computeIndicNameLikeness(raw, resolvedTrig);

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
      nameLike.indicTrigramLlr,
      nameLike.longestAlphaRunLen,
    ];

    const out = new Array(30);
    for (let i = 0; i < 30; i++) {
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
