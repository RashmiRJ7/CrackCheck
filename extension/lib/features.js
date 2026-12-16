/**
 * Deterministic JS feature extractor mirroring ml/features.py with Math.fround() parity.
 * Uses only shared/lexicon.json (70% split); zero network, storage, or password logging.
 * Owner: Member 2 | Docs: docs/08-contracts.md (Sections 2.1-2.5, 5.3)
 */
(function (root) {
  "use strict";

  const MAX_LEN = 128;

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

  function toF32(value) {
    if (value === 0) {
      return 0;
    }
    return Math.fround(value);
  }

  function extract(pw, lexicon) {
    const lex = lexicon && typeof lexicon === "object" ? lexicon : {};
    const indicSet = lex.indic instanceof Set ? lex.indic : new Set();
    const commonSet = lex.common instanceof Set ? lex.common : new Set();
    const indicMax = typeof lex.indicMax === "number" ? lex.indicMax : undefined;
    const commonMax = typeof lex.commonMax === "number" ? lex.commonMax : undefined;

    const raw = sanitizeAndCap(pw);
    const n = raw.length;
    if (n === 0) {
      return new Array(24).fill(0);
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
    ];

    const out = new Array(24);
    for (let i = 0; i < 24; i++) {
      out[i] = toF32(rawValues[i]);
    }
    return out;
  }

  const CrackFeatures = {
    MAX_LEN,
    LEET_MAP,
    KEYBOARD_ROWS,
    FEATURE_NAMES,
    FEATURE_GROUPS,
    sanitizeAndCap,
    normaliseLeet,
    prepareLexicon,
    matchLexicon,
    extract,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = CrackFeatures;
  } else {
    root.CrackFeatures = CrackFeatures;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
