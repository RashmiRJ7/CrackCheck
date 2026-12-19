/**
 * Deterministic rule evaluator consuming shared/rules.json + shared/lexicon.json.
 * Strictly downgrade-only (Amendment A4 / D10, min whole-token length 4, D4 guardrails).
 * Owner: Member 4 | Inputs: password, rulesJson, lexiconJson, features
 * Outputs: { ruleCapIndex, ruleCap, ruleReasons }
 * Docs: docs/08-contracts.md (Sections 1, 4), docs/06-decisions.md (D10, A4)
 */
(function (root) {
  "use strict";

  const TIERS = ["Weak", "Moderate", "Strong", "Very Strong"];
  const MAX_LEN = 128;
  const LEET_MAP = {
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "i",
    "3": "e",
    "$": "s",
    "5": "s",
    "7": "t",
  };

  let CrackFeaturesRef = root.CrackFeatures || null;
  if (!CrackFeaturesRef && typeof require === "function") {
    try {
      CrackFeaturesRef = require("./features.js");
    } catch (_err) {
      CrackFeaturesRef = null;
    }
  }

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

  function sanitizeAndCap(pw) {
    const str = String(pw == null ? "" : pw);
    const pts = Array.from(str);
    const lim = pts.length < MAX_LEN ? pts.length : MAX_LEN;
    let out = "";
    for (let i = 0; i < lim; i++) {
      const code = pts[i].codePointAt(0);
      out += code >= 0x20 && code <= 0x7e ? pts[i] : "?";
    }
    return out;
  }

  function toAsciiLower(raw) {
    let out = "";
    for (let i = 0; i < raw.length; i++) {
      const code = raw.charCodeAt(i);
      out += isAsciiUpperCode(code) ? String.fromCharCode(code + 32) : raw[i];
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

  function normLeetSingleDigits(raw) {
    const lowered = toAsciiLower(raw);
    const n = lowered.length;
    let out = "";
    let i = 0;
    while (i < n) {
      if (isAsciiDigitCode(lowered.charCodeAt(i))) {
        let j = i + 1;
        while (j < n && isAsciiDigitCode(lowered.charCodeAt(j))) {
          j += 1;
        }
        if (j - i >= 2) {
          out += lowered.slice(i, j);
        } else {
          const ch = lowered[i];
          out += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
        }
        i = j;
      } else {
        const ch = lowered[i];
        out += Object.prototype.hasOwnProperty.call(LEET_MAP, ch) ? LEET_MAP[ch] : ch;
        i += 1;
      }
    }
    return out;
  }

  function stripEdgeSymbols(seg) {
    let s = seg;
    while (s.length > 0 && (s[0] === "@" || s[0] === "$")) {
      s = s.slice(1);
    }
    while (s.length > 0 && (s[s.length - 1] === "@" || s[s.length - 1] === "$")) {
      s = s.slice(0, s.length - 1);
    }
    return s;
  }

  function computeTokenStats(raw, minLen, lexSets) {
    const tokens = new Set();
    let alphaSegments = 0;
    let exactKnown = false;
    // Split on lower@Upper / lower$Upper word boundaries (e.g. 'Godavari@AmberSky38'),
    // then on non-word delimiters AND around >=2-digit numeric runs.
    const splitRaw = raw.replace(/([a-z])[@$]([A-Z])/g, "$1 $2");
    const rough = splitRaw.split(/[^A-Za-z0-9@$]+/);
    for (let i = 0; i < rough.length; i++) {
      const chunk = rough[i];
      if (!chunk) continue;
      const subParts = chunk.split(/[0-9]{2,}/);
      for (let j = 0; j < subParts.length; j++) {
        const seg = subParts[j];
        if (!seg) continue;
        const lowerAlphaRuns = toAsciiLower(seg).match(/[a-z]+/g) || [];
        let segHasWord = false;
        for (let r = 0; r < lowerAlphaRuns.length; r++) {
          const run = lowerAlphaRuns[r];
          if (run.length >= 3) segHasWord = true;
          if (run.length >= minLen && lexSets && lexSets.union.has(run)) {
            exactKnown = true;
          }
        }
        const candidates = [seg];
        const trimmed = stripEdgeSymbols(seg);
        if (trimmed && trimmed !== seg) {
          candidates.push(trimmed);
        }
        for (let k = 0; k < candidates.length; k++) {
          const normed = normLeetSingleDigits(candidates[k]);
          const alphaRuns = normed.match(/[a-z]+/g) || [];
          for (let r = 0; r < alphaRuns.length; r++) {
            if (alphaRuns[r].length >= 3) segHasWord = true;
            if (alphaRuns[r].length >= minLen) {
              tokens.add(alphaRuns[r]);
            }
          }
        }
        if (segHasWord) {
          alphaSegments += 1;
        }
      }
    }
    return { tokens, alphaSegments, exactKnown };
  }

  function extractWholeTokens(raw, minLen) {
    return computeTokenStats(raw, minLen, null).tokens;
  }

  function isMultiwordPassphrase(raw) {
    const seps = [" ", "-", "_", ".", "/"];
    let hasSep = false;
    for (let i = 0; i < seps.length; i++) {
      if (raw.indexOf(seps[i]) !== -1) {
        hasSep = true;
        break;
      }
    }
    if (!hasSep) return false;
    const parts = raw.replace(/[-_./]/g, " ").split(" ").filter(Boolean);
    if (parts.length < 3) return false;
    let alphaWords = 0;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      if (p.length >= 3) {
        let allAlpha = true;
        for (let c = 0; c < p.length; c++) {
          if (!isAsciiLetterCode(p.charCodeAt(c))) {
            allAlpha = false;
            break;
          }
        }
        if (allAlpha) alphaWords += 1;
      }
    }
    return alphaWords >= 3;
  }

  function buildLexiconSets(lexiconJson) {
    const indic = new Set();
    const common = new Set();
    const cats = (lexiconJson && lexiconJson.categories) || {};
    Object.keys(cats).forEach(function (key) {
      const arr = cats[key];
      if (!Array.isArray(arr)) return;
      for (let i = 0; i < arr.length; i++) {
        const tok = normaliseLeet(sanitizeAndCap(arr[i]));
        if (tok.length >= 4) {
          indic.add(tok);
        }
      }
    });
    const comArr = (lexiconJson && lexiconJson.common_tokens) || [];
    for (let i = 0; i < comArr.length; i++) {
      const tok = normaliseLeet(sanitizeAndCap(comArr[i]));
      if (tok.length >= 4) {
        common.add(tok);
      }
    }
    const union = new Set(indic);
    common.forEach(function (t) {
      union.add(t);
    });
    return { indic, common, union };
  }

  function buildFeatureMap(raw, featuresVector, lexiconJson) {
    let vec = Array.isArray(featuresVector) ? featuresVector : null;
    if (!vec && CrackFeaturesRef && typeof CrackFeaturesRef.extract === "function") {
      const lex = CrackFeaturesRef.prepareLexicon(lexiconJson || {});
      vec = CrackFeaturesRef.extract(raw, lex, {}, {});
    }
    const map = {};
    const names = (CrackFeaturesRef && CrackFeaturesRef.FEATURE_NAMES) || [];
    if (vec && names.length === vec.length) {
      for (let i = 0; i < names.length; i++) {
        map[names[i]] = Math.fround(vec[i]);
      }
    }
    map.is_multiword_passphrase = Math.fround(isMultiwordPassphrase(raw) ? 1.0 : 0.0);
    return map;
  }

  function evalSingleCondition(featVal, cond) {
    if (typeof featVal !== "number" || !Number.isFinite(featVal)) {
      return false;
    }
    const fv = Math.fround(featVal);
    const op = String(cond.op || "==");
    if (op === "between") {
      const lo = Math.fround(cond.min);
      const hi = Math.fround(cond.max);
      return fv >= lo && fv <= hi;
    }
    const tv = Math.fround(cond.value);
    if (op === "==") return fv === tv;
    if (op === "!=") return fv !== tv;
    if (op === "<") return fv < tv;
    if (op === "<=") return fv <= tv;
    if (op === ">") return fv > tv;
    if (op === ">=") return fv >= tv;
    return false;
  }

  function checkConditions(condObj, featMap) {
    if (!condObj || typeof condObj !== "object") {
      return true;
    }
    const keys = Object.keys(condObj);
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i];
      const spec = condObj[key];
      if (key === "any_of") {
        if (!Array.isArray(spec) || spec.length === 0) return false;
        let anyOk = false;
        for (let j = 0; j < spec.length; j++) {
          if (checkConditions(spec[j], featMap)) {
            anyOk = true;
            break;
          }
        }
        if (!anyOk) return false;
      } else if (key === "all_of") {
        if (!Array.isArray(spec)) return false;
        for (let j = 0; j < spec.length; j++) {
          if (!checkConditions(spec[j], featMap)) {
            return false;
          }
        }
      } else {
        if (!evalSingleCondition(featMap[key], spec)) {
          return false;
        }
      }
    }
    return true;
  }

  function resolveCapIndex(rule) {
    if (Number.isInteger(rule.max_tier_id) && rule.max_tier_id >= 0 && rule.max_tier_id <= 3) {
      return rule.max_tier_id;
    }
    const idx = TIERS.indexOf(rule.max_tier);
    return idx >= 0 ? idx : 0;
  }

  function hasAnyWholeToken(tokensSet, dictSet, minLen) {
    let hit = false;
    tokensSet.forEach(function (t) {
      if (!hit && t.length >= minLen && dictSet.has(t)) {
        hit = true;
      }
    });
    return hit;
  }

  function computeTrailingRandomLen(raw, hasDobPattern, trailingDigitLen) {
    const n = raw.length;
    if (n === 0) return 0;
    let end = n;
    if (hasDobPattern === 1.0) {
      while (
        end > 0 &&
        (isAsciiDigitCode(raw.charCodeAt(end - 1)) ||
          raw[end - 1] === "-" ||
          raw[end - 1] === "/" ||
          raw[end - 1] === ".")
      ) {
        end -= 1;
      }
    } else if (trailingDigitLen > 0) {
      end = Math.max(0, n - trailingDigitLen);
    } else if (
      n >= 3 &&
      !isAsciiLetterCode(raw.charCodeAt(n - 1)) &&
      !isAsciiDigitCode(raw.charCodeAt(n - 1)) &&
      isAsciiDigitCode(raw.charCodeAt(n - 2))
    ) {
      let dStart = n - 1;
      while (dStart > 0 && isAsciiDigitCode(raw.charCodeAt(dStart - 1))) {
        dStart -= 1;
      }
      if (n - 1 - dStart >= 2) {
        end = dStart;
      }
    }
    if (end === 0) return 0;
    const normClean = normLeetSingleDigits(raw.slice(0, end));
    let stemEnd = 0;
    while (stemEnd < normClean.length && isAsciiLowerCode(normClean.charCodeAt(stemEnd))) {
      stemEnd += 1;
    }
    let sepEnd = stemEnd;
    if (
      end < n &&
      sepEnd < end &&
      !isAsciiLetterCode(raw.charCodeAt(sepEnd)) &&
      !isAsciiDigitCode(raw.charCodeAt(sepEnd))
    ) {
      sepEnd += 1;
    }
    if (stemEnd > 0 && end < n && (raw[stemEnd - 1] === "@" || raw[stemEnd - 1] === "$")) {
      if (stemEnd > sepEnd) sepEnd = stemEnd;
    }
    const rem = end - sepEnd;
    return rem > 0 ? rem : 0;
  }

  function evaluate(password, rulesJson, lexiconJson, featuresVector, preparedLexSets) {
    const rules = rulesJson && Array.isArray(rulesJson.rules) ? rulesJson.rules : [];
    const raw = sanitizeAndCap(password);
    const featMap = buildFeatureMap(raw, featuresVector, lexiconJson);
    const lexSets = preparedLexSets || buildLexiconSets(lexiconJson);

    const stats4 = computeTokenStats(raw, 4, lexSets);
    const wholeIndic = hasAnyWholeToken(stats4.tokens, lexSets.indic, 4);
    const wholeCommon = hasAnyWholeToken(stats4.tokens, lexSets.common, 4);
    featMap.alpha_segment_count = Math.fround(stats4.alphaSegments);
    featMap.exact_known_token = Math.fround(stats4.exactKnown ? 1.0 : 0.0);
    featMap.whole_indic_token = Math.fround(wholeIndic ? 1.0 : 0.0);
    featMap.whole_common_token = Math.fround(wholeCommon ? 1.0 : 0.0);
    featMap.trailing_random_len = Math.fround(
      computeTrailingRandomLen(
        raw,
        featMap.has_dob_pattern || 0.0,
        Math.trunc(featMap.trailing_digit_len || 0.0)
      )
    );

    let ruleCapIndex = 3;
    const ruleReasons = [];
    const tokenCache = { 4: stats4.tokens };

    for (let i = 0; i < rules.length; i++) {
      const rule = rules[i];
      if (!rule || rule.enabled === false) continue;

      const minLen = Math.max(4, Number(rule.min_token_length) || 4);
      if (!tokenCache[minLen]) {
        tokenCache[minLen] = extractWholeTokens(raw, minLen);
      }
      const wholeTokens = tokenCache[minLen];
      const type = String(rule.pattern_type || "");
      const allowPhonetic = Boolean(rule.allow_phonetic_fallback);
      const phoneticOk =
        allowPhonetic &&
        featMap.alpha_segment_count === Math.fround(1.0) &&
        featMap.is_multiword_passphrase === Math.fround(0.0) &&
        featMap.indic_trigram_max_window_llr >= Math.fround(0.6) &&
        featMap.pronounceability_cv_ratio >= Math.fround(0.5);

      let patternMatched = false;
      if (type === "lexicon_plus_year") {
        patternMatched =
          (hasAnyWholeToken(wholeTokens, lexSets.union, minLen) || phoneticOk) &&
          (featMap.has_year_anywhere === Math.fround(1.0) || /(?:19\d{2}|20\d{2})/.test(raw));
      } else if (type === "lexicon_plus_suffix") {
        patternMatched =
          (hasAnyWholeToken(wholeTokens, lexSets.union, minLen) || phoneticOk) &&
          featMap.norm_word_plus_suffix === Math.fround(1.0);
      } else if (type === "pure_alpha_cap") {
        patternMatched = featMap.is_alpha_only === Math.fround(1.0);
      } else if (type === "dob_pattern") {
        patternMatched = featMap.has_dob_pattern === Math.fround(1.0);
      } else if (type === "repeated_chunk") {
        patternMatched =
          featMap.max_chunk_repeat >= Math.fround(4.0) ||
          featMap.max_repeat_run >= Math.fround(3.0) ||
          (featMap.trailing_digit_len >= Math.fround(3.0) && featMap.digit_unique_ratio <= Math.fround(0.5)) ||
          featMap.longest_sequence_run >= Math.fround(4.0);
      } else if (type === "keyboard_walk") {
        patternMatched = featMap.longest_keyboard_walk >= Math.fround(4.0);
      } else if (type === "repeat_sequence") {
        patternMatched =
          featMap.max_repeat_run >= Math.fround(4.0) ||
          featMap.longest_sequence_run >= Math.fround(4.0);
      } else if (type === "word_plus_suffix") {
        patternMatched =
          featMap.norm_word_plus_suffix === Math.fround(1.0) ||
          featMap.word_plus_suffix === Math.fround(1.0);
      } else if (type === "common_token") {
        patternMatched = hasAnyWholeToken(wholeTokens, lexSets.common, minLen);
      } else if (type === "feature_regex_cap") {
        if (typeof rule.regex === "string" && rule.regex.length > 0) {
          const re = new RegExp("^(?:" + rule.regex + ")$");
          patternMatched = re.test(raw);
        } else {
          patternMatched = true;
        }
      }

      if (patternMatched && checkConditions(rule.conditions, featMap)) {
        const capIdx = resolveCapIndex(rule);
        if (capIdx < ruleCapIndex) {
          ruleCapIndex = capIdx;
        }
        ruleReasons.push({
          source: "rule",
          text:
            rule.description ||
            "Matched deterministic rule " + (rule.id || type || "unknown") + ".",
        });
      }
    }

    return {
      ruleCapIndex: ruleCapIndex,
      ruleCap: TIERS[ruleCapIndex],
      ruleReasons: ruleReasons,
    };
  }

  const api = {
    TIERS,
    prepareLexiconSets: buildLexiconSets,
    evaluate,
    extractWholeTokens,
    isMultiwordPassphrase,
  };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.CrackRules = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
