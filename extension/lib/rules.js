/**
 * Deterministic rule evaluator consuming shared/rules.json + shared/lexicon.json (downgrade-only, min token len 4).
 * Owner: Member 4 | Inputs: password string, rules, lexicon | Outputs: { ruleCap, ruleReasons }
 * Docs: docs/08-contracts.md (Section 4), docs/06-decisions.md (D10)
 */
/* CrackCheck deterministic, downgrade-only rules. */
(function (root) {
  "use strict";
  const TIERS = ["Weak", "Moderate", "Strong", "Very Strong"];
  const LEET = {"@":"a","4":"a","0":"o","1":"i","3":"e","$":"s","5":"s","7":"t"};
  function normalize(value) {
    return String(value || "").toLowerCase().replace(/[@4013$57]/g, ch => LEET[ch] || ch);
  }
  function tierIndex(tier) {
    const i = TIERS.indexOf(tier);
    return i < 0 ? 0 : i;
  }
  function tokenize(value) {
    return normalize(value).match(/[a-z0-9]+/g) || [];
  }
  function hasYear(value) {
    return /(?:19\d{2}|20\d{2})/.test(value);
  }
  function keyboardWalk(value) {
    const rows = ["1234567890","qwertyuiop","asdfghjkl","zxcvbnm"];
    const s = value.toLowerCase();
    for (const row of rows) {
      for (let i = 0; i <= row.length - 4; i++) {
        const part = row.slice(i, i + 4);
        if (s.includes(part) || s.includes([...part].reverse().join(""))) return true;
      }
    }
    return false;
  }
  function evaluate(password, rulesJson, lexiconJson) {
    const rules = rulesJson && Array.isArray(rulesJson.rules) ? rulesJson.rules : [];
    const normalized = normalize(password);
    const tokens = tokenize(password);
    let ruleCap = "Very Strong";
    const ruleReasons = [];
    for (const rule of rules) {
      if (!rule || rule.enabled === false) continue;
      const minLen = Math.max(4, Number(rule.min_token_length) || 4);
      const type = String(rule.pattern_type || "");
      let matched = false;
      if (type === "lexicon_plus_year") {
        const allTokens = [];
        const cats = lexiconJson && lexiconJson.categories || {};
        Object.values(cats).forEach(a => Array.isArray(a) && allTokens.push(...a));
        const known = new Set(allTokens.map(normalize).filter(t => t.length >= minLen));
        matched = tokens.some(t => t.length >= minLen && known.has(t)) && hasYear(normalized);
      } else if (type === "keyboard_walk") {
        matched = keyboardWalk(normalized);
      } else if (type === "repeat_sequence") {
        matched = /(.)\1{2,}/.test(normalized);
      } else if (type === "word_plus_suffix") {
        matched = /^[a-z]{4,}[^a-z]+$/.test(normalized);
      } else if (type === "common_token") {
        const common = new Set((lexiconJson && lexiconJson.common_tokens || []).map(normalize));
        matched = tokens.some(t => t.length >= minLen && common.has(t));
      }
      if (matched) {
        const cap = TIERS.includes(rule.max_tier) ? rule.max_tier : "Weak";
        if (tierIndex(cap) < tierIndex(ruleCap)) ruleCap = cap;
        ruleReasons.push({
          source: "rule",
          text: rule.description || ("Matched deterministic rule " + (rule.id || type || "unknown") + ".")
        });
      }
    }
    return { ruleCap, ruleReasons };
  }
  const api = { evaluate };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CrackRules = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
