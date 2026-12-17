/**
 * Extension popup logic: displays extension status and privacy guarantees (never stores or logs passwords).
 * Owner: Member 4 | Inputs: popup DOM events | Outputs: popup status UI
 * Docs: docs/03-architecture.md (On-device extension), docs/06-decisions.md (D8)
 */

(() => {
  "use strict";
  const status = document.getElementById("status");
  if (!status) return;
  status.textContent = "CrackCheck is ready. Visit a signup or password-reset form to test it.";
})();
