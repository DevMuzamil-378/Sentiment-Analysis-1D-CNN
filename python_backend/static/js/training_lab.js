/**
 * Frontend-only controller for the Interactive Sentiment Training Lab.
 * All validation, deduplication, approval, CSV syncing, and retraining run in Python.
 */
(function () {
  "use strict";

  var form = document.getElementById("lab-add-form");
  var approveBtn = document.getElementById("btn-approve-all");
  var retrainBtn = document.getElementById("btn-start-retrain");
  var feedback = document.getElementById("lab-feedback");

  function notify(msg, kind) {
    if (!feedback) return;
    feedback.className = "alert " + (kind === "error" ? "alert-error" : kind === "success" ? "alert-success" : "alert-info");
    feedback.textContent = msg;
    feedback.style.display = "block";
  }

  if (form) {
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var text = document.getElementById("lab-text").value;
      var checked = document.querySelector('input[name="lab_sentiment"]:checked');
      var sentiment = checked ? checked.value : "";

      fetch("/api/lab/examples", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text, sentiment: sentiment })
      })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.ok) {
          notify("Added example to pending review table.", "success");
          window.location.reload();
        } else {
          notify(d.error || "Validation failed.", "error");
        }
      })
      .catch(function () { notify("Failed to communicate with Python backend.", "error"); });
    });
  }

  document.querySelectorAll("[data-delete-example]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var id = btn.getAttribute("data-delete-example");
      fetch("/api/lab/examples/" + id, { method: "DELETE" })
        .then(function (r) { return r.json(); })
        .then(function (d) {
          if (d.ok) window.location.reload();
          else notify(d.error || "Could not delete example.", "error");
        });
    });
  });

  if (approveBtn) {
    approveBtn.addEventListener("click", function () {
      fetch("/api/lab/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({})
      })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.ok) {
          notify(d.message || "Approved pending examples.", "success");
          window.location.reload();
        } else {
          notify(d.error || "Approval failed.", "error");
        }
      });
    });
  }

  if (retrainBtn) {
    retrainBtn.addEventListener("click", function () {
      retrainBtn.disabled = true;
      fetch("/api/training/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ epochs: 12, batch_size: 32, learning_rate: 0.005, include_supplemental: true })
      })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.ok) {
          notify("Retraining started with approved supplemental examples! Redirecting to Live Training Monitor...", "success");
          setTimeout(function () { window.location.href = "/training-monitor"; }, 900);
        } else {
          notify(d.error || d.message || "Could not start retraining.", "error");
          retrainBtn.disabled = false;
        }
      });
    });
  }
})();
