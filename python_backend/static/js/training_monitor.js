/**
 * Frontend polling controller for the Live Model Training Dashboard.
 * Displays ONLY real metrics emitted by Python training callbacks via
 * GET /api/training/status and triggers real training via POST /api/training/start.
 */
(function () {
  "use strict";

  var startBtn = document.getElementById("btn-start-training");
  var cancelBtn = document.getElementById("btn-cancel-training");
  var msgBox = document.getElementById("training-feedback");
  var pollTimer = null;

  function showMessage(text, type) {
    if (!msgBox) return;
    msgBox.className = "alert " + (type === "error" ? "alert-error" : type === "success" ? "alert-success" : "alert-info");
    msgBox.textContent = text;
    msgBox.style.display = "block";
  }

  function renderStatus(data) {
    var st = data.status || {};
    var statusBadge = document.getElementById("live-status-badge");
    if (statusBadge) {
      statusBadge.textContent = (st.status || "idle").toUpperCase();
      statusBadge.className = "badge " + (
        st.status === "running" ? "badge-running" :
        st.status === "completed" ? "badge-positive" :
        st.status === "failed" ? "badge-negative" : "badge-archived"
      );
    }

    var setText = function (id, val) {
      var el = document.getElementById(id);
      if (el) el.textContent = val;
    };

    setText("live-epoch", (st.current_epoch || 0) + " / " + (st.total_epochs || 0));
    setText("live-batch", (st.current_batch || 0) + " / " + (st.total_batches || 0));
    setText("live-train-acc", st.train_accuracy != null ? (st.train_accuracy * 100).toFixed(2) + "%" : "—");
    setText("live-val-acc", st.val_accuracy != null ? (st.val_accuracy * 100).toFixed(2) + "%" : "—");
    setText("live-train-loss", st.train_loss != null ? Number(st.train_loss).toFixed(4) : "—");
    setText("live-val-loss", st.val_loss != null ? Number(st.val_loss).toFixed(4) : "—");
    setText("live-best-val", st.best_val_accuracy != null ? (st.best_val_accuracy * 100).toFixed(2) + "%" : "—");
    setText("live-elapsed", (st.elapsed_seconds || 0) + "s");
    setText("live-checkpoint", st.checkpoint_saved ? "Saved" : "Pending");
    setText("live-message", st.message || "");

    var bar = document.getElementById("live-progress-bar");
    if (bar) bar.style.width = Math.min(100, Math.max(0, st.progress_pct || 0)) + "%";
    setText("live-progress-pct", (st.progress_pct || 0) + "%");

    var history = st.epochs_history || [];
    var tbody = document.getElementById("epoch-metrics-body");
    if (tbody) {
      if (history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#64748b;">No epochs completed yet.</td></tr>';
      } else {
        tbody.innerHTML = history.map(function (r) {
          return '<tr>' +
            '<td><strong>' + r.epoch + '</strong></td>' +
            '<td>' + (r.train_accuracy * 100).toFixed(2) + '%</td>' +
            '<td>' + (r.val_accuracy * 100).toFixed(2) + '%</td>' +
            '<td>' + Number(r.train_loss).toFixed(4) + '</td>' +
            '<td>' + Number(r.val_loss).toFixed(4) + '</td>' +
            '<td>' + r.elapsed_seconds + 's</td>' +
            '</tr>';
        }).join('');
      }
    }

    if (window.renderMetricLineChart) {
      window.renderMetricLineChart("live-acc-chart", [
        { name: "Training Accuracy (%)", color: "#1d4ed8", values: history.map(function (r) { return r.train_accuracy * 100; }) },
        { name: "Validation Accuracy (%)", color: "#15803d", values: history.map(function (r) { return r.val_accuracy * 100; }) }
      ], "Accuracy (%)", 0, 100);

      window.renderMetricLineChart("live-loss-chart", [
        { name: "Training Loss", color: "#b91c1c", values: history.map(function (r) { return r.train_loss; }) },
        { name: "Validation Loss", color: "#d97706", values: history.map(function (r) { return r.val_loss; }) }
      ], "Loss", 0, null);
    }

    var isRunning = (st.status === "running" || st.status === "queued");
    if (startBtn) startBtn.disabled = isRunning;
    if (cancelBtn) cancelBtn.disabled = !isRunning;

    if (!isRunning && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function pollStatus() {
    fetch("/api/training/status")
      .then(function (r) { return r.json(); })
      .then(renderStatus)
      .catch(function () {});
  }

  function ensurePolling() {
    if (!pollTimer) {
      pollTimer = setInterval(pollStatus, 1000);
    }
  }

  if (startBtn) {
    startBtn.addEventListener("click", function () {
      var epochs = parseInt(document.getElementById("cfg-epochs").value, 10) || 12;
      var batchSize = parseInt(document.getElementById("cfg-batch").value, 10) || 32;
      var lr = parseFloat(document.getElementById("cfg-lr").value) || 0.005;
      var includeSup = document.getElementById("cfg-supplemental").checked;

      startBtn.disabled = true;
      showMessage("Starting real Python 1D CNN training run...", "info");

      fetch("/api/training/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          epochs: epochs,
          batch_size: batchSize,
          learning_rate: lr,
          include_supplemental: includeSup
        })
      })
      .then(function (r) { return r.json().then(function (d) { return { status: r.status, data: d }; }); })
      .then(function (res) {
        if (res.data.ok) {
          showMessage(res.data.message, "success");
          pollStatus();
          ensurePolling();
        } else {
          showMessage(res.data.error || res.data.message || "Could not start training.", "error");
          startBtn.disabled = false;
        }
      })
      .catch(function () {
        showMessage("Network error while contacting Python backend.", "error");
        startBtn.disabled = false;
      });
    });
  }

  if (cancelBtn) {
    cancelBtn.addEventListener("click", function () {
      fetch("/api/training/cancel", { method: "POST" })
        .then(function (r) { return r.json(); })
        .then(function (d) { showMessage(d.message || "Cancel requested.", "info"); pollStatus(); });
    });
  }

  // Initial load
  pollStatus();
})();
