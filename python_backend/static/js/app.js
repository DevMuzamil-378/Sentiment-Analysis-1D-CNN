/**
 * Frontend-only UI interactions and SVG chart renderer.
 * Zero AI/ML or prediction logic exists in JavaScript — all data comes
 * strictly from Python Flask endpoints.
 */
(function () {
  "use strict";

  // Helper to populate the single-comment textarea when clicking a demo button
  document.querySelectorAll("[data-demo-text]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var box = document.getElementById("comment-input");
      if (box) {
        box.value = btn.getAttribute("data-demo-text") || "";
        box.focus();
      }
    });
  });

  // Reusable lightweight SVG line-chart renderer (works offline without CDN)
  window.renderMetricLineChart = function (containerId, seriesList, yLabel, yMin, yMax) {
    var el = document.getElementById(containerId);
    if (!el) return;
    var W = 520, H = 220, padL = 46, padR = 16, padT = 18, padB = 32;
    var maxLen = 0;
    seriesList.forEach(function (s) { if (s.values.length > maxLen) maxLen = s.values.length; });

    if (maxLen === 0) {
      el.innerHTML = '<div style="padding:48px 12px;text-align:center;color:#64748b;font-size:0.9rem;">No epoch metrics recorded yet. Start a training run to stream live callback metrics from Python.</div>';
      return;
    }

    var allVals = [];
    seriesList.forEach(function (s) { s.values.forEach(function (v) { allVals.push(v); }); });
    var minV = (yMin !== null && yMin !== undefined) ? yMin : Math.min.apply(null, allVals);
    var maxV = (yMax !== null && yMax !== undefined) ? yMax : Math.max.apply(null, allVals);
    if (maxV - minV < 1e-6) { maxV = minV + 1; }

    var xScale = function (i) {
      if (maxLen === 1) return padL + (W - padL - padR) / 2;
      return padL + (i / (maxLen - 1)) * (W - padL - padR);
    };
    var yScale = function (v) {
      return padT + (1 - (v - minV) / (maxV - minV)) * (H - padT - padB);
    };

    var svg = ['<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;height:auto;display:block;">'];
    // Gridlines
    for (var g = 0; g <= 4; g++) {
      var val = minV + (g / 4) * (maxV - minV);
      var yy = yScale(val);
      svg.push('<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yy.toFixed(1) + '" stroke="#e2e8f0" stroke-dasharray="3,3"/>');
      svg.push('<text x="' + (padL - 6) + '" y="' + (yy + 4).toFixed(1) + '" text-anchor="end" font-size="10" fill="#64748b">' + val.toFixed(2) + '</text>');
    }
    // X-axis epoch ticks
    for (var e = 0; e < maxLen; e++) {
      var xx = xScale(e);
      svg.push('<text x="' + xx.toFixed(1) + '" y="' + (H - 10) + '" text-anchor="middle" font-size="10" fill="#64748b">E' + (e + 1) + '</text>');
    }
    // Series paths
    seriesList.forEach(function (s) {
      var pts = s.values.map(function (v, i) { return xScale(i).toFixed(1) + ',' + yScale(v).toFixed(1); }).join(' ');
      svg.push('<polyline fill="none" stroke="' + s.color + '" stroke-width="2.4" points="' + pts + '"/>');
      s.values.forEach(function (v, i) {
        svg.push('<circle cx="' + xScale(i).toFixed(1) + '" cy="' + yScale(v).toFixed(1) + '" r="3.5" fill="' + s.color + '"/>');
      });
    });
    svg.push('</svg>');

    var legend = '<div style="display:flex;gap:14px;justify-content:center;font-size:0.8rem;margin-top:4px;color:#334155;">' +
      seriesList.map(function (s) {
        return '<span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:' + s.color + ';margin-right:5px;"></span>' + s.name + '</span>';
      }).join('') + '</div>';

    el.innerHTML = svg.join('') + legend;
  };
})();
