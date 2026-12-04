// LIBERO results are transcribed from closure-paper/tables/main.tex.
const liberoResults = {
"OpenVLA-OFT": [
[
"Dense OFT",
98.2,
98.4,
96.8,
94.4,
96.95,
100.0,
49.16,
1.0
],
[
"CLOSURE K64",
98.0,
95.4,
97.0,
95.0,
96.35,
99.38,
25.75,
1.91
],
[
"VLA-ACL k64",
98.8,
96.6,
95.8,
93.8,
96.25,
99.28,
27.6,
1.78
],
[
"VLA-Pruner",
98.0,
98.8,
96.0,
92.4,
96.3,
99.33,
42.05,
1.17
],
[
"FastV K64",
97.8,
91.6,
94.8,
78.8,
90.75,
93.6,
33.01,
1.48
],
[
"DivPrune K64",
94.2,
48.8,
86.8,
57.4,
71.8,
74.06,
35.39,
1.38
],
[
"SpecPrune-VLA K64",
97.8,
93.0,
94.8,
76.6,
90.55,
93.4,
57.61,
0.85
],
[
"VLA-ADP K64*",
97.4,
96.2,
93.0,
70.4,
89.25,
92.06,
48.95,
1.0
]
],
"π₀": [
[
"Dense",
98.0,
97.4,
94.8,
82.2,
93.1,
100.0,
359.35,
1.0
],
[
"CLOSURE K64",
96.4,
98.6,
87.2,
77.4,
89.9,
96.56,
193.2,
1.86,
1.4
],
[
"FastV K64",
33.6,
78.4,
54.2,
24.0,
47.55,
51.07,
239.83,
1.5
],
[
"DivPrune K64",
55.0,
80.4,
65.2,
32.0,
58.15,
62.46,
236.76,
1.52
],
[
"SpecPrune-VLA K64",
58.8,
79.8,
60.8,
25.8,
56.3,
60.47,
256.52,
1.4
],
[
"VLA-ADP K64*",
79.2,
62.8,
60.6,
24.2,
56.7,
60.9,
317.74,
1.14
],
[
"VLA-Pruner K64",
75.0,
92.6,
73.0,
41.8,
70.6,
75.83,
249.95,
1.44
],
[
"CLOSURE K128",
97.2,
98.0,
93.4,
79.2,
91.95,
98.76,
205.3,
1.75,
1.32
],
[
"FastV K128",
70.8,
96.4,
76.0,
38.0,
70.3,
75.51,
253.82,
1.42
],
[
"DivPrune K128",
79.2,
90.2,
77.0,
42.2,
72.15,
77.5,
254.25,
1.42
],
[
"SpecPrune-VLA K128",
78.0,
95.0,
78.4,
34.8,
71.55,
76.85,
268.1,
1.34
],
[
"VLA-ADP K128*",
92.0,
94.2,
73.0,
53.0,
78.05,
83.83,
319.56,
1.13
]
],
"π₀.₅": [
[
"Dense",
98.2,
98.8,
97.8,
92.2,
96.75,
100.0,
420.05,
1.0
],
[
"CLOSURE K64",
98.8,
98.8,
97.4,
90.2,
96.3,
99.53,
253.03,
1.66,
1.39
],
[
"FastV K64",
56.6,
73.2,
65.2,
24.8,
54.95,
56.8,
294.27,
1.43
],
[
"DivPrune K64",
94.2,
97.0,
96.2,
85.2,
93.15,
96.28,
290.03,
1.45
],
[
"SpecPrune-VLA K64",
77.8,
91.4,
57.0,
46.2,
68.1,
70.39,
308.59,
1.36
],
[
"VLA-ADP K64*",
71.0,
92.6,
84.0,
52.8,
75.1,
77.62,
392.84,
1.07
],
[
"VLA-Pruner K64",
84.6,
94.6,
90.0,
65.6,
83.7,
86.51,
312.62,
1.36
]
]
};

// Figure 1(b): success from the main table and K32 replay, all timing from the common π₀ replay.
const pi0BudgetSweep = [
  ["CLOSURE", "#2169d2", "circle", "", [["K32", 186.8678379058838, 88.0], ["K64", 191.89324951171875, 89.9], ["K128", 204.54067039489746, 91.95]]],
  ["FastV", "#8754c4", "diamond", "4 3", [["K32", 229.6203498840332, 13.9], ["K64", 235.94751930236816, 47.55], ["K128", 249.92793464660645, 70.3]]],
  ["DivPrune", "#008777", "square", "6 3", [["K32", 225.06163215637207, 21.5], ["K64", 233.2020492553711, 58.15], ["K128", 250.5347843170166, 72.15]]],
  ["SpecPrune-VLA", "#b55c13", "triangle", "6 3", [["K32", 245.97158432006836, 15.95], ["K64", 252.0785903930664, 56.3], ["K128", 263.6849937438965, 71.55]]],
  ["VLA-ADP", "#28799e", "down", "3 3", [["K32", 314.64230728149414, 30.15], ["K64", 315.363582611084, 56.7], ["K128", 317.30124855041504, 78.05]]],
  ["VLA-Pruner", "#596277", "cross", "7 3", [["K32", 241.16723251342773, 38.8], ["K64", 248.35379219055176, 70.6], ["K128", 263.96057510375977, 80.25]]],
  ["Dense", "#626262", "diamond", "", [["", 357.9682731628418, 93.1]]]
];

// Per-suite successes for the budget points outside the paper's main table.
const pi0SupplementalSuccesses = {
  "CLOSURE": {"K32": [457, 486, 443, 374]},
  "FastV": {"K32": [35, 50, 165, 28]},
  "DivPrune": {"K32": [58, 117, 212, 43]},
  "SpecPrune-VLA": {"K32": [72, 92, 139, 16]},
  "VLA-ADP": {"K32": [264, 65, 242, 32]},
  "VLA-Pruner": {"K32": [200, 227, 270, 79], "K128": [459, 482, 416, 248]}
};

// Medians and spatial-PCA quartiles from closure-paper/data/attention.json.
const attentionSeries = [[87.5, 84.855, 80.729, 77.749, 80.408, 78.806, 78.814, 81.264, 79.685, 76.725, 76.681, 76.6, 72.694, 72.422, 72.128, 70.889, 73.292, 69.971, 70.196, 63.916, 66.397, 66.567, 65.23, 66.9, 69.295, 67.825, 70.725, 70.547, 70.877, 65.971, 74.15, 77.543], [87.5, 65.221, 38.624, 39.453, 37.38, 41.645, 37.631, 50.217, 37.969, 24.451, 30.107, 32.7, 30.938, 30.599, 43.932, 24.647, 24.555, 26.414, 31.779, 13.004, 22.375, 18.1, 22.023, 20.09, 15.861, 17.922, 21.796, 20.368, 21.755, 24.75, 44.775, 50.94], [87.5, 65.221, 32.815, 28.704, 27.388, 28.774, 25.247, 32.865, 26.539, 16.53, 18.171, 18.379, 18.705, 17.093, 18.509, 13.602, 11.456, 11.481, 8.949, 3.762, 3.832, 2.442, 6.259, 7.665, 4.454, 3.196, 5.023, 5.775, 6.432, 5.092, 9.021, 30.773]];
const attentionInterval = [[87.5, 83.331, 78.079, 75.398, 77.31, 77.487, 77.492, 79.284, 78.375, 74.055, 74.043, 72.41, 65.705, 67.806, 69.298, 62.478, 69.277, 64.277, 63.027, 48.465, 59.586, 60.57, 59.163, 61.732, 57.066, 62.326, 64.187, 63.594, 67.862, 59.127, 62.484, 71.549], [87.5, 85.569, 83.63, 79.774, 82.444, 81.35, 80.914, 82.609, 81.591, 80.462, 79.267, 79.898, 77.533, 78.668, 77.365, 76.812, 75.746, 74.756, 74.152, 68.757, 71.046, 71.511, 70.876, 72.74, 73.849, 73.3, 81.439, 75.895, 75.219, 73.368, 79.701, 80.551]];

const blue = "#3484ee";
const teal = "#138567";
const gray = "#9a9a9f";
const lavender = "#855ce5";
const backboneOrder = ["π₀", "π₀.₅", "OpenVLA-OFT"];
const scoreColumns = ["Spatial", "Object", "Goal", "Long", "Average"];
const methodColor = name => name.startsWith("CLOSURE K64") ? blue : name.startsWith("CLOSURE K128") ? teal : gray;
const percentage = value => value.toFixed(2) + "%";
const ms = value => value.toFixed(2) + " ms";

function pi0SeriesForSuite(suite) {
  if (suite === "Average") return pi0BudgetSweep;

  const suiteIndex = scoreColumns.indexOf(suite);
  const mainRows = new Map(liberoResults["π₀"].map(row => [row[0].replace(/\*$/, ""), row]));
  return pi0BudgetSweep.map(([name,color,shape,dash,points]) => [
    name,color,shape,dash,points.map(([budget,latency]) => {
      const counts = pi0SupplementalSuccesses[name]?.[budget];
      const method = budget ? `${name} ${budget}` : name;
      const success = counts ? 100 * counts[suiteIndex] / 500 : mainRows.get(method)[suiteIndex + 1];
      return [budget,latency,success];
    }),
  ]);
}

function legend(entries) {
  return '<ul class="chart-legend">' + entries.map(([name, color]) =>
    `<li><span style="background:${color}"></span>${name}</li>`).join("") + "</ul>";
}

function card(title, subtitle, controls = "") {
  return `<header class="chart-heading"><div><h3>${title}</h3><p class="chart-subtitle">${subtitle}</p></div>${controls}</header>`;
}

function bars(rows, { max, ticks, format }) {
  const axis = `<div class="chart-scale" aria-hidden="true"><span></span><div class="chart-ticks">${ticks.map(tick => `<span>${tick}</span>`).join("")}</div></div>`;
  return `<div class="chart-bars" role="list">${axis}${rows.map(([name,value,color]) =>
    `<div class="chart-bar-line" role="listitem">
      <span class="chart-bar-label">${name}</span>
      <div class="chart-bar-track" aria-hidden="true"><div class="chart-bar-fill" style="--value:${value / max * 100}%;--series:${color}"></div></div>
      <span class="chart-bar-value">${format(value)}</span>
    </div>`).join("")}</div>`;
}

function chartMarker(shape, size, color) {
  const edge = size * .88;
  const corners = {
    diamond: `0,-${size} ${size},0 0,${size} -${size},0`,
    square: `-${edge},-${edge} ${edge},-${edge} ${edge},${edge} -${edge},${edge}`,
    triangle: `0,-${size} ${size},${edge} -${size},${edge}`,
    down: `-${size},-${edge} ${size},-${edge} 0,${size}`,
  };
  if (shape === "cross") {
    return `<path d="M-${edge},-${edge}L${edge},${edge}M-${edge},${edge}L${edge},-${edge}" stroke="${color}" stroke-width="1.85" stroke-linecap="round"/>`;
  }
  if (shape === "circle") return `<circle r="${size}" fill="${color}" stroke="#fff" stroke-width="1"/>`;
  return `<polygon points="${corners[shape]}" fill="${color}" stroke="#fff" stroke-width="1"/>`;
}

function budgetLegend(series) {
  return `<ul class="chart-legend chart-series-legend">${series.map(([name,color,shape,dash,points]) =>
    `<li><svg viewBox="-12 -6 24 12" width="24" height="12" aria-hidden="true">
      ${points.length > 1 ? `<path d="M-11 0H11" stroke="${color}" stroke-width="1.6" stroke-dasharray="${dash}"/>` : ""}
      ${chartMarker(shape,4.3,color)}</svg>${name}</li>`).join("")}</ul>`;
}

function drawBudgetLabels(series, x, y) {
  const [,color,,,points] = series[0];
  const dense = series.at(-1)[4][0];
  const offsets = [[-3,22,"middle"],[-3,-12,"middle"],[9,-6,"start"]];
  return points.map(([budget,latency,score],index) => {
    const [dx,dy,anchor] = offsets[index];
    return `<text x="${x(latency) + dx}" y="${y(score) + dy}" text-anchor="${anchor}" fill="${color}">${budget}</text>`;
  }).join("") + `<text x="${x(dense[1])-8}" y="${y(dense[2])-10}" text-anchor="end">Dense</text>`;
}

function watchChartGrowth(plot) {
  if (!("IntersectionObserver" in window) || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return () => {};
  }

  plot.dataset.chartGrowth = "pending";
  const viewport = new IntersectionObserver(([entry]) => {
    if (entry.intersectionRatio < .32) return;
    plot.dataset.chartGrowth = "playing";
    viewport.disconnect();
  }, { threshold: .32 });

  function finish(event) {
    if (event.animationName === "chart-grow") delete plot.dataset.chartGrowth;
  }

  plot.addEventListener("animationend", finish);
  plot.addEventListener("animationcancel", finish);
  viewport.observe(plot);
  return () => {
    viewport.disconnect();
    plot.removeEventListener("animationend", finish);
    plot.removeEventListener("animationcancel", finish);
  };
}

function graph(container, options) {
  const labels = options.labels;
  const scatter = options.series?.flatMap(([name,color,shape,,samples]) =>
    samples.map(([budget,latency,score]) => [budget ? `${name} ${budget}` : name,latency,score,color,shape])) ?? options.scatter;
  const tooltip = document.createElement("div");
  tooltip.className = scatter ? "chart-line-tooltip chart-scatter-tooltip" : "chart-line-tooltip";
  const revealCurves = Boolean(options.series || labels);
  const clipId = container.parentElement.id + "-curve-clip";
  let drawnWidth = 0;

  function draw() {
    const width = Math.round(container.clientWidth);
    if (!width || width === drawnWidth) return;
    if (drawnWidth && container.dataset.chartGrowth === "playing") delete container.dataset.chartGrowth;
    drawnWidth = width;
    const height = options.series ? (width < 460 ? 296 : 404) : (width < 460 ? 242 : 284);
    const left = options.series ? 59 : 48;
    const right = width - 13, top = options.series ? 25 : 14, bottom = height - 47;
    const xmin = options.xmin ?? 0;
    const x = value => left + (value - xmin) / (options.xmax - xmin) * (right - left);
    const y = value => bottom - value / 100 * (bottom - top);
    const points = data => data.map((value,index) => `${x(index)},${y(value)}`).join(" ");
    const grid = (options.yticks ?? [0,25,50,75,100]).map(value =>
      `<line x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}" stroke="#e9e9e9"/><text x="${left - 9}" y="${y(value) + 4}" text-anchor="end">${value}%</text>`).join("");
    const xticks = options.xticks.map(value =>
      `<text x="${x(value)}" y="${bottom + 20}" text-anchor="middle">${value}</text>`).join("");
    const guideLines = options.series ? options.series.filter(([, , , , samples]) => samples.length > 1).map(([,color,,dash,samples]) =>
      `<polyline points="${samples.map(([,latency,score]) => `${x(latency)},${y(score)}`).join(" ")}" fill="none" stroke="${color}" stroke-width="${dash ? 1.7 : 2.7}" stroke-linecap="round" stroke-linejoin="round" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`).join("") : "";
    const annotations = options.series ? drawBudgetLabels(options.series, x, y) : "";
    const marks = scatter ? scatter.map(([name,latency,score,color,shape], index) => {
      const label = `${name}, ${percentage(score)} success, ${ms(latency)} latency`;
      if (shape) {
        return `<g class="chart-point chart-series-point" data-point="${index}" transform="translate(${x(latency)} ${y(score)})" tabindex="0" aria-label="${label}">${chartMarker(shape,name.startsWith("CLOSURE") ? 5.6 : 4.5,color)}</g>`;
      }
      return `<circle class="chart-point" data-point="${index}" cx="${x(latency)}" cy="${y(score)}" r="${color === gray ? 4 : 6}" fill="${color}" stroke="#fff" stroke-width="1.4" tabindex="0" aria-label="${label}"/>`;
    }).join("") :
      `<polygon points="${points(attentionInterval[0])} ${points(attentionInterval[1]).split(" ").reverse().join(" ")}" fill="${blue}" opacity=".11"/>` +
      labels.map(([,color],i) => `<polyline points="${points(attentionSeries[i])}" fill="none" stroke="${color}" stroke-width="${i === 0 ? 2.6 : 1.9}" ${i === 2 ? 'stroke-dasharray="5 4"' : ""}/>`).join("") +
      `<line data-guide x1="${left}" x2="${left}" y1="${top}" y2="${bottom}" stroke="#b7b7b7" stroke-dasharray="4 4" visibility="hidden"/>`;
    const axes = options.series ?
      `<path d="M${left} ${top}V${bottom}H${right}" fill="none" stroke="#888"/>
      <text transform="translate(12 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">${options.yLabel ?? "Average success"}</text>` : "";
    const clip = revealCurves ? `<defs><clipPath id="${clipId}"><rect class="curve-clip" width="${width}" height="${height}"/></clipPath></defs>` : "";
    const curves = guideLines + marks + annotations;
    container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${options.title}" fill="#555" font-family="inherit" font-size="12">
      <title>${options.title}</title>${clip}${grid}${axes}${xticks}
      ${revealCurves ? `<g clip-path="url(#${clipId})">${curves}</g>` : curves}
      <text x="${(left + right) / 2}" y="${height - 6}" text-anchor="middle">${options.xLabel}</text>
      </svg>`;
    tooltip.hidden = true;
    container.append(tooltip);
    const svg = container.firstElementChild;
    if (scatter) {
      const dots = [...svg.querySelectorAll("[data-point]")];
      let active;
      function showPoint(dot) {
        if (active === dot) return;
        if (active) active.removeAttribute("data-active");
        active = dot;
        tooltip.hidden = !dot;
        if (!dot) return;
        dot.setAttribute("data-active", "");
        const [name, latency, score] = scatter[Number(dot.dataset.point)];
        tooltip.textContent = `${name}\nSuccess: ${percentage(score)}\n${options.series ? "Mean trunk P50" : "Trunk P50"}: ${ms(latency)}`;
        const cx = x(latency), cy = y(score);
        const tooltipLeft = Math.max(6, Math.min(width - tooltip.offsetWidth - 6, cx - tooltip.offsetWidth / 2));
        tooltip.style.left = `${tooltipLeft}px`;
        tooltip.style.top = `${cy >= tooltip.offsetHeight + 10 ? cy - tooltip.offsetHeight - 8 : cy + 10}px`;
      }
      function pointAt(event) {
        const bounds = svg.getBoundingClientRect();
        const px = (event.clientX - bounds.left) * width / bounds.width;
        const py = (event.clientY - bounds.top) * height / bounds.height;
        let closest;
        let distance = 12;
        scatter.forEach(([, latency, score], index) => {
          const offset = Math.hypot(x(latency) - px, y(score) - py);
          if (offset < distance) {
            distance = offset;
            closest = dots[index];
          }
        });
        showPoint(closest);
      }
      svg.addEventListener("pointermove", pointAt);
      svg.addEventListener("click", pointAt);
      svg.addEventListener("pointerleave", () => showPoint(svg.querySelector("[data-point]:focus") || undefined));
      svg.addEventListener("focusin", event => showPoint(event.target.closest("[data-point]") || undefined));
      svg.addEventListener("focusout", () => showPoint(undefined));
      svg.addEventListener("keydown", event => {
        if (event.key === "Escape") showPoint(undefined);
      });
    } else {
      const guide = svg.querySelector("[data-guide]");
      svg.addEventListener("pointermove", event => {
        const index = Math.round(Math.max(0, Math.min(31, (event.clientX - svg.getBoundingClientRect().left - left) / (right - left) * 31)));
        tooltip.textContent = "Decoder block " + index + "\n" + labels.map(([name],row) =>
          `${name}: ${attentionSeries[row][index].toFixed(1)}%`).join("\n");
        tooltip.hidden = false;
        guide.setAttribute("x1", x(index));
        guide.setAttribute("x2", x(index));
        guide.setAttribute("visibility", "visible");
      });
      svg.addEventListener("pointerleave", () => {
        tooltip.hidden = true;
        guide.setAttribute("visibility", "hidden");
      });
    }
  }
  draw();
  const resize = new ResizeObserver(draw);
  resize.observe(container);

  const stopGrowth = revealCurves ? watchChartGrowth(container) : null;
  return () => {
    resize.disconnect();
    stopGrowth?.();
  };
}

const panels = {
  motivation: ["Attention by layer", "Action error"],
  results: ["Success rate", "Decoder-trunk latency", "Success vs. latency", "Table"],
};

function chartFilter(name, label, values, selected) {
  const buttons = values.map(value => `<button type="button" data-filter="${name}" value="${value}" aria-pressed="${value === selected}">${value}</button>`).join("");
  return `<div class="chart-filter" role="group" aria-label="${label}">${buttons}</div>`;
}

function setupCharts(group) {
  const key = group.dataset.chartGroup;
  const names = panels[key];
  group.innerHTML = `<div class="chart-switch" role="tablist" aria-label="${group.getAttribute("aria-label")}">${names.map((name,index) =>
    `<button id="${key}-tab-${index}" type="button" role="tab" aria-controls="${key}-chart">${name}</button>`).join("")}</div><div class="chart-card" id="${key}-chart" role="tabpanel" tabindex="0"></div>`;
  const tabs = [...group.querySelectorAll('[role="tab"]')];
  const panel = group.querySelector('[role="tabpanel"]');
  let selected = key === "results" ? names.indexOf("Success vs. latency") : 0;
  let backbone = "π₀";
  let score = "Average";
  let cleanGraph = () => {};

  function render() {
    cleanGraph();
    cleanGraph = () => {};
    for (const [index,tab] of tabs.entries()) {
      tab.setAttribute("aria-selected", String(index === selected));
      tab.tabIndex = index === selected ? 0 : -1;
    }
    panel.setAttribute("aria-labelledby", tabs[selected].id);
    if (key === "motivation") {
      if (selected === 0) {
        const labels = [["Spatial PCA K64",blue],["Early top-64",teal],["Layerwise top-64",lavender]];
        panel.innerHTML = card("Visual attention outside 64 patches", "Dense OpenVLA-OFT across 32 blocks. Median over 40 initial observations.") +
          legend(labels) + '<div class="chart-line"></div><p class="chart-note">Shading shows the interquartile range for spatial PCA. In the final block, the median outside spatial-PCA support is 77.5%.</p>';
        cleanGraph = graph(panel.querySelector(".chart-line"), {title:"Median share of visual attention outside selected patches by decoder block",xLabel:"Decoder block",xmax:31,xticks:[0,8,16,24,31],labels});
      } else {
        panel.innerHTML = card("Fixed-input action error", "Mean absolute error against dense OFT. Lower is better.") +
          legend([["CLOSURE Dynamic-128",blue],["Hard K64",gray]]) +
          bars([["Spatial",.02023,blue],["Spatial",.02937,gray],["Long",.02236,blue],["Long",.03551,gray]],
            {max:.04,ticks:["0",".01",".02",".03",".04"],format:value => value.toFixed(5)}) +
          '<p class="chart-note">Thirty dense trajectories per suite. Both methods used the same replay observations and 64 wide positions.</p>';
        cleanGraph = watchChartGrowth(panel.querySelector(".chart-bars"));
      }
      return;
    }

    if (selected === 3) {
      panel.innerHTML = benchmarkTable();
      return;
    }
    const methodRows = liberoResults[backbone];
    const scoreIndex = 1 + scoreColumns.indexOf(score);
    const controls = '<div class="chart-controls">' +
      chartFilter("backbone", "Backbone", backboneOrder, backbone) +
      (selected === 1 ? "" : chartFilter("suite", "LIBERO suite", [scoreColumns.at(-1), ...scoreColumns.slice(0, -1)], score)) +
      "</div>";
    const labels = [["CLOSURE K64",blue],["CLOSURE K128",teal],["Dense and baselines",gray]]
      .filter(([name]) => name !== "CLOSURE K128" || backbone === "π₀");
    if (selected === 0) {
      panel.innerHTML = card("LIBERO success rate", "500 episodes per suite. Average uses all 2,000 episodes per method.", controls) +
        legend(labels) +
        bars(methodRows.map(row => [row[0],row[scoreIndex],methodColor(row[0])]),
          {max:100,ticks:["0%","25%","50%","75%","100%"],format:percentage});
    } else if (selected === 1) {
      const step = backbone === "OpenVLA-OFT" ? 20 : 100;
      const max = step * Math.ceil(Math.max(...methodRows.map(row => row[7])) / step);
      panel.innerHTML = card("Decoder-trunk latency", "Mean of suite-level P50 values. Lower is better.", controls) +
        legend(labels) +
        bars(methodRows.map(row => [row[0],row[7],methodColor(row[0])]),
          {max,ticks:Array.from({length:max/step+1},(_,index) => index*step),format:ms});
    } else if (backbone === "π₀") {
      const average = score === "Average";
      const series = pi0SeriesForSuite(score);
      const successLabel = average ? "Average success" : `${score} success`;
      const subtitle = average ? "K32, K64 and K128 on four LIBERO suites" : `${score} suite at K32, K64 and K128`;
      const sample = average ? "Success is averaged over 2,000 episodes across four LIBERO suites." : `Success is measured on 500 ${score} episodes.`;
      panel.innerHTML = card("Success–latency trade-off on π₀", subtitle, controls) +
        budgetLegend(series) + '<div class="chart-line"></div>' +
        `<p class="chart-note">${sample} For every suite view, the horizontal axis uses the mean of the four suite-level decoder-trunk P50s from the common NVIDIA A800 replay. K counts full-width positions for CLOSURE and target retained positions for pruning.</p>`;
      cleanGraph = graph(panel.querySelector(".chart-line"), {
        title:`π₀ ${successLabel.toLowerCase()} versus mean decoder-trunk latency for K32, K64 and K128`,
        xLabel:"Mean decoder-trunk P50 (ms)",yLabel:successLabel,xmin:175,xmax:375,
        xticks:[200,250,300,350],yticks:[0,20,40,60,80,100],series,
      });
    } else {
      const step = backbone === "OpenVLA-OFT" ? 20 : 100;
      const max = step * Math.ceil(Math.max(...methodRows.map(row => row[7])) / step);
      panel.innerHTML = card("Success versus decoder-trunk latency", "Each point represents one row in the LIBERO results table.", controls) +
        legend(labels) + '<div class="chart-line"></div>';
      cleanGraph = graph(panel.querySelector(".chart-line"), {title:"LIBERO success versus decoder-trunk latency by method",xLabel:"Decoder-trunk P50 (ms)",xmax:max,
        xticks:Array.from({length:max/step+1},(_,index) => index*step),
        scatter:methodRows.map(row => [row[0],row[7],row[scoreIndex],methodColor(row[0])])});
    }
    const barPlot = panel.querySelector(".chart-bars");
    if (barPlot) cleanGraph = watchChartGrowth(barPlot);

    for (const button of panel.querySelectorAll("[data-filter]")) {
      button.addEventListener("click", () => {
        if (button.getAttribute("aria-pressed") === "true") return;
        const filter = button.dataset.filter;
        if (filter === "backbone") backbone = button.value;
        else score = button.value;
        render();
        panel.querySelector(`[data-filter="${filter}"][aria-pressed="true"]`).focus({preventScroll:true});
      });
    }
  }
  tabs.forEach((tab,index) => {
    tab.addEventListener("click", () => {
      if (index === selected) return;
      selected = index;
      render();
    });
    tab.addEventListener("keydown", event => {
      const target = {
        ArrowLeft:(index + tabs.length - 1) % tabs.length,
        ArrowRight:(index + 1) % tabs.length,
        Home:0,
        End:tabs.length - 1,
      }[event.key];
      if (target === undefined) return;
      event.preventDefault();
      tabs[target].click();
      tabs[target].focus();
    });
  });
  render();
}

for (const group of document.querySelectorAll("[data-chart-group]")) setupCharts(group);

// Zero-based metric indices marked bold in the paper's main table.
const benchmarkBoldColumns = {
  "OpenVLA-OFT": {
    "CLOSURE K64": [2, 3, 4, 5, 6, 7],
    "VLA-ACL k64": [0],
    "VLA-Pruner": [1],
  },
  "π₀": {
    "CLOSURE K64": [1, 6, 7],
    "CLOSURE K128": [0, 2, 3, 4, 5],
  },
  "π₀.₅": {
    "CLOSURE K64": [0, 1, 2, 3, 4, 5, 6, 7],
  },
};

function benchmarkTable() {
  const columns = ["Method",...scoreColumns,"Rel. acc.","P50 (ms)","Speedup"];
  return `<h3 class="result-table-title" id="benchmark-table-title">LIBERO benchmark results</h3>
    <div class="table-scroll benchmark-scroll" tabindex="0" role="region" aria-labelledby="benchmark-table-title">
      <table class="result-table benchmark-table" aria-labelledby="benchmark-table-title">
        <colgroup><col></colgroup><colgroup span="6"></colgroup><colgroup class="result-timing"><col><col></colgroup>
        <thead>
          <tr class="result-column-groups">
            <td aria-hidden="true"></td>
            <th scope="colgroup" colspan="6">Success rate (%)</th>
            <th scope="colgroup" colspan="2">Decoder trunk</th>
          </tr>
          <tr>${columns.map(label => `<th scope="col">${label}</th>`).join("")}</tr>
        </thead>
        ${backboneOrder.map(name => `<tbody><tr class="benchmark-group"><th scope="rowgroup" colspan="9"><span>${name}</span></th></tr>${liberoResults[name].map(
          ([method,...values]) => {
            const [label, budget] = method.split(/ (?=[Kk]\d+)/);
            const marked = benchmarkBoldColumns[name][method] ?? [];
            const metric = (index, text) => marked.includes(index) ? `<strong>${text}</strong>` : text;
            const methodLabel = label === "CLOSURE" ? "<strong>CLOSURE</strong>" : label;
            const budgetLabel = budget?.replace(/\*$/, "");
            return `<tr>
              <th scope="row">${methodLabel}${budgetLabel ? ` <span class="result-budget" data-budget="${budgetLabel.toLowerCase()}">${budgetLabel}</span>${budget.endsWith("*") ? "<sup>*</sup>" : ""}` : ""}</th>
              ${values.slice(0,7).map((value,index) => `<td>${metric(index,value.toFixed(2))}</td>`).join("")}
              <td>${metric(7,values[7].toFixed(2))}×${values[8] === undefined ? "" : ` <span class="result-matched">(${values[8].toFixed(2)}×)</span>`}</td></tr>`;
          }
        ).join("")}</tbody>`).join("")}
      </table>
    </div>
    <p class="chart-note">Parentheses report matched-prefix decoder-trunk speedups. VLA-ADP also uses dense queries.</p>`;
}
