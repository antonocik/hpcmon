/* ORBIT — HPC job monitor front-end (vanilla JS, no build step). */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const STATE_ORDER = {
    RUNNING: 0, PENDING: 1, FAILED: 2, TIMEOUT: 2, CANCELLED: 3, COMPLETED: 4,
  };
  const STATE_CLASS = {
    RUNNING: 'running', PENDING: 'pending', COMPLETED: 'completed',
    FAILED: 'failed', TIMEOUT: 'timeout', CANCELLED: 'cancelled',
  };
  const METRIC_LABEL = { cpu: 'CPU', mem: 'Memory', gpu: 'GPU' };
  const METRIC_COLOR = { cpu: '#5eead4', mem: '#a78bfa', gpu: '#fbbf24' };
  const FORMAT_NAMES = ['lammps', 'gromacs', 'vasp', 'generic'];

  const state = {
    snapshot: null,
    paused: false,
    connected: false,
    retry: 0,
    ws: null,
    filter: 'all',
    search: '',
    sort: null,
    metric: 'cpu',
    eventFilter: 'all',
    selected: null,
    detail: null,
    logLines: [],
    lastSeq: 0,
    follow: true,
    toastTimer: null,
  };

  // ------------------------------------------------------------ helpers
  const esc = (value) =>
    String(value ?? '').replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));

  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  const num = (value, digits = 0) =>
    value === null || value === undefined || Number.isNaN(Number(value))
      ? '—'
      : Number(value).toFixed(digits);

  function fmtDuration(seconds) {
    const total = Math.max(0, Math.round(seconds || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h) return `${h}h ${String(m).padStart(2, '0')}m`;
    if (m) return `${m}m ${String(s).padStart(2, '0')}s`;
    return `${s}s`;
  }

  function fmtElapsed(seconds) {
    const total = Math.max(0, Math.round(seconds || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    return h
      ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
      : `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }

  function fmtGb(mb) {
    const value = Number(mb) || 0;
    if (value >= 1024) {
      const gb = value / 1024;
      return `${gb >= 100 ? gb.toFixed(0) : gb.toFixed(1)} GB`;
    }
    return `${Math.round(value)} MB`;
  }

  function timeOf(ts) {
    return new Date(ts * 1000).toLocaleTimeString('en-GB', { hour12: false });
  }

  function relative(ts) {
    const seconds = Math.max(0, Date.now() / 1000 - ts);
    if (seconds < 90) return `${Math.round(seconds)}s ago`;
    if (seconds < 5400) return `${Math.round(seconds / 60)}m ago`;
    return `${Math.round(seconds / 3600)}h ago`;
  }

  function fmtMetric(key, value) {
    const integerKeys = ['step', 'ionic_step', 'maxiter', 'checkpoint_step', 'converged'];
    if (integerKeys.includes(key) || Number.isInteger(value)) {
      return Math.round(value).toLocaleString();
    }
    const abs = Math.abs(value);
    if (abs >= 1000) return value.toFixed(1);
    if (abs >= 10) return value.toFixed(2);
    if (abs >= 1) return value.toFixed(3);
    return value.toExponential(2);
  }

  function sparkSvg(values, color, cls = 'spark') {
    const data = (values || []).filter((v) => Number.isFinite(v));
    if (data.length < 2) return '';
    const width = 64;
    const height = cls === 'kpi-spark' ? 24 : 18;
    const pad = 2;
    const min = Math.min(...data);
    const max = Math.max(...data);
    const span = Math.max(1e-6, max - min);
    const step = (width - pad * 2) / (data.length - 1);
    const points = data.map((value, index) => {
      const x = pad + index * step;
      const y = height - pad - ((value - min) / span) * (height - pad * 2);
      return `${index ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join(' ');
    return `<svg class="${cls}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true">
      <path d="${points}" fill="none" stroke="${color}" stroke-width="1.4" stroke-linejoin="round"/></svg>`;
  }

  function mix(base, target, alpha) {
    return base.map((value, index) => Math.round(value + (target[index] - value) * alpha));
  }

  function utilColor(util) {
    const t = clamp(util || 0, 0, 100) / 100;
    if (t <= 0.02) return 'rgb(21, 28, 37)';
    const low = [45, 212, 191];
    const mid = [167, 139, 250];
    const high = [251, 113, 133];
    const base = [19, 25, 33];
    const target = t < 0.55
      ? mix(low, mid, t / 0.55)
      : mix(mid, high, (t - 0.55) / 0.45);
    const rgb = mix(base, target, 0.3 + 0.65 * t);
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  }

  function chip(stateName) {
    return `<span class="chip chip-${STATE_CLASS[stateName] || 'cancelled'}">${esc(stateName)}</span>`;
  }

  function groupOf(job) {
    if (job.state === 'RUNNING') return 'running';
    if (job.state === 'PENDING') return 'pending';
    if (job.state === 'FAILED' || job.state === 'TIMEOUT') return 'failed';
    if (job.state === 'COMPLETED') return 'completed';
    return 'other';
  }

  // --------------------------------------------------------------- kpis
  function renderKpis(snap) {
    const k = snap.kpis || {};
    const series = snap.series || [];
    const nodes = snap.nodes || [];
    const cores = nodes.reduce((sum, node) => sum + node.cpus, 0);
    const cards = [
      {
        label: 'Running jobs',
        value: k.running ?? '—',
        unit: 'jobs',
        sub: `${k.pending ?? 0} queued · ${k.nodes_allocated ?? 0}/${k.nodes_total ?? 0} nodes`,
        accent: 'var(--teal)',
        color: '#5eead4',
        spark: series.map((sample) => sample.running),
      },
      {
        label: 'Queue wait p50',
        value: fmtDuration(k.queue_wait_s || 0),
        sub: `${num(k.throughput_per_hour, 1)} jobs/h throughput`,
        accent: 'var(--amber)',
        color: '#fbbf24',
        spark: series.map((sample) => sample.pending),
      },
      {
        label: 'CPU allocated',
        value: `${num(k.cpu_pct, 1)}%`,
        sub: `${Math.round((cores * (k.cpu_pct || 0)) / 100)} of ${cores} cores busy`,
        accent: 'var(--teal)',
        color: '#5eead4',
        spark: series.map((sample) => sample.cpu),
        meter: k.cpu_pct,
      },
      {
        label: 'Memory in use',
        value: num(k.mem_used_gb, 1),
        unit: 'GB',
        sub: `of ${num(k.mem_total_gb, 0)} GB · ${num(k.mem_pct, 1)}%`,
        accent: 'var(--violet)',
        color: '#a78bfa',
        spark: series.map((sample) => sample.mem),
        meter: k.mem_pct,
      },
      {
        label: 'GPU utilisation',
        value: `${num(k.gpu_pct, 1)}%`,
        sub: `${k.gpu_allocated ?? 0}/${k.gpu_total ?? 0} GPUs · ${num(k.gpu_mem_gb, 1)} GB VRAM`,
        accent: 'var(--violet)',
        color: '#a78bfa',
        spark: series.map((sample) => sample.gpu),
        meter: k.gpu_pct,
      },
      {
        label: 'Power draw',
        value: num(k.power_kw, 1),
        unit: 'kW',
        sub: `${k.alerts ?? 0} alerts · ${k.jobs_total ?? 0} jobs tracked`,
        accent: 'var(--amber)',
        color: '#fbbf24',
        spark: series.map((sample) => sample.power_kw),
      },
    ];

    $('#kpis').innerHTML = cards.map((card) => `
      <article class="kpi" style="--accent:${card.accent}">
        <div class="kpi-label">${card.label}</div>
        <div class="kpi-value">${card.value}<span class="kpi-unit">${card.unit || ''}</span></div>
        <div class="kpi-sub">${card.sub}</div>
        ${sparkSvg(card.spark, card.color, 'kpi-spark')}
        ${card.meter != null ? `<div class="kpi-meter"><i style="width:${clamp(card.meter, 0, 100)}%"></i></div>` : ''}
      </article>`).join('');
  }

  // -------------------------------------------------------------- chart
  function renderLoadChart() {
    const snap = state.snapshot;
    const svg = $('#loadChart');
    const wrap = $('#chartWrap');
    const samples = (snap && snap.series) || [];
    const metric = state.metric;

    if (samples.length < 2) {
      svg.innerHTML = '';
      $('#chartEmpty').hidden = false;
      $('#chartStats').innerHTML = '';
      return;
    }
    $('#chartEmpty').hidden = true;

    const width = Math.max(320, wrap.clientWidth);
    const height = Math.max(160, wrap.clientHeight);
    const padL = 36;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const values = samples.map((sample) => sample[metric] ?? 0);
    const color = METRIC_COLOR[metric];

    const xAt = (index) => padL + (index / (samples.length - 1)) * plotW;
    const yAt = (value) => padT + (1 - clamp(value, 0, 100) / 100) * plotH;

    let grid = '';
    [0, 25, 50, 75, 100].forEach((level) => {
      const y = yAt(level);
      grid += `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="rgba(255,255,255,0.055)" stroke-dasharray="${level === 0 ? '0' : '2 5'}"/>`;
      grid += `<text x="${padL - 8}" y="${y + 3}" text-anchor="end" fill="#5c6876" font-size="9.5" font-family="ui-monospace, monospace">${level}</text>`;
    });

    const line = values.map((value, index) => `${index ? 'L' : 'M'}${xAt(index).toFixed(1)} ${yAt(value).toFixed(1)}`).join(' ');
    const area = `${line} L${xAt(values.length - 1).toFixed(1)} ${padT + plotH} L${padL} ${padT + plotH} Z`;

    const tickCount = 4;
    let ticks = '';
    for (let index = 0; index < tickCount; index += 1) {
      const sampleIndex = Math.round((index / (tickCount - 1)) * (samples.length - 1));
      const x = xAt(sampleIndex);
      ticks += `<text x="${x}" y="${height - 6}" text-anchor="${index === 0 ? 'start' : index === tickCount - 1 ? 'end' : 'middle'}" fill="#5c6876" font-size="9.5" font-family="ui-monospace, monospace">${timeOf(samples[sampleIndex].ts)}</text>`;
    }

    const last = values[values.length - 1];
    const lastX = xAt(values.length - 1);
    const lastY = yAt(last);

    svg.innerHTML = `
      <defs>
        <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${color}" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="${color}" stop-opacity="0"/>
        </linearGradient>
        <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="3" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      ${grid}${ticks}
      <path d="${area}" fill="url(#areaGrad)"/>
      <path d="${line}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>
      <line id="hoverLine" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="rgba(255,255,255,0.22)" stroke-dasharray="3 3" visibility="hidden"/>
      <circle id="hoverDot" r="3.5" fill="${color}" stroke="#0b0f14" stroke-width="1.5" visibility="hidden"/>
      <circle cx="${lastX}" cy="${lastY}" r="3" fill="${color}" filter="url(#glow)"/>
      <rect id="chartOverlay" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>
    `;

    const average = values.reduce((sum, value) => sum + value, 0) / values.length;
    const peak = Math.max(...values);
    $('#chartStats').innerHTML = `
      <span>now <b>${num(last, 1)}%</b></span>
      <span>avg <b>${num(average, 1)}%</b></span>
      <span>peak <b>${num(peak, 1)}%</b></span>`;

    const spanSeconds = samples[samples.length - 1].ts - samples[0].ts;
    $('#loadRange').textContent = `last ${fmtDuration(spanSeconds)}`;
    $('#chartTip').hidden = true;
  }

  function bindChartHover() {
    const svg = $('#loadChart');
    const tip = $('#chartTip');
    const wrap = $('#chartWrap');

    svg.addEventListener('mousemove', (event) => {
      const snap = state.snapshot;
      const samples = (snap && snap.series) || [];
      if (samples.length < 2) return;
      const rect = svg.getBoundingClientRect();
      const width = rect.width;
      const height = rect.height;
      const padL = 36;
      const padR = 12;
      const plotW = width - padL - padR;
      const ratio = clamp((event.clientX - rect.left - padL) / plotW, 0, 1);
      const index = Math.round(ratio * (samples.length - 1));
      const sample = samples[index];
      const value = sample[state.metric] ?? 0;
      const x = padL + (index / (samples.length - 1)) * plotW;
      const plotH = height - 34;
      const y = 12 + (1 - clamp(value, 0, 100) / 100) * plotH;

      const line = $('#hoverLine');
      const dot = $('#hoverDot');
      if (line) {
        line.setAttribute('x1', x);
        line.setAttribute('x2', x);
        line.setAttribute('visibility', 'visible');
      }
      if (dot) {
        dot.setAttribute('cx', x);
        dot.setAttribute('cy', y);
        dot.setAttribute('visibility', 'visible');
      }
      tip.hidden = false;
      tip.innerHTML = `<div>${timeOf(sample.ts)} · ${METRIC_LABEL[state.metric]}</div><b>${num(value, 1)}%</b>`;
      const left = clamp(event.clientX - rect.left, 70, wrap.clientWidth - 70);
      const top = clamp(y + 6, 52, wrap.clientHeight - 12);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    });

    svg.addEventListener('mouseleave', () => {
      tip.hidden = true;
      const line = $('#hoverLine');
      const dot = $('#hoverDot');
      if (line) line.setAttribute('visibility', 'hidden');
      if (dot) dot.setAttribute('visibility', 'hidden');
    });
  }

  // --------------------------------------------------------------- nodes
  function renderNodeStrip(nodes) {
    $('#nodeStrip').innerHTML = nodes.map((node) => `
      <div class="node" data-partition="${esc(node.partition)}" data-state="${esc(node.state)}"
           title="${esc(node.name)} · ${esc(node.partition)} · CPU ${node.cpu_pct}% · MEM ${node.mem_pct}%${node.gpus ? ` · GPU ${node.gpu_used}/${node.gpus}` : ''}">
        <span class="node-bar"><i style="height:${Math.max(2, clamp(node.cpu_pct, 0, 100))}%"></i></span>
        <span class="node-name">${esc(node.name)}</span>
      </div>`).join('');
  }

  // ----------------------------------------------------------------- gpu
  function renderGpu(nodes) {
    const gpuNodes = nodes.filter((node) => node.gpus > 0);
    if (!gpuNodes.length) {
      $('#gpuGrid').innerHTML = '<div class="empty empty-sm"><p>No GPU nodes in this cluster.</p></div>';
      $('#gpuSummary').textContent = 'none';
      return;
    }

    let busy = 0;
    let total = 0;
    let utilSum = 0;
    let utilCount = 0;
    let vram = 0;
    let hottest = 0;

    const rows = gpuNodes.map((node) => {
      const chips = Array.from({ length: node.gpus }, (_, index) => {
        const util = node.gpu_util[index] ?? 0;
        const memory = node.gpu_mem_mb[index] ?? 0;
        busy += util > 3 ? 1 : 0;
        total += 1;
        utilSum += util;
        utilCount += 1;
        vram += memory;
        hottest = Math.max(hottest, node.temp_c || 0);
        return `<div class="gpu-chip${util >= 90 ? ' hot' : ''}${util <= 2 ? ' idle' : ''}" style="background:${utilColor(util)}"
                     title="${esc(node.name)} GPU${index} · ${num(util, 0)}% util · ${fmtGb(memory)} VRAM · ${num(node.temp_c, 1)}°C">
          ${num(util, 0)}<i style="width:${clamp(util, 0, 100)}%"></i>
        </div>`;
      }).join('');
      return `<div class="gpu-row">
        <span class="gpu-node">${esc(node.name)}</span>
        <div class="gpu-chips">${chips}</div>
        <span class="gpu-temp">${num(node.temp_c, 0)}°</span>
      </div>`;
    }).join('');

    $('#gpuGrid').innerHTML = rows;
    $('#gpuSummary').textContent = `${busy}/${total} busy`;
    $('#gpuType').textContent = gpuNodes[0].gpu_type || 'GPU';
    $('#gpuAvg').textContent = `${num(utilCount ? utilSum / utilCount : 0, 0)}%`;
    $('#gpuVram').textContent = fmtGb(vram);
    $('#gpuTemp').textContent = `${num(hottest, 0)}°C`;
  }

  // ---------------------------------------------------------------- queue
  function sortJobs(jobs) {
    if (!state.sort) return jobs;
    const { key, dir } = state.sort;
    return [...jobs].sort((a, b) => {
      let left = a[key];
      let right = b[key];
      if (key === 'state') {
        left = STATE_ORDER[a.state] ?? 9;
        right = STATE_ORDER[b.state] ?? 9;
      }
      if (typeof left === 'string' || typeof right === 'string') {
        return String(left).localeCompare(String(right)) * dir;
      }
      return ((left ?? 0) - (right ?? 0)) * dir;
    });
  }

  function visibleJobs() {
    let jobs = (state.snapshot && state.snapshot.jobs) || [];
    if (state.filter !== 'all') jobs = jobs.filter((job) => groupOf(job) === state.filter);
    if (state.search) {
      const needle = state.search.toLowerCase();
      jobs = jobs.filter((job) =>
        job.name.toLowerCase().includes(needle) ||
        job.job_id.includes(needle) ||
        job.user.toLowerCase().includes(needle) ||
        job.partition.toLowerCase().includes(needle));
    }
    return sortJobs(jobs);
  }

  function progressCell(job) {
    const percent = clamp((job.progress || 0) * 100, 0, 100);
    let cls = '';
    if (job.state === 'COMPLETED') cls = 'is-complete';
    else if (job.state === 'FAILED') cls = 'is-failed';
    else if (job.state === 'TIMEOUT') cls = 'is-timeout';
    else if (job.state === 'PENDING') cls = 'is-pending';
    const width = job.state === 'PENDING' ? 2 : Math.max(percent, 1.5);
    const label = job.state === 'PENDING'
      ? `<small>wait ${fmtDuration(job.wait_s)}</small>`
      : `${percent.toFixed(0)}%`;
    return `<div class="progress-cell">
      <div class="bar ${cls}"><i style="width:${width}%"></i></div>
      <span class="pct">${label}</span>
    </div>`;
  }

  function elapsedCell(job) {
    const over = job.elapsed_s > job.time_limit_s && job.state === 'RUNNING';
    return `<div class="elapsed${over ? ' over' : ''}">${fmtElapsed(job.elapsed_s)}<small>of ${fmtDuration(job.time_limit_s)}</small></div>`;
  }

  function renderQueue() {
    const snap = state.snapshot;
    if (!snap) return;
    const jobs = snap.jobs || [];
    const counts = { all: jobs.length, running: 0, pending: 0, failed: 0, completed: 0 };
    jobs.forEach((job) => { counts[groupOf(job)] = (counts[groupOf(job)] || 0) + 1; });

    const filters = [
      ['all', 'All', counts.all],
      ['running', 'Running', counts.running],
      ['pending', 'Pending', counts.pending],
      ['failed', 'Failed', counts.failed],
      ['completed', 'Completed', counts.completed],
    ];
    $('#stateFilters').innerHTML = filters.map(([value, label, count]) => `
      <button data-filter="${value}" class="${state.filter === value ? 'active' : ''}">
        ${label}<span class="count">${count}</span>
      </button>`).join('');

    const rows = visibleJobs();
    $('#jobRows').innerHTML = rows.map((job) => `
      <tr data-job="${esc(job.job_id)}" tabindex="0" class="${state.selected === job.job_id ? 'selected' : ''}">
        <td><span class="job-id">${esc(job.job_id)}</span></td>
        <td><div class="job-name"><b>${esc(job.name)}</b><span>${esc(job.user)} · ${esc(job.partition)}</span></div></td>
        <td>${chip(job.state)}</td>
        <td><div class="res">${job.cpus}c${job.gpus ? ` · ${job.gpus}g` : ''}<span>${fmtGb(job.mem_req_mb)} · ${job.nodes_requested}n</span></div></td>
        <td>${progressCell(job)}</td>
        <td>${elapsedCell(job)}</td>
        <td>${sparkSvg(job.history, '#5eead4')}</td>
        <td><span class="placement" title="${esc((job.nodes || []).join(', '))}">${job.nodes && job.nodes.length ? esc(job.nodes.join(', ')) : '—'}</span></td>
      </tr>`).join('');

    $('#queueEmpty').hidden = rows.length > 0;
    $('#queueSub').textContent = `${counts.running} running · ${counts.pending} queued`;
    $('#queueFoot').innerHTML = `
      <span>${rows.length} shown · ${jobs.length} tracked · ${state.connected ? 'stream live' : 'stream offline'}</span>
      <span>${state.sort ? `sorted by ${state.sort.key} ${state.sort.dir > 0 ? '↑' : '↓'}` : 'scheduler order'}</span>`;

    $$('table.jobs thead th[data-sort]').forEach((th) => {
      const active = state.sort && state.sort.key === th.dataset.sort;
      th.classList.toggle('sorted', !!active);
      const arrow = th.querySelector('.arrow');
      if (arrow) arrow.remove();
      if (active) th.insertAdjacentHTML('beforeend', `<span class="arrow">${state.sort.dir > 0 ? '▲' : '▼'}</span>`);
    });
  }

  // --------------------------------------------------------------- events
  function renderEvents() {
    const snap = state.snapshot;
    if (!snap) return;
    let events = [...(snap.events || [])].reverse();
    if (state.eventFilter === 'warning') events = events.filter((event) => event.severity === 'warning');
    if (state.eventFilter === 'error') events = events.filter((event) => event.severity === 'error' || event.severity === 'fatal');

    $('#events').innerHTML = events.map((event) => `
      <li>
        <span class="ev-time">${timeOf(event.ts)}</span>
        <span class="ev-dot ${esc(event.severity)}"></span>
        <div class="ev-body">
          <div class="ev-msg" title="${esc(event.message)}">${esc(event.message)}</div>
          <div class="ev-meta">
            <span class="ev-cat">${esc(event.category)}</span>
            ${event.job_id ? `<span class="ev-job" data-job="${esc(event.job_id)}">#${esc(event.job_id)}</span>` : ''}
            <span>${relative(event.ts)}</span>
          </div>
        </div>
      </li>`).join('');
    $('#eventsEmpty').hidden = events.length > 0;
    const total = (snap.events || []).length;
    $('#eventSub').textContent = `${events.length} of ${total} recent`;
  }

  // --------------------------------------------------------------- system
  function renderSystem() {
    const snap = state.snapshot;
    if (!snap) return;
    const parsers = snap.parsers || { formats: {}, parsed_lines: 0, last_parse_ms: 0, active_tails: 0 };
    const formats = parsers.formats || {};
    const maxCount = Math.max(1, ...FORMAT_NAMES.map((name) => formats[name] || 0));
    const rows = FORMAT_NAMES.map((name) => {
      const count = formats[name] || 0;
      return `<div class="parser-row${count ? '' : ' zero'}">
        <span>${name}</span>
        <span class="parser-bar"><i style="width:${(count / maxCount) * 100}%"></i></span>
        <b>${count}</b>
      </div>`;
    }).join('');

    const partitions = (snap.partitions || []).map((part) => `
      <tr>
        <td>${esc(part.name)}</td>
        <td>${part.nodes}n</td>
        <td>${part.cpus}c</td>
        <td>${part.gpus ? `${part.gpus}g` : '—'}</td>
      </tr>`).join('');

    const k = snap.kpis || {};
    $('#system').innerHTML = `
      <div class="sys-block">
        <h3>Log parsers</h3>
        ${rows}
        <div class="meta-grid" style="margin-top:9px">
          <div class="meta"><span>Lines parsed</span><b>${parsers.parsed_lines ?? 0}</b></div>
          <div class="meta"><span>Parse latency</span><b>${num(parsers.last_parse_ms, 3)} ms</b></div>
          <div class="meta"><span>Active tails</span><b>${parsers.active_tails ?? 0}</b></div>
          <div class="meta"><span>Errors / alerts</span><b>${k.alerts ?? 0}</b></div>
        </div>
      </div>
      <div class="sys-block">
        <h3>Partitions</h3>
        <table class="part-table">
          <tbody>${partitions}</tbody>
        </table>
      </div>
      <div class="sys-block">
        <h3>Runtime</h3>
        <div class="meta-grid">
          <div class="meta"><span>Source</span><b>${esc(snap.source)}</b></div>
          <div class="meta"><span>Uptime</span><b>${fmtDuration(k.uptime_s || 0)}</b></div>
          <div class="meta"><span>Viewers</span><b>${snap.clients ?? 1}</b></div>
          <div class="meta"><span>Version</span><b>v${esc(snap.version)}</b></div>
        </div>
      </div>`;
    $('#systemSub').textContent = `${parsers.active_tails ?? 0} logs streaming`;
  }

  // --------------------------------------------------------------- drawer
  function openDrawer(jobId) {
    if (state.selected && state.selected !== jobId) unsubscribeLogs(state.selected);
    state.selected = jobId;
    state.detail = null;
    state.logLines = [];
    state.lastSeq = 0;
    state.follow = true;
    $('#followToggle').checked = true;
    $('#dLog').innerHTML = '<div class="log-empty">Loading log tail…</div>';
    $('#drawer').classList.add('open');
    $('#drawer').setAttribute('aria-hidden', 'false');
    $('#scrim').classList.add('open');

    const job = (state.snapshot && state.snapshot.jobs || []).find((item) => item.job_id === jobId);
    if (job) renderDrawerStats(job);

    fetch(`/api/jobs/${encodeURIComponent(jobId)}`)
      .then((response) => (response.ok ? response.json() : Promise.reject(response)))
      .then((detail) => {
        if (state.selected !== jobId) return;
        state.detail = detail;
        renderDrawerStats(detail.job);
        renderDrawerParsed(detail.parsed);
        renderDrawerChart();
        const lines = detail.log || [];
        $('#dLog').innerHTML = '';
        state.logLines = [];
        state.lastSeq = 0;
        if (lines.length) appendLogs(lines, true);
        else $('#dLog').innerHTML = '<div class="log-empty">No log output captured for this job.</div>';
        subscribeLogs(jobId);
      })
      .catch(() => {
        $('#dLog').innerHTML = '<div class="log-empty">Log file is not available for this job.</div>';
        subscribeLogs(jobId);
      });

    renderQueue();
  }

  function closeDrawer() {
    if (!state.selected) return;
    unsubscribeLogs(state.selected);
    state.selected = null;
    state.detail = null;
    $('#drawer').classList.remove('open');
    $('#drawer').setAttribute('aria-hidden', 'true');
    $('#scrim').classList.remove('open');
    renderQueue();
  }

  function renderDrawerStats(job) {
    if (!job) return;
    $('#dId').textContent = `#${job.job_id}`;
    $('#dPartition').textContent = job.partition;
    $('#dName').textContent = job.name;
    $('#dUser').textContent = job.user;
    $('#dState').outerHTML = chip(job.state).replace('class="chip', 'id="dState" class="chip');

    const percent = clamp((job.progress || 0) * 100, 0, 100);
    const bar = $('#dProgressBar');
    bar.style.width = `${job.state === 'PENDING' ? 2 : Math.max(percent, 1)}%`;
    bar.parentElement.className = 'progress progress-lg' + (
      job.state === 'COMPLETED' ? ' is-complete' :
      job.state === 'FAILED' ? ' is-failed' :
      job.state === 'TIMEOUT' ? ' is-timeout' :
      job.state === 'PENDING' ? ' is-pending' : '');
    $('#dProgressPct').textContent = job.state === 'PENDING' ? 'queued' : `${percent.toFixed(1)}%`;

    const stepText = job.total_steps
      ? `step ${Number(job.step || 0).toLocaleString()} / ${Number(job.total_steps).toLocaleString()}`
      : 'no step counter';
    $('#dStep').textContent = job.state === 'PENDING'
      ? `waiting ${fmtDuration(job.wait_s)} · reason: ${job.reason || 'resources'}`
      : `${stepText} · ${fmtDuration(job.elapsed_s)} elapsed of ${fmtDuration(job.time_limit_s)}`;

    const active = job.state === 'RUNNING';
    $('#dMetrics').innerHTML = `
      <div class="metric"><span>CPU</span><b>${active ? `${num(job.cpu_pct, 0)}%` : '—'}</b><small>${job.cpus} cores</small></div>
      <div class="metric"><span>Memory</span><b>${active ? fmtGb(job.mem_used_mb) : '—'}</b><small>of ${fmtGb(job.mem_req_mb)}</small></div>
      <div class="metric"><span>GPU</span><b>${active && job.gpus ? `${num(job.gpu_util, 0)}%` : '—'}</b><small>${job.gpus ? `${job.gpus} devices` : 'cpu only'}</small></div>
      <div class="metric"><span>VRAM</span><b>${active && job.gpus ? fmtGb(job.gpu_mem_mb) : '—'}</b><small>allocated</small></div>
      <div class="metric"><span>Power</span><b>${active && job.power_w ? `${num(job.power_w / 1000, 2)} kW` : '—'}</b><small>node draw</small></div>
      <div class="metric"><span>Nodes</span><b>${(job.nodes || []).length}/${job.nodes_requested}</b><small>${esc((job.nodes || []).join(', ') || 'unassigned')}</small></div>`;

    $('#dFormat').textContent = job.log_format || 'unknown';
    $('#dCancel').disabled = !(job.state === 'RUNNING' || job.state === 'PENDING');
    $('#dParseMeta').textContent = state.detail && state.detail.parsed
      ? `${state.detail.parsed.parsed_lines} lines · ${num(state.detail.parsed.parse_ms, 3)} ms`
      : '';
  }

  function renderDrawerParsed(parsed) {
    const container = $('#dParsed');
    if (!parsed || !parsed.metrics || !Object.keys(parsed.metrics).length) {
      container.innerHTML = '<span class="pm-none">No structured metrics parsed yet.</span>';
      return;
    }
    const preferred = ['step', 'ionic_step', 'temp', 'toteng', 'toteng_ev', 'press', 'time_ps', 'perf_ns_day', 'percent', 'loss', 'residual', 'converged'];
    const entries = Object.entries(parsed.metrics)
      .filter(([, value]) => Number.isFinite(value))
      .sort((a, b) => {
        const ai = preferred.indexOf(a[0]);
        const bi = preferred.indexOf(b[0]);
        return (ai === -1 ? 99 : ai) - (bi === -1 ? 99 : bi);
      })
      .slice(0, 8);
    container.innerHTML = entries.map(([key, value]) =>
      `<span class="pm"><span>${esc(key)}</span><b>${fmtMetric(key, value)}</b></span>`).join('');
    if (parsed.format) $('#dFormat').textContent = parsed.format;
    $('#dParseMeta').textContent = `${parsed.parsed_lines} lines · ${num(parsed.parse_ms, 3)} ms`;
  }

  function renderDrawerChart() {
    const svg = $('#dChart');
    const detail = state.detail;
    const job = (state.snapshot && state.snapshot.jobs || []).find((item) => item.job_id === state.selected);
    let cpu = [];
    let gpu = [];
    if (detail && detail.samples && detail.samples.length > 1) {
      cpu = detail.samples.map((sample) => sample.cpu_pct);
      gpu = detail.samples.map((sample) => sample.gpu_pct);
    } else if (job && job.history) {
      cpu = job.history;
      gpu = [];
    }
    if (cpu.length < 2) {
      svg.innerHTML = '';
      return;
    }
    const width = 460;
    const height = 64;
    const pad = 4;
    const step = (width - pad * 2) / (cpu.length - 1);
    const yAt = (value) => height - pad - (clamp(value, 0, 100) / 100) * (height - pad * 2);
    const pathFor = (values) => values.map((value, index) =>
      `${index ? 'L' : 'M'}${(pad + index * step).toFixed(1)} ${yAt(value).toFixed(1)}`).join(' ');
    const grid = [25, 50, 75].map((level) =>
      `<line x1="${pad}" y1="${yAt(level)}" x2="${width - pad}" y2="${yAt(level)}" stroke="rgba(255,255,255,0.05)" stroke-dasharray="2 5"/>`).join('');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.innerHTML = `
      ${grid}
      <path d="${pathFor(gpu)}" fill="none" stroke="#a78bfa" stroke-width="1.2" opacity="0.8"/>
      <path d="${pathFor(cpu)}" fill="none" stroke="#5eead4" stroke-width="1.4"/>
      <text x="${width - pad}" y="9" text-anchor="end" font-size="7.5" font-family="ui-monospace, monospace" fill="#5c6876">CPU / GPU · 0-100%</text>`;
  }

  function appendLogs(lines, replace = false) {
    const view = $('#dLog');
    if (replace) view.innerHTML = '';
    const atBottom = view.scrollTop + view.clientHeight >= view.scrollHeight - 30;
    let added = 0;
    lines.forEach((line) => {
      if (!line || line.seq <= state.lastSeq) return;
      state.lastSeq = Math.max(state.lastSeq, line.seq);
      state.logLines.push(line);
      added += 1;
    });
    if (!added && !replace) return;
    if (state.logLines.length > 900) state.logLines = state.logLines.slice(-900);
    const placeholder = view.querySelector('.log-empty');
    if (placeholder) placeholder.remove();

    const html = state.logLines.slice(-added).map((line) => `
      <div class="log-line sev-${esc(line.severity || 'info')}">
        <span class="log-no">${line.seq}</span>
        <span class="log-text">${esc(line.text)}</span>
      </div>`).join('');
    if (replace) view.innerHTML = html;
    else view.insertAdjacentHTML('beforeend', html);
    if (!view.children.length) view.innerHTML = '<div class="log-empty">Waiting for log output…</div>';
    if (state.follow && (atBottom || replace)) view.scrollTop = view.scrollHeight;
  }

  // ------------------------------------------------------------- websocket
  function setLive(mode, label) {
    const live = $('#liveState');
    live.dataset.state = mode;
    $('#liveLabel').textContent = label || mode.toUpperCase();
  }

  function connect() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${protocol}//${location.host}/ws`);
    state.ws = socket;
    setLive('connecting', 'CONNECTING');

    socket.onopen = () => {
      state.connected = true;
      state.retry = 0;
      setLive(state.paused ? 'paused' : 'live', state.paused ? 'PAUSED' : 'LIVE');
      if (state.selected) subscribeLogs(state.selected);
    };
    socket.onmessage = (event) => {
      let message;
      try { message = JSON.parse(event.data); } catch { return; }
      if (message.type === 'snapshot') {
        state.latest = message;
        if (!state.paused) applySnapshot(message);
      }
      if (message.type === 'log' && message.job_id === state.selected) {
        appendLogs(message.lines || []);
        if (message.parsed) renderDrawerParsed(message.parsed);
        if (message.job) {
          state.detail = state.detail || {};
          state.detail.job = message.job;
          renderDrawerStats(message.job);
          renderDrawerChart();
        }
      }
    };
    socket.onclose = () => {
      state.connected = false;
      setLive('offline', 'RECONNECTING');
      const delay = Math.min(12000, 800 * 1.7 ** state.retry);
      state.retry += 1;
      window.setTimeout(connect, delay);
    };
    socket.onerror = () => socket.close();
  }

  function subscribeLogs(jobId) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: 'subscribe', job_id: jobId, after_seq: state.lastSeq }));
    }
  }

  function unsubscribeLogs(jobId) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: 'unsubscribe', job_id: jobId }));
    }
  }

  // --------------------------------------------------------------- render
  function applySnapshot(snapshot) {
    state.snapshot = snapshot;
    $('#clusterName').textContent = snapshot.cluster;
    $('#sourceBadge').textContent = snapshot.source === 'slurm' ? 'SLURM LIVE' : 'SIMULATED';
    renderKpis(snapshot);
    renderLoadChart();
    renderNodeStrip(snapshot.nodes || []);
    renderGpu(snapshot.nodes || []);
    renderQueue();
    renderEvents();
    renderSystem();
    if (state.selected) {
      const job = (snapshot.jobs || []).find((item) => item.job_id === state.selected);
      if (job) {
        renderDrawerStats(job);
        renderDrawerChart();
      }
    }
  }

  // ---------------------------------------------------------------- toast
  function toast(message, isError = false) {
    const element = $('#toast');
    element.textContent = message;
    element.classList.toggle('error', isError);
    element.hidden = false;
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => { element.hidden = true; }, 4200);
  }

  // ---------------------------------------------------------------- modal
  function openModal() {
    const snapshot = state.snapshot;
    if (!snapshot) return;
    const select = $('#partitionSelect');
    const partitions = snapshot.partitions || [];
    select.innerHTML = partitions.map((part) =>
      `<option value="${esc(part.name)}">${esc(part.name)} · ${part.nodes} nodes</option>`).join('');
    const preferred = partitions.find((part) => part.name === 'gpu') || partitions[0];
    if (preferred) select.value = preferred.name;
    const form = $('#jobForm').elements;
    form.gpus_per_node.value = preferred && preferred.gpus > 0 ? 1 : 0;
    $('#formError').hidden = true;
    updateFormHint();
    $('#modalScrim').classList.add('open');
    $('#modal').classList.add('open');
    setTimeout(() => $('#jobForm').elements.name.focus(), 80);
  }

  function closeModal() {
    $('#modalScrim').classList.remove('open');
    $('#modal').classList.remove('open');
  }

  function updateFormHint() {
    const snapshot = state.snapshot;
    const partition = $('#partitionSelect').value;
    const part = (snapshot && snapshot.partitions || []).find((item) => item.name === partition);
    if (!part) return;
    $('#formHint').textContent = `${partition}: ${part.nodes} nodes × ${part.cpus} cores${part.gpus ? ` × ${part.gpus} ${part.gpu_type || 'GPU'}` : ' · no GPUs'} · ${part.down ? `${part.down} down` : 'all healthy'}`;
    const form = $('#jobForm').elements;
    const maxCpus = part.cpus;
    const maxGpus = part.gpus;
    form.cpus_per_node.max = maxCpus;
    form.gpus_per_node.max = maxGpus;
    form.nodes.max = part.nodes;
    if (Number(form.cpus_per_node.value) > maxCpus) form.cpus_per_node.value = maxCpus;
    if (Number(form.gpus_per_node.value) > maxGpus) form.gpus_per_node.value = maxGpus;
  }

  async function submitJob(event) {
    event.preventDefault();
    const form = $('#jobForm');
    const data = new FormData(form);
    const payload = {
      name: String(data.get('name') || '').trim(),
      partition: String(data.get('partition')),
      nodes: Number(data.get('nodes')),
      cpus_per_node: Number(data.get('cpus_per_node')),
      gpus_per_node: Number(data.get('gpus_per_node')),
      mem_gb_per_node: Number(data.get('mem_gb_per_node')),
      time_limit_min: Number(data.get('time_limit_min')),
      fmt: data.get('fmt') || null,
    };
    const errorBox = $('#formError');
    errorBox.hidden = true;
    const button = $('#submitBtn');
    button.disabled = true;
    try {
      const response = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
      closeModal();
      form.reset();
      toast(`Job ${body.job.job_id} submitted`);
      openDrawer(body.job.job_id);
    } catch (error) {
      errorBox.textContent = error.message;
      errorBox.hidden = false;
    } finally {
      button.disabled = false;
    }
  }

  // --------------------------------------------------------------- events
  function bindEvents() {
    $('#loadTabs').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-metric]');
      if (!button) return;
      state.metric = button.dataset.metric;
      $$('#loadTabs button').forEach((item) => item.classList.toggle('active', item === button));
      renderLoadChart();
    });

    $('#stateFilters').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-filter]');
      if (!button) return;
      state.filter = button.dataset.filter;
      renderQueue();
    });

    $('#eventFilters').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-sev]');
      if (!button) return;
      state.eventFilter = button.dataset.sev;
      $$('#eventFilters button').forEach((item) => item.classList.toggle('active', item === button));
      renderEvents();
    });

    $('#jobRows').addEventListener('click', (event) => {
      const row = event.target.closest('tr[data-job]');
      if (row) openDrawer(row.dataset.job);
    });

    $('#jobRows').addEventListener('keydown', (event) => {
      const row = event.target.closest('tr[data-job]');
      if (row && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        openDrawer(row.dataset.job);
      }
    });

    $('#events').addEventListener('click', (event) => {
      const link = event.target.closest('[data-job]');
      if (link) openDrawer(link.dataset.job);
    });

    $$('table.jobs thead th[data-sort]').forEach((th) => {
      th.addEventListener('click', () => {
        const key = th.dataset.sort;
        if (state.sort && state.sort.key === key) {
          state.sort = state.sort.dir > 0 ? { key, dir: -1 } : null;
        } else {
          state.sort = { key, dir: 1 };
        }
        renderQueue();
      });
    });

    let searchTimer = null;
    $('#search').addEventListener('input', (event) => {
      window.clearTimeout(searchTimer);
      searchTimer = window.setTimeout(() => {
        state.search = event.target.value.trim();
        renderQueue();
      }, 120);
    });

    $('#pauseBtn').addEventListener('click', () => {
      state.paused = !state.paused;
      $('#pauseBtn').textContent = state.paused ? 'Resume' : 'Pause';
      setLive(state.paused ? 'paused' : (state.connected ? 'live' : 'offline'),
        state.paused ? 'PAUSED' : (state.connected ? 'LIVE' : 'OFFLINE'));
      if (!state.paused && state.latest) applySnapshot(state.latest);
    });

    $('#drawerClose').addEventListener('click', closeDrawer);
    $('#scrim').addEventListener('click', closeDrawer);

    $('#followToggle').addEventListener('change', (event) => {
      state.follow = event.target.checked;
      if (state.follow) {
        const view = $('#dLog');
        view.scrollTop = view.scrollHeight;
      }
    });

    $('#dCopy').addEventListener('click', async () => {
      if (!state.selected) return;
      try {
        await navigator.clipboard.writeText(state.selected);
        toast(`Copied job id ${state.selected}`);
      } catch {
        toast('Clipboard unavailable', true);
      }
    });

    $('#dCancel').addEventListener('click', async () => {
      if (!state.selected) return;
      const jobId = state.selected;
      try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
        toast(`Job ${jobId} cancelled`);
      } catch (error) {
        toast(error.message, true);
      }
    });

    $('#newJobBtn').addEventListener('click', openModal);
    $('#modalClose').addEventListener('click', closeModal);
    $('#modalCancel').addEventListener('click', closeModal);
    $('#modalScrim').addEventListener('click', closeModal);
    $('#partitionSelect').addEventListener('change', updateFormHint);
    $('#jobForm').addEventListener('submit', submitJob);

    document.addEventListener('keydown', (event) => {
      const tag = (event.target.tagName || '').toLowerCase();
      const typing = tag === 'input' || tag === 'select' || tag === 'textarea';
      if (event.key === 'Escape') {
        if ($('#modal').classList.contains('open')) closeModal();
        else if (state.selected) closeDrawer();
        else if (typing) event.target.blur();
        return;
      }
      if (typing) return;
      if (event.key === '/') {
        event.preventDefault();
        $('#search').focus();
      } else if (event.key.toLowerCase() === 'n') {
        event.preventDefault();
        openModal();
      } else if (event.key.toLowerCase() === 'p') {
        event.preventDefault();
        $('#pauseBtn').click();
      }
    });

    let resizeTimer = null;
    window.addEventListener('resize', () => {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(renderLoadChart, 120);
    });
  }

  // ----------------------------------------------------------------- init
  function startClock() {
    const tick = () => {
      $('#clock').textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
    };
    tick();
    window.setInterval(tick, 1000);
  }

  function init() {
    bindEvents();
    bindChartHover();
    startClock();
    connect();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
