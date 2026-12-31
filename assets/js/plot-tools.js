/* StarNest plot tools: one drawing call for every plot, so that toolbar, title and legend never cover each other, and a download button in each toolbar.
   TERMINOLOGY: toolbar = the row of small icons Plotly puts on a plot (zoom, pan, ...); one row = title and toolbar share the first line;
   legend below = under the x-axis title instead of beside the plot; paper version = same plot on white with darker colours.
   WORKFLOW: 1) draw() measures the box and calls arrange(); 2) arrange() gives toolbar, title and legend their own space; 3) the download button opens a small
   menu; 4) exportFigure() copies the plot as it is on screen (zoom included) on a dark or white background; 5) Plotly.toImage makes the file.
   Loaded before app.js. Needs Plotly at call time only. */
(function (root) {
  // ===================== GLOBAL CONFIGURATION =====================
  const CFG = {
    TOOLBAR_W: 235, TOOLBAR_H: 28, TOOLBAR_MIN: 222,   // px kept free for the icons (8 in one row); narrower than TOOLBAR_MIN they take two rows
    CHAR_W: 0.56,                             // mean character width / font size
    LEGEND_MAX_FRAC: 1 / 3,                   // a legend wider than this share of the plot goes below it
    NARROW_PX: 620,                           // on narrower plots the legend always goes below
    PNG_MIN_WIDTH: 2400, PNG_SCALE: [3, 8],   // picture width in pixels (enough for a full page at 300 dpi), limits of the enlargement
    DARK_BG: '#050810', PAPER_INK: '#111827', PAPER_GRID: '#e5e7eb', PAPER_AXIS: '#374151',
    MIN_CONTRAST: 3,                          // colours of points and lines on white: at least this contrast
    PAPER_SWAP: { '#facc15': '#111827' }      // the yellow isochrone becomes black: darkened yellow looks like the pre-main-sequence points
  };
  const FILE_NAMES = {
    'plot-ra-dec': 'RA_vs_Dec', 'plot-vpd': 'pmRA_vs_pmDE', 'plot-gmm-plx': 'parallax_histogram', 'plot-gmm-cmd-mem': 'CMD_members', 'plot-gmm-cmd-nonmem': 'CMD_non_members',
    'plot-cmd-iso': 'CMD_isochrone_fit', 'plot-3d': '3D_distribution', 'plot-2d-quiver': 'proper_motion_vectors', 'plot-imf': 'mass_function', 'plot-completeness': 'completeness',
    'rel-plot': 'membership_reliability', 'dyn-msr': 'mass_segregation', 'dyn-orbit-plot': 'orbit'
  };
  const TASK = { 'plot-cmd-iso': 'isochrone', 'plot-3d': 'kinematics', 'plot-2d-quiver': 'kinematics', 'dyn-msr': 'kinematics', 'dyn-orbit-plot': 'kinematics', 'plot-imf': 'imf', 'plot-completeness': 'imf' };
  // ================================================================

  // ---------- 1. space for toolbar, title and legend ----------
  const plain = (s) => String(s || '').replace(/<[^>]*>/g, '');
  const textW = (s, size) => plain(s).length * size * CFG.CHAR_W;
  function wrapText(s, size, width) {
    const lines = []; let line = '';
    for (const w of String(s || '').split(' ')) { const t = line ? line + ' ' + w : w; if (line && textW(t, size) > width) { lines.push(line); line = w; } else line = t; }
    return lines.concat(line);
  }
  function arrange(width, height, traces, layout) {
    const out = { ...layout }, m = { l: 55, r: 25, t: 40, b: 58, ...(layout.margin || {}) };
    const title = typeof layout.title === 'string' ? { text: layout.title } : { ...(layout.title || {}) }, size = (title.font && title.font.size) || 13, bar = CFG.TOOLBAR_H * (width < CFG.TOOLBAR_MIN ? 2 : 1);
    const oneRow = textW(title.text, size) <= width - m.l - CFG.TOOLBAR_W, lines = oneRow ? [title.text || ''] : wrapText(title.text, size, width - 24);
    out.title = { ...title, text: lines.join('<br>'), xref: 'container', yref: 'container', x: 0, y: 1, xanchor: 'left', yanchor: 'top', pad: { l: oneRow ? m.l : 12, t: oneRow ? 9 : bar + 4 + (lines.length > 1 ? size : 0) } };
    m.t = oneRow ? 40 : Math.round(bar + 14 + lines.length * size * 1.3);
    const named = (traces || []).filter(t => t && t.showlegend !== false && t.name), shown = layout.showlegend !== false && (layout.showlegend === true ? named.length > 0 : named.length > 1);
    if (shown) {
      const L = layout.legend || {}, fs = (L.font && L.font.size) || 11, item = Math.max(...named.map(t => Math.max(...String(t.name).split('<br>').map(q => textW(q, fs))))) + 46;
      if (width < CFG.NARROW_PX || item > width * CFG.LEGEND_MAX_FRAC) {
        const perRow = Math.max(1, Math.floor((width - m.l - m.r) / item)), rows = perRow > 1 ? Math.ceil(named.length / perRow) : named.reduce((n, t) => n + String(t.name).split('<br>').length, 0);
        const h = rows * (fs * 1.3 + 5) + 8, gap = layout.scene ? 6 : 58;       // 58 px: tick labels + axis title
        m.b = Math.round(gap + h + 6);
        out.legend = { ...L, orientation: 'h', x: 0, xanchor: 'left', y: -gap / Math.max(80, height - m.t - m.b), yanchor: 'top' };
      } else out.legend = { ...L, orientation: 'v', x: 1.02, xanchor: 'left', y: 1, yanchor: 'top' };
    }
    out.margin = m;
    out.modebar = { orientation: 'h', bgcolor: 'rgba(0,0,0,0)', color: 'rgba(229,231,235,0.75)', activecolor: '#00d4ff', ...(layout.modebar || {}) };
    return out;
  }
  const drawn = new Map();                    // element -> width it was arranged for
  function draw(target, traces, layout, config) {
    const el = typeof target === 'string' ? document.getElementById(target) : target, w = el.clientWidth || 600;
    drawn.set(el, w);
    const fs = ((layout.legend || {}).font || {}).size || 11, room = w - 80;                  // phone: long legend names on two lines
    traces = traces.map(t => (t.name && w < CFG.NARROW_PX && textW(t.name, fs) > room ? { ...t, name: wrapText(t.name, fs, room).join('<br>') } : t));
    const before = ((el.layout || {}).legend || {}).orientation, a = arrange(w, layout.height || el.clientHeight || 400, traces, layout), done = root.Plotly.react(el, traces, a, config);
    // Plotly 2.27 places a legend that has just moved (beside -> below) with the plot size of the drawing before: place it once more
    return a.legend && before && before !== a.legend.orientation ? Promise.resolve(done).then(() => root.Plotly.relayout(el, { 'legend.y': a.legend.y })) : done;
  }
  function rearrange() {                      // window or phone turned: same plots, new space
    for (const [el, w] of drawn) {
      if (!el.isConnected) { drawn.delete(el); continue; }
      const now = el.clientWidth;
      if (!now || Math.abs(now - w) < 8 || !el.layout) continue;
      const title = { ...(el.layout.title || {}), text: String((el.layout.title || {}).text || '').replace(/<br>/g, ' ') };
      const a = arrange(now, el.layout.height || el.clientHeight || 400, el.data, { ...el.layout, title, margin: { ...el.layout.margin, t: undefined, b: 58 } });
      drawn.set(el, now);
      root.Plotly.relayout(el, { title: a.title, margin: a.margin, ...(a.legend ? { legend: a.legend } : {}) });
    }
  }

  // ---------- 2. picture for a paper: white background, colours dark enough ----------
  const parseColor = (c) => {
    let x = String(c).trim().toLowerCase(), k;
    x = { white: '#ffffff', black: '#000000', gold: '#ffd700', cyan: '#00ffff', yellow: '#ffff00' }[x] || x;
    if ((k = /^#([0-9a-f]{3})$/.exec(x))) x = '#' + [...k[1]].map(v => v + v).join('');
    if ((k = /^#([0-9a-f]{6})/.exec(x))) return [0, 2, 4].map(i => parseInt(k[1].slice(i, i + 2), 16)).concat(1);
    if ((k = /^rgba?\(([^)]+)\)/.exec(x))) { const v = k[1].split(',').map(Number); return [v[0], v[1], v[2], v[3] === undefined ? 1 : v[3]]; }
    return null;
  };
  const contrastOnWhite = (rgb) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 1.05 / (0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]) + 0.05); };
  function inkOnWhite(c) {                    // same hue, darker until it can be seen on white; light greys and white become dark grey
    if (Array.isArray(c)) return c.map(inkOnWhite);
    if (CFG.PAPER_SWAP[c]) return CFG.PAPER_SWAP[c];
    const p = typeof c === 'string' ? parseColor(c) : null;
    if (!p || p[3] === 0 || contrastOnWhite(p) >= CFG.MIN_CONTRAST) return c;
    let v = p.slice(0, 3);
    if (Math.max(...v) - Math.min(...v) < 30) v = parseColor(CFG.PAPER_AXIS).slice(0, 3);
    else while (contrastOnWhite(v) < CFG.MIN_CONTRAST) v = v.map(q => q * 0.95);
    return `rgba(${v.map(Math.round).join(',')},${p[3]})`;
  }
  const recolor = (o, keys) => { const r = { ...o }; for (const k of keys) if (r[k] !== undefined) r[k] = inkOnWhite(r[k]); return r; };
  function paperTrace(t) {
    const r = { ...t };
    if (t.marker) { r.marker = recolor(t.marker, ['color']); if (t.marker.line) r.marker.line = recolor(t.marker.line, ['color']); }
    for (const k of ['line', 'error_x', 'error_y', 'error_z', 'textfont']) if (t[k]) r[k] = recolor(t[k], ['color']);
    return r;
  }
  function paperLayout(l) {
    const r = JSON.parse(JSON.stringify(l)), ink = CFG.PAPER_INK, font = (f) => ({ ...(f || {}), color: ink });
    r.paper_bgcolor = r.plot_bgcolor = '#ffffff'; r.font = font(r.font);
    const axis = (a) => { a.gridcolor = CFG.PAPER_GRID; a.zerolinecolor = '#d1d5db'; a.linecolor = CFG.PAPER_AXIS; a.color = ink; if (a.tickfont) a.tickfont = font(a.tickfont); if (a.title && a.title.font) a.title.font = font(a.title.font); };
    if (r.title && typeof r.title === 'object') r.title.font = font(r.title.font);
    for (const k of Object.keys(r)) if (/^[xy]axis\d*$/.test(k)) axis(r[k]);
    if (r.scene) { r.scene.bgcolor = '#ffffff'; for (const k of ['xaxis', 'yaxis', 'zaxis']) if (r.scene[k]) axis(r.scene[k]); }
    if (r.legend) { r.legend.bgcolor = 'rgba(255,255,255,0.9)'; r.legend.bordercolor = '#d1d5db'; r.legend.font = font(r.legend.font); }
    for (const a of r.annotations || []) { a.font = font(a.font); if (a.arrowcolor) a.arrowcolor = inkOnWhite(a.arrowcolor); if (a.bgcolor) a.bgcolor = 'rgba(255,255,255,0.9)'; }
    for (const q of r.shapes || []) if (q.line) q.line.color = inkOnWhite(q.line.color);
    return r;
  }
  function exportFigure(gd, white) {
    if (white) return { data: gd.data.map(paperTrace), layout: paperLayout(gd.layout) };
    return { data: gd.data, layout: { ...JSON.parse(JSON.stringify(gd.layout)), paper_bgcolor: CFG.DARK_BG } };
  }

  // ---------- 3. download ----------
  function fileName(gd, white, ext) {
    let src = root.rawFileName || '';
    try { const t = taskSources[TASK[gd.id]]; if (t && t.mode === 'custom' && t.customLabel) src = t.customLabel; } catch (e) { /* page state of app.js not available */ }
    const cluster = String(src).replace(/\.[a-z0-9]+$/i, '').replace(/(_DR\d)?_raw$/i, '').replace(/[^\w.-]+/g, '_') || 'StarNest';
    return `${cluster}_${FILE_NAMES[gd.id] || gd.id || 'plot'}${white ? '' : '_dark'}.${ext}`;
  }
  const say = (msg, type) => { if (typeof showToast === 'function') showToast(msg, type); };
  const hasData = (gd) => (gd.data || []).some(t => ((t.x && t.x.length) || (t.y && t.y.length)));
  async function save(gd, format, white) {
    const w = gd._fullLayout.width, h = gd._fullLayout.height, name = fileName(gd, white, format);
    const scale = format === 'svg' ? 1 : Math.min(CFG.PNG_SCALE[1], Math.max(CFG.PNG_SCALE[0], Math.ceil(CFG.PNG_MIN_WIDTH / w)));
    try {
      const url = await root.Plotly.toImage(exportFigure(gd, white), { format, width: w, height: h, scale }), cut = url.indexOf(','), head = url.slice(0, cut), body = url.slice(cut + 1);
      const bytes = /;base64$/.test(head) ? Uint8Array.from(atob(body), ch => ch.charCodeAt(0)) : decodeURIComponent(body);
      const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([bytes], { type: format === 'svg' ? 'image/svg+xml' : 'image/png' })); a.download = name;
      document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 10000);
      say(`Saved ${name}`, 'success');
    } catch (e) { say(`The picture could not be made: ${e.message || e}`, 'error'); }
  }
  let menu = null, anchor = null;
  const place = () => {                       // the menu stays under its button while the page scrolls
    if (!menu || !anchor.isConnected) { closeMenu(); return; }
    const r = anchor.getBoundingClientRect(), w = menu.offsetWidth, h = menu.offsetHeight, H = root.innerHeight;
    if (r.bottom < 0 || r.top > H) { closeMenu(); return; }
    menu.style.left = Math.max(8, Math.min(r.right - w, document.documentElement.clientWidth - w - 8)) + 'px';
    menu.style.top = (r.bottom + 6 + h > H && r.top - 6 - h > 0 ? r.top - 6 - h : r.bottom + 6) + 'px';
  };
  const closeMenu = () => { if (menu) { menu.remove(); menu = null; document.removeEventListener('pointerdown', outside, true); document.removeEventListener('keydown', onKey, true); root.removeEventListener('scroll', place, true); } };
  const outside = (e) => { if (menu && !menu.contains(e.target)) closeMenu(); };
  const onKey = (e) => { if (e.key === 'Escape') closeMenu(); };
  function openMenu(gd, ev) {
    const again = menu && menu.dataset.plot === gd.id; closeMenu(); if (again) return;
    if (!hasData(gd)) { say('This plot is still empty: run this step first.', 'warning'); return; }
    menu = document.createElement('div'); menu.className = 'plot-dl-menu'; menu.dataset.plot = gd.id; menu.setAttribute('role', 'menu'); menu.setAttribute('aria-label', 'Download this plot');
    for (const [label, note, format, white] of [['PNG, white background', 'for papers and slides', 'png', true], ['PNG, dark background', 'as on the screen', 'png', false], ['SVG, white background', 'vector, sharp at any size', 'svg', true]]) {
      const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'menuitem'); b.innerHTML = `<b>${label}</b><span>${note}</span>`;
      b.addEventListener('click', () => { closeMenu(); save(gd, format, white); }); menu.appendChild(b);
    }
    document.body.appendChild(menu);
    anchor = (ev && ev.currentTarget && ev.currentTarget.getBoundingClientRect ? ev.currentTarget : null) || gd.querySelector('.modebar-btn[data-title="Download image"]') || gd;
    place();
    menu.querySelector('button').focus({ preventScroll: true });
    document.addEventListener('pointerdown', outside, true); document.addEventListener('keydown', onKey, true); root.addEventListener('scroll', place, true);
  }
  const downloadButton = { name: 'Download image', title: 'Download image', icon: { width: 24, height: 24, path: 'M11 2h2v10.2l3.6-3.6L18 10l-6 6-6-6 1.4-1.4 3.6 3.6V2zM3 15h2.4v4.6h13.2V15H21v7H3z' }, click: openMenu };

  if (root.addEventListener) { let timer = null; root.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(rearrange, 250); }); }
  root.StarnestPlot = { CFG, arrange, draw, rearrange, exportFigure, inkOnWhite, contrastOnWhite, parseColor, fileName, save, downloadButton };
})(typeof window !== 'undefined' ? window : globalThis);
