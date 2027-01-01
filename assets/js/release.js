/* StarNest release.js: Gaia DR3 / DR4 handling on the page. Loaded after app.js and panels.js (uses showToast, localStore, Plotly globals).
   TERMINOLOGY  release = Gaia DR3 (epoch J2016.0, VizieR column names) or DR4 (epoch J2017.5, Archive column names);
                alias = an Archive column name (parallax, pmra, ruwe, ...) mapped to the internal VizieR-style name (Plx, pmRA, RUWE, ...) so the
                in-browser engine can read a DR4 file; epoch = reference epoch of positions and proper motions; per-star parallax bias =
                the DR4 column tentative_parallax_bias, SUBTRACTED from parallax; unreliable = DR4 flag unreliable_astrometry == 1;
                unvetted = star without a quality solution (RUWE missing or Nper == 0), kept only if the error and parallax-S/N cuts pass.
   WORKFLOW     file chosen -> prepare(): detect schema + release from the column names -> refuse a forced release that contradicts the columns ->
                alias the columns -> optionally subtract the per-star bias -> warnings (row cap, missing bias column, approximate engine) ->
                app.js uploads the ORIGINAL file to the Python back end with the same release / plx_correction fields -> show(): badge (release,
                epoch, parallax correction) + warnings + DR4 cut defaults. The Python back end remains the reference; this file mirrors
                starnest/gaia_release.py for the browser-only mode. */
(function () {
  'use strict';

  // ===================== GLOBAL CONFIGURATION =====================
  const CFG = {
    EPOCH: { DR3: 2016.0, DR4: 2017.5 },
    VIZIER_MARKERS: ['Plx', 'e_Plx', 'pmRA', 'RUWE'],
    ARCHIVE_MARKERS: ['parallax', 'parallax_error', 'pmra', 'ruwe'],
    DR4_ONLY: ['tentative_parallax_bias', 'unreliable_astrometry', 'unreliable_g_photometry', 'astrometry_origin', 'ap_origin',
               'radial_velocity_origin', 'extinction_origin'],
    ARCHIVE_TO_INTERNAL: {
      source_id: 'Source', ra: 'RA_ICRS', dec: 'DE_ICRS', parallax: 'Plx', parallax_error: 'e_Plx',
      pmra: 'pmRA', pmra_error: 'e_pmRA', pmdec: 'pmDE', pmdec_error: 'e_pmDE',
      phot_g_mean_mag: 'Gmag', phot_bp_mean_mag: 'BPmag', phot_rp_mean_mag: 'RPmag', bp_rp: 'BP-RP',
      ruwe: 'RUWE', astrometric_gof_al: 'gofAL', visibility_periods_used: 'Nper', radial_velocity: 'RV', radial_velocity_error: 'e_RV'
    },
    BOOL_COLUMNS: ['unreliable_astrometry', 'unreliable_g_photometry'],
    BIAS_COLUMN: 'tentative_parallax_bias',
    ROW_CAPS: [1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000, 500000, 1000000, 3000000],   // n_rows == cap: the query was probably truncated
    PRESETS: {                                    // mirrors starnest/gmm.py QUALITY_BY_RELEASE
      DR3: { ruwe: 1.6, nper: 10, dropUnreliable: false, keepUnvetted: false },
      DR4: { ruwe: 1.4, nper: 19, dropUnreliable: true, keepUnvetted: true }
    },
    G_AXIS_MAX: { DR3: 20, DR4: 21 },             // completeness axis upper limit (DR4 exports reach G ~ 21)
    NOTE_NO_BIAS: 'DR4 parallaxes are used uncorrected: the file has no tentative_parallax_bias column. Re-export with that column; distances read too large by about 2 %.',
    NOTE_BROWSER: 'In-browser engine: approximate, not the published method. It does not apply the "keep unvetted" rule or per-star photometric errors; use the Python back end for DR4 results.',
    COLORS: { DR3: ['#00d4ff', 'rgba(0,212,255,0.14)'], DR4: ['#a78bfa', 'rgba(167,139,250,0.16)'], unknown: ['#fbbf24', 'rgba(251,191,36,0.14)'] }
  };
  // =================================================================

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const SEL = 'w-full bg-white/[0.04] border border-white/[0.08] rounded-lg px-2 py-1.5 text-xs text-white focus:border-accent-cyan/50 focus:outline-none';
  const state = { release: null, epoch: null, correction: 'none', warnings: [], error: null, schema: null, nRows: 0 };

  function backendUp() { return typeof localStore !== 'undefined' && localStore.engine === 'python'; }

  function detect(cols) {
    const has = (c) => cols.includes(c);
    const viz = CFG.VIZIER_MARKERS.every(has), arc = CFG.ARCHIVE_MARKERS.every(has);
    const dr4Only = CFG.DR4_ONLY.filter(has);
    if (viz && !arc) return { schema: 'vizier', release: dr4Only.length ? 'DR4' : 'DR3', dr4Only };      // DR4 + internal names = a table StarNest saved
    if (arc && !viz) return { schema: 'archive', release: dr4Only.length ? 'DR4' : 'DR3', dr4Only };
    return { schema: 'unknown', release: 'unknown', dr4Only };
  }

  // Returns { rows, info, error }. `error` is set when the forced release contradicts the columns (the file is then NOT loaded).
  function prepare(rows, fileName) {
    const cols = rows && rows.length ? Object.keys(rows[0]) : [];
    const d = detect(cols);
    const want = ($('rel-release') || { value: 'auto' }).value;
    const mode = ($('rel-plxcorr') || { value: 'auto' }).value;
    const warnings = [];
    let error = null;
    if (want === 'DR3' && d.dr4Only.length) error = `Release forced to DR3 but the file has DR4-only columns [${d.dr4Only.join(', ')}]. Choose "Auto-detect" or DR4.`;
    else if (want === 'DR4' && d.schema === 'vizier' && !d.dr4Only.length) error = 'Release forced to DR4 but the file uses VizieR DR3 column names (Plx, pmRA, RUWE, ...). Choose "Auto-detect" or DR3.';
    else if (want !== 'auto' && d.schema === 'unknown') warnings.push(`Column names match neither the VizieR nor the Gaia Archive schema; the forced release ${want} cannot be checked.`);
    const release = want === 'auto' ? d.release : want;
    if (release === 'DR4' && d.release === 'DR3' && d.schema === 'archive') warnings.push('Release forced to DR4 but none of the DR4-only columns (tentative_parallax_bias, unreliable_*, *_origin) are present.');
    const info = { release, detected: d.release, schema: d.schema, epoch: CFG.EPOCH[release] || null, correction: 'none', nCorrected: 0, biasMedian: null, warnings, nRows: rows.length, fileName };
    if (error) return { rows, info, error };

    if (d.schema === 'archive') {                       // alias: rename Archive columns in place (a DR3 VizieR file is never touched)
      const pairs = Object.entries(CFG.ARCHIVE_TO_INTERNAL).filter(([a]) => cols.includes(a));
      rows.forEach((r) => { pairs.forEach(([a, b]) => { r[b] = r[a]; delete r[a]; }); });
    }
    CFG.BOOL_COLUMNS.filter((c) => cols.includes(c)).forEach((c) => {
      rows.forEach((r) => { const v = String(r[c]).trim().toLowerCase(); r[c] = v === 'true' || v === '1' ? 1 : (v === 'false' || v === '0' ? 0 : NaN); });
    });
    const saved = cols.includes('Plx_raw');              // saved by StarNest: already corrected, never subtract twice
    if (release === 'DR4' && mode === 'none' && saved) rows.forEach((r) => { if (r.Plx_raw !== '' && Number.isFinite(Number(r.Plx_raw))) r.Plx = Number(r.Plx_raw); });
    if (release === 'DR4' && mode !== 'none') {
      if (!cols.includes(CFG.BIAS_COLUMN)) { warnings.push(CFG.NOTE_NO_BIAS); }
      else {
        const bs = [];
        rows.forEach((r) => {
          const num = (v) => (v === '' || v === null || v === undefined ? NaN : Number(v));   // blank is missing, not 0
          const b = num(r[CFG.BIAS_COLUMN]), p = num(r.Plx);
          if (Number.isFinite(b) && Number.isFinite(p)) { if (!saved) { r.Plx_raw = p; r.Plx = p - b; } bs.push(b); }
        });
        info.correction = 'per_star_bias'; info.nCorrected = bs.length;
        if (bs.length) { bs.sort((x, y) => x - y); info.biasMedian = bs[Math.floor(bs.length / 2)]; }
        const nPlx = rows.filter((r) => r.Plx !== '' && r.Plx !== null && r.Plx !== undefined && Number.isFinite(Number(r.Plx))).length;
        if (nPlx > bs.length) warnings.push(`${nPlx - bs.length} stars have a parallax but no bias value and stay uncorrected.`);
      }
    }
    if (CFG.ROW_CAPS.includes(rows.length)) warnings.push(`The file has exactly ${rows.length} rows, a typical archive / TOP row limit: the cone may be truncated (an arbitrary subset of the sky). Re-export without a row limit.`);
    return { rows, info, error: null };
  }

  function addFormFields(fd) {
    fd.append('release', ($('rel-release') || { value: 'auto' }).value);
    fd.append('plx_correction', ($('rel-plxcorr') || { value: 'auto' }).value);
  }

  // Parameters appended to /run-gmm. A DR3 file sends nothing (the DR3 path stays exactly as before).
  window.starnestQualityParams = function () {
    if (state.release !== 'DR4') return {};
    const dr3cuts = $('rel-preset') && $('rel-preset').value === 'dr3';
    return {
      quality_preset: dr3cuts ? 'dr3' : 'release',
      drop_unreliable: dr3cuts ? false : !!($('rel-drop') && $('rel-drop').checked),
      keep_unvetted: dr3cuts ? false : !!($('rel-keep') && $('rel-keep').checked)
    };
  };

  function setCutDefaults(preset) {                    // only untouched inputs follow the release preset
    const set = (id, v) => { const el = $(id); if (el && !el.dataset.touched) el.value = v; };
    set('input-ruwe', preset.ruwe); set('input-nper', preset.nper);
  }

  function gRange(mags) {
    const m = (mags || []).filter(Number.isFinite);
    if (!m.length) return undefined;
    const top = Math.max(CFG.G_AXIS_MAX[state.release] || CFG.G_AXIS_MAX.DR3, Math.ceil(Math.max(...m)));
    return [Math.floor(Math.min(...m)) - 0.5, top + 0.5];
  }

  function epochText(rel, ep) { return ep ? `J${Number(ep).toFixed(1)}` : 'epoch unknown'; }

  function render() {
    const host = $('rel-status'); if (!host) return;
    if (state.error) {
      host.innerHTML = `<div id="rel-error" class="rounded-lg p-2 text-[11px] border border-red-500/40 bg-red-500/10 text-red-200"><i class="fas fa-triangle-exclamation mr-1"></i>${esc(state.error)}</div>`;
    } else if (!state.release) {
      host.innerHTML = '';
    } else {
      const [fg, bg] = CFG.COLORS[state.release] || CFG.COLORS.unknown;
      const corr = state.release === 'DR4'
        ? (state.correction === 'per_star_bias' ? `parallax: per-star bias${state.biasMedian !== null && state.biasMedian !== undefined ? ` (median ${state.biasMedian.toFixed(3)} mas)` : ''}` : 'parallax: uncorrected')
        : 'parallax: as published';
      const label = state.release === 'unknown' ? 'Release unknown' : `Gaia ${state.release}`;
      host.innerHTML = `<div id="rel-badge" class="rounded-lg px-2.5 py-1.5 text-[11px] font-semibold" style="color:${fg};background:${bg};border:1px solid ${fg}55">` +
        `<i class="fas fa-satellite mr-1"></i>${esc(label)} · epoch ${esc(epochText(state.release, state.epoch))} · ${esc(corr)}</div>` +
        (state.warnings.length ? `<ul id="rel-warnings" class="mt-1.5 space-y-1">${state.warnings.map((w) => `<li class="rounded-lg px-2 py-1 text-[11px] border border-amber-500/40 bg-amber-500/10 text-amber-200"><i class="fas fa-circle-exclamation mr-1"></i>${esc(w)}</li>`).join('')}</ul>` : '');
    }
    const dr4 = state.release === 'DR4';
    ['rel-preset', 'rel-drop', 'rel-keep'].forEach((id) => { const el = $(id); if (el) el.disabled = !dr4; });
    const kin = $('page-kinematics');
    if (kin) {
      let chip = $('epoch-chip');
      if (!chip) { chip = document.createElement('div'); chip.id = 'epoch-chip'; chip.className = 'max-w-7xl mx-auto mb-3 text-[11px] text-gray-400'; kin.insertBefore(chip, kin.firstChild); }
      chip.style.display = state.release ? '' : 'none';
      chip.innerHTML = state.release ? `<i class="fas fa-clock mr-1"></i>Positions and proper motions of this file are at epoch <b>${esc(epochText(state.release, state.epoch))}</b> (Gaia ${esc(state.release)}, ICRS). Compare velocities across releases only for the same cone, and state the epoch.` : '';
    }
  }

  // info = result of prepare() (browser) and/or reply = JSON of /upload-raw (Python back end; it wins where it has a value).
  function show(info, reply) {
    state.error = null;
    state.release = (reply && reply.release) || (info && info.release) || null;
    state.epoch = (reply && reply.epoch) || (info && info.epoch) || null;
    state.correction = (reply && reply.parallax_correction) || (info && info.correction) || 'none';
    state.biasMedian = reply && reply.parallax_bias_median !== undefined && reply.parallax_bias_median !== null ? reply.parallax_bias_median : (info ? info.biasMedian : null);
    state.nRows = (reply && reply.n_rows) || (info && info.nRows) || 0;
    const w = [];
    [(reply && reply.warnings) || [], (info && info.warnings) || []].forEach((list) => list.forEach((x) => { if (x && !w.includes(x)) w.push(x); }));
    if (reply && reply.completeness && Array.isArray(reply.completeness.warnings)) reply.completeness.warnings.forEach((x) => { if (!w.includes(x)) w.push(x); });
    if (!backendUp() && state.release === 'DR4' && !w.includes(CFG.NOTE_BROWSER)) w.push(CFG.NOTE_BROWSER);
    state.warnings = w;
    const preset = CFG.PRESETS[state.release];
    if (preset) {
      setCutDefaults(preset);
      if ($('rel-drop') && !$('rel-drop').dataset.touched) $('rel-drop').checked = preset.dropUnreliable;
      if ($('rel-keep') && !$('rel-keep').dataset.touched) $('rel-keep').checked = preset.keepUnvetted;
    }
    render();
  }

  function showError(msg) { state.error = msg; state.release = null; state.warnings = []; render(); }

  function reload() {                                   // re-run the upload flow of app.js on the file already chosen
    const fi = $('file-raw-data');
    if (fi && ((fi.files && fi.files[0]) || fi._selectedFile)) fi.dispatchEvent(new Event('change'));
  }

  function mount() {
    const host = $('panel-release'); if (!host) return;
    host.innerHTML = `
      <div class="rounded-xl border border-white/[0.08] bg-white/[0.02] p-3 space-y-2">
        <div class="text-xs font-semibold text-gray-300 flex items-center gap-1.5"><i class="fas fa-satellite text-accent-cyan"></i> Gaia release</div>
        <div class="grid grid-cols-2 gap-2">
          <label class="text-[11px] text-gray-400">Release
            <select id="rel-release" class="${SEL}"><option value="auto">Auto-detect</option><option value="DR3">DR3</option><option value="DR4">DR4</option></select></label>
          <label class="text-[11px] text-gray-400">Parallax correction
            <select id="rel-plxcorr" class="${SEL}"><option value="auto">Auto (DR4 bias column)</option><option value="bias_column">Per-star bias</option><option value="none">None</option></select></label>
        </div>
        <div id="rel-status"></div>
        <div class="grid grid-cols-2 gap-2">
          <label class="text-[11px] text-gray-400">DR4 cuts
            <select id="rel-preset" class="${SEL}" disabled><option value="release">DR4 preset</option><option value="dr3">DR3-equivalent</option></select></label>
          <div class="text-[11px] text-gray-400 space-y-1 pt-0.5">
            <label class="flex items-center gap-1.5"><input id="rel-drop" type="checkbox" disabled> drop unreliable</label>
            <label class="flex items-center gap-1.5"><input id="rel-keep" type="checkbox" disabled> keep unvetted</label>
          </div>
        </div>
      </div>`;
    ['input-ruwe', 'input-nper'].forEach((id) => { const el = $(id); if (el) el.addEventListener('input', () => { el.dataset.touched = '1'; }); });
    ['rel-drop', 'rel-keep'].forEach((id) => { const el = $(id); if (el) el.addEventListener('change', () => { el.dataset.touched = '1'; }); });
    $('rel-release').addEventListener('change', reload);
    $('rel-plxcorr').addEventListener('change', reload);
    $('rel-preset').addEventListener('change', () => {   // DR3-equivalent cuts also reset the visible RUWE / Nper to the DR3 values
      const p = CFG.PRESETS[$('rel-preset').value === 'dr3' ? 'DR3' : 'DR4'];
      ['input-ruwe', 'input-nper'].forEach((id) => { const el = $(id); if (el) delete el.dataset.touched; });
      setCutDefaults(p);
    });
    render();
  }

  window.StarnestRelease = { prepare, addFormFields, show, showError, gRange, current: () => ({ ...state }), CFG };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount); else mount();
})();
