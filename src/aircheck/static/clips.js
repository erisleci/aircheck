// Clip Studio interactivity: approximate live preview, frame picking, nudges,
// caption row editing, boundary snap, SSE streaming chat assistant, gallery polling,
// copy buttons, Web Share API, and Telegram send feedback.

const studio = document.getElementById('clips-studio');
const editor = document.getElementById('clips-editor');
const assistant = document.getElementById('clips-assistant');

// ---- Helpers ----------------------------------------------------------------

function parseClockMs(raw) {
  const txt = String(raw || '').trim();
  if (!txt) return null;
  const parts = txt.split(':').map(Number);
  if (!parts.length || parts.length > 3 || parts.some((n) => !Number.isFinite(n) || n < 0)) {
    return null;
  }
  let sec = 0;
  for (const n of parts) sec = sec * 60 + n;
  return Math.round(sec * 1000);
}

function formatMs(ms) {
  const clamped = Math.max(0, Math.round(ms));
  const totalSec = Math.floor(clamped / 1000);
  const remMs = clamped % 1000;
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  const pad2 = (n) => String(n).padStart(2, '0');
  return `${pad2(h)}:${pad2(m)}:${pad2(s)}.${String(remMs).padStart(3, '0')}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

// ---- Responsive <=760px tabs ------------------------------------------------

const mobileTabs = document.querySelectorAll('[data-mobile-tab]');
const gallerySection = document.getElementById('clips-gallery');
for (const btn of mobileTabs) {
  btn.addEventListener('click', () => {
    const target = btn.dataset.mobileTab;
    for (const b of mobileTabs) {
      b.setAttribute('aria-selected', String(b === btn));
    }
    if (studio) studio.dataset.mobilePanel = target;
    if (gallerySection) {
      gallerySection.classList.toggle('is-mobile-open', target === 'saved');
    }
  });
}

// ---- Inline lightbox player for saved & chat clip cards ---------------------

const playerDialog = document.getElementById('clips-player-dialog');
const playerVideo = document.getElementById('clips-player-video');
const playerTitle = document.getElementById('clips-player-title');
const playerEdit = document.getElementById('clips-player-edit');
const playerDownload = document.getElementById('clips-player-download');
const playerClose = document.getElementById('clips-player-close');

function openClipPlayer({ videoUrl, coverUrl, name, downloadUrl, editUrl }) {
  if (!playerDialog || !playerVideo || !videoUrl) return false;
  if (playerTitle) playerTitle.textContent = name || 'Clip preview';
  if (playerEdit) {
    playerEdit.href = editUrl || '/clips';
    playerEdit.hidden = !editUrl;
  }
  if (playerDownload) {
    playerDownload.href = downloadUrl || videoUrl;
    playerDownload.hidden = !downloadUrl;
  }
  playerVideo.poster = coverUrl || '';
  playerVideo.src = videoUrl;
  playerDialog.showModal();
  playerVideo.play().catch(() => {});
  return true;
}

function closeClipPlayer() {
  if (!playerDialog) return;
  if (playerVideo) {
    playerVideo.pause();
    playerVideo.removeAttribute('src');
    playerVideo.load();
  }
  if (playerDialog.open) playerDialog.close();
}

playerClose?.addEventListener('click', closeClipPlayer);
playerDialog?.addEventListener('close', () => {
  if (playerVideo) {
    playerVideo.pause();
    playerVideo.removeAttribute('src');
    playerVideo.load();
  }
});
playerDialog?.addEventListener('click', (e) => {
  if (e.target === playerDialog) closeClipPlayer();
});

document.addEventListener('click', (e) => {
  const trigger = e.target.closest('[data-watch-clip]');
  if (!trigger || !playerDialog || typeof playerDialog.showModal !== 'function') return;
  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
  const videoUrl = trigger.dataset.videoUrl || trigger.getAttribute('href');
  if (!videoUrl) return;
  e.preventDefault();
  openClipPlayer({
    videoUrl,
    coverUrl: trigger.dataset.coverUrl || '',
    name: trigger.dataset.clipName || 'Clip preview',
    downloadUrl: trigger.dataset.downloadUrl || '',
    editUrl: trigger.dataset.editUrl || '',
  });
});

// ---- Preview mode switch (Approximate vs Rendered MP4) ----------------------

for (const btn of document.querySelectorAll('[data-preview-mode]')) {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.previewMode;
    for (const b of document.querySelectorAll('[data-preview-mode]')) {
      b.classList.toggle('is-active', b === btn);
    }
    for (const pane of document.querySelectorAll('[data-preview-pane]')) {
      pane.hidden = pane.dataset.previewPane !== mode;
    }
  });
}

// ---- Live approximate editor preview & timing -------------------------------

const startInput = document.getElementById('clip-start');
const endInput = document.getElementById('clip-end');
const durOut = document.getElementById('clip-duration-out');
const aspectSel = document.getElementById('clip-aspect');
const framingSel = document.getElementById('clip-framing');
const cropWrap = document.getElementById('clip-crop-wrap');
const cropInput = document.getElementById('clip-crop-x');
const cropVal = document.getElementById('clip-crop-val');
const titleInput = document.getElementById('clip-title-overlay');
const burnInput = document.getElementById('clip-burn-captions');
const stage = document.getElementById('clips-live-stage');
const stageTitle = document.getElementById('clips-stage-title');
const stageCaption = document.getElementById('clips-stage-caption');
const stageImg = document.getElementById('clips-stage-img');
const stageBg = stage?.querySelector('.clips-stage-bg');

function updateDurationDisplay() {
  if (!startInput || !endInput || !durOut) return;
  const s = parseClockMs(startInput.value);
  const e = parseClockMs(endInput.value);
  if (s === null || e === null) {
    durOut.textContent = 'Invalid timestamp (use HH:MM:SS.mmm)';
    return;
  }
  const d = (e - s) / 1000;
  if (d < 1 || d > 120) {
    durOut.textContent = `Length: ${d.toFixed(1)}s (must be 1–120s)`;
  } else {
    durOut.textContent = `Length: ${d.toFixed(1)}s`;
  }
}

function updateLivePreview() {
  if (!stage) return;
  if (aspectSel) {
    for (const cls of [...stage.classList]) {
      if (cls.startsWith('aspect-')) stage.classList.remove(cls);
    }
    stage.classList.add(`aspect-${aspectSel.value.replace(':', '-')}`);
  }
  if (framingSel) {
    for (const cls of [...stage.classList]) {
      if (cls.startsWith('framing-')) stage.classList.remove(cls);
    }
    stage.classList.add(`framing-${framingSel.value}`);
    if (cropWrap) cropWrap.hidden = framingSel.value !== 'crop';
  }
  if (cropInput) {
    const pct = Math.round(Number(cropInput.value) * 100);
    stage.style.setProperty('--crop-x', `${pct}%`);
    if (cropVal) cropVal.textContent = `${pct}%`;
  }
  if (stageTitle && titleInput) {
    stageTitle.textContent = titleInput.value.trim();
  }
  if (stageCaption && burnInput) {
    const firstCap = document.querySelector('#clip-caption-rows .cap-text')?.value?.trim() || '';
    stageCaption.textContent = firstCap;
    stageCaption.hidden = !burnInput.checked || !firstCap;
  }
}

startInput?.addEventListener('input', updateDurationDisplay);
endInput?.addEventListener('input', updateDurationDisplay);
aspectSel?.addEventListener('change', updateLivePreview);
framingSel?.addEventListener('change', updateLivePreview);
cropInput?.addEventListener('input', updateLivePreview);
titleInput?.addEventListener('input', updateLivePreview);
burnInput?.addEventListener('change', updateLivePreview);
updateDurationDisplay();
updateLivePreview();

// Nudge buttons (±1s, ±0.1s)
for (const row of document.querySelectorAll('[data-nudge-target]')) {
  const input = document.getElementById(row.dataset.nudgeTarget);
  if (!input) continue;
  row.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-nudge]');
    if (!btn) return;
    const cur = parseClockMs(input.value) ?? 0;
    const next = Math.max(0, cur + Number(btn.dataset.nudge));
    input.value = formatMs(next);
    updateDurationDisplay();
  });
}

// Frame strip click -> set In or Out + update preview image
document.getElementById('clips-frame-strip')?.addEventListener('click', (e) => {
  const btn = e.target.closest('[data-frame-ms]');
  if (!btn) return;
  const ms = Number(btn.dataset.frameMs);
  const edge = document.querySelector('input[name="_pick_edge"]:checked')?.value || 'start';
  const target = edge === 'end' ? endInput : startInput;
  if (target) {
    target.value = formatMs(ms);
    updateDurationDisplay();
  }
  const url = btn.dataset.frameUrl;
  if (url) {
    if (stageImg) stageImg.src = url;
    if (stageBg) stageBg.style.backgroundImage = `url('${url}')`;
  }
});

// Movie picker change -> fetch audio streams dynamically
const copySel = document.getElementById('clip-copy-select');
const audioSel = document.getElementById('clip-audio-select');
copySel?.addEventListener('change', async () => {
  const cid = copySel.value;
  if (!cid) return;
  if (editor) editor.dataset.activeCopyId = cid;
  const newDraftCopy = document.querySelector('[data-new-draft-copy]');
  if (newDraftCopy) newDraftCopy.value = cid;
  try {
    const r = await fetch(`/clips/movies/${cid}`, { headers: { Accept: 'application/json' } });
    if (!r.ok) return;
    const info = await r.json();
    if (audioSel && Array.isArray(info.audio_streams)) {
      audioSel.textContent = '';
      for (const a of info.audio_streams) {
        const opt = document.createElement('option');
        opt.value = String(a.pos);
        opt.textContent = a.label || `Track ${a.pos + 1}`;
        audioSel.append(opt);
      }
    }
  } catch {
    // Keep existing options if offline
  }
});

// ---- Caption rows serialization ---------------------------------------------

const capRowsContainer = document.getElementById('clip-caption-rows');
const capJsonInput = document.getElementById('clip-captions-json');
const editForm = document.getElementById('clips-edit-form');

function serializeCaptions() {
  if (!capRowsContainer || !capJsonInput) return;
  const list = [];
  for (const row of capRowsContainer.querySelectorAll('[data-caption-row]')) {
    const s = Number(row.querySelector('.cap-start')?.value || 0);
    const e = Number(row.querySelector('.cap-end')?.value || 0);
    const t = (row.querySelector('.cap-text')?.value || '').trim();
    if (t && e > s) list.push({ start_ms: Math.round(s), end_ms: Math.round(e), text: t });
  }
  capJsonInput.value = JSON.stringify(list);
}

document.getElementById('clip-add-caption')?.addEventListener('click', () => {
  if (!capRowsContainer) return;
  const rows = capRowsContainer.querySelectorAll('[data-caption-row]');
  const lastEnd = rows.length
    ? Number(rows[rows.length - 1].querySelector('.cap-end')?.value || 0)
    : 0;
  const row = el('div', 'clips-caption-row');
  row.dataset.captionRow = '';
  const sIn = el('input', 'cap-start');
  sIn.type = 'number';
  sIn.min = '0';
  sIn.step = '50';
  sIn.value = String(lastEnd);
  sIn.setAttribute('aria-label', 'Start ms');
  const eIn = el('input', 'cap-end');
  eIn.type = 'number';
  eIn.min = '100';
  eIn.step = '50';
  eIn.value = String(lastEnd + 2000);
  eIn.setAttribute('aria-label', 'End ms');
  const tIn = el('input', 'cap-text');
  tIn.type = 'text';
  tIn.maxLength = 180;
  tIn.placeholder = 'Albanian caption line…';
  tIn.setAttribute('aria-label', 'Caption text');
  const del = el('button', 'plain cap-del', '×');
  del.type = 'button';
  del.setAttribute('aria-label', 'Remove row');
  row.append(sIn, eIn, tIn, del);
  capRowsContainer.append(row);
  tIn.focus();
  serializeCaptions();
  updateLivePreview();
});

capRowsContainer?.addEventListener('click', (e) => {
  const del = e.target.closest('.cap-del');
  if (!del) return;
  del.closest('[data-caption-row]')?.remove();
  serializeCaptions();
  updateLivePreview();
});
capRowsContainer?.addEventListener('input', () => {
  serializeCaptions();
  updateLivePreview();
});
editForm?.addEventListener('submit', serializeCaptions);

// ---- Boundary snapping ------------------------------------------------------

const snapBtn = document.getElementById('clip-snap-btn');
const snapResult = document.getElementById('clip-snap-result');
snapBtn?.addEventListener('click', async () => {
  const url = snapBtn.dataset.snapUrl;
  if (!url) return;
  snapBtn.disabled = true;
  if (snapResult) snapResult.textContent = 'Scanning silence & scene cuts…';
  try {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({
        start: startInput?.value || '',
        end: endInput?.value || '',
      }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Snap failed');
    if (startInput && data.proposed_start_clock) startInput.value = data.proposed_start_clock;
    if (endInput && data.proposed_end_clock) endInput.value = data.proposed_end_clock;
    updateDurationDisplay();
    if (snapResult) {
      snapResult.textContent = `In: ${data.start_reason}; Out: ${data.end_reason}`;
    }
  } catch (err) {
    if (snapResult) snapResult.textContent = err.message || 'Could not snap boundaries';
  } finally {
    snapBtn.disabled = false;
  }
});

// ---- Copy captions & Web Share API ------------------------------------------

const shareFeedback = document.getElementById('clips-share-feedback');
function flashShare(msg) {
  if (!shareFeedback) return;
  shareFeedback.textContent = msg;
  setTimeout(() => {
    if (shareFeedback.textContent === msg) shareFeedback.textContent = '';
  }, 3500);
}

for (const btn of document.querySelectorAll('[data-copy-caption]')) {
  btn.addEventListener('click', async () => {
    const lang = btn.dataset.copyCaption;
    const text = (document.getElementById(`clip-social-${lang}`)?.value || '').trim();
    const tags = (document.getElementById('clip-hashtags')?.value || '').trim();
    const full = [text, tags].filter(Boolean).join('\n\n');
    if (!full) {
      flashShare('Nothing to copy yet.');
      return;
    }
    try {
      await navigator.clipboard.writeText(full);
      flashShare(lang === 'sq' ? 'Copied Albanian caption.' : 'Copied English caption.');
    } catch {
      flashShare('Clipboard permission denied.');
    }
  });
}

const webShareBtn = document.getElementById('clip-web-share');
if (webShareBtn && typeof navigator !== 'undefined' && typeof navigator.share === 'function') {
  webShareBtn.hidden = false;
  webShareBtn.addEventListener('click', async () => {
    const url = webShareBtn.dataset.shareUrl;
    const title = webShareBtn.dataset.shareTitle || 'Clip';
    const caption = (document.getElementById('clip-social-sq')?.value || '').trim();
    webShareBtn.disabled = true;
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error('Could not fetch rendered MP4');
      const blob = await resp.blob();
      const file = new File([blob], `${title.replace(/[^a-z0-9]+/gi, '-').toLowerCase() || 'clip'}.mp4`, {
        type: 'video/mp4',
      });
      if (navigator.canShare && navigator.canShare({ files: [file] })) {
        await navigator.share({ title, text: caption, files: [file] });
      } else {
        await navigator.share({ title, text: caption, url: location.href });
      }
      flashShare('Shared.');
    } catch (err) {
      if (err?.name !== 'AbortError') flashShare(err?.message || 'Share cancelled.');
    } finally {
      webShareBtn.disabled = false;
    }
  });
}

// ---- Session switcher -------------------------------------------------------

document.getElementById('clips-session-picker')?.addEventListener('change', (e) => {
  const sid = e.target.value;
  if (!sid) return;
  const params = new URLSearchParams(location.search);
  params.set('session', sid);
  location.href = `/clips?${params.toString()}`;
});

// ---- ChatGPT Scene Assistant SSE streaming ----------------------------------

const chatForm = document.getElementById('clips-chat-form');
const chatInput = document.getElementById('clips-chat-input');
const chatLog = document.getElementById('clips-chat-log');
const chatSend = document.getElementById('clips-chat-send');
const chatStatus = document.getElementById('clips-chat-status');

function scrollChatBottom() {
  if (chatLog) chatLog.scrollTop = chatLog.scrollHeight;
}

function appendChatMessage(role, text = '') {
  const wrap = el('div', `clips-msg is-${role}`);
  const body = el('div', 'clips-msg-body', text);
  wrap.append(body);
  chatLog?.append(wrap);
  scrollChatBottom();
  return body;
}

function appendMovieChips(data) {
  const movies = data?.movies || [];
  if (!movies.length || !chatLog) return;
  const box = el('div', 'clips-chat-cards');
  for (const m of movies.slice(0, 6)) {
    const chip = el('button', 'clips-movie-chip');
    chip.type = 'button';
    const rating = m.vote_average ? ` · ★ ${m.vote_average}` : '';
    chip.textContent = `${m.display_title}${rating}`;
    chip.addEventListener('click', () => {
      if (copySel) {
        copySel.value = String(m.copy_id);
        copySel.dispatchEvent(new Event('change'));
      }
      if (editor) editor.dataset.activeCopyId = String(m.copy_id);
    });
    box.append(chip);
  }
  chatLog.append(box);
  scrollChatBottom();
}

function appendFrameCards(data) {
  const frames = data?.frames || [];
  if (!frames.length || !chatLog) return;
  const box = el('div', 'clips-chat-frames');
  for (const f of frames) {
    const btn = el('button', 'clips-frame-btn');
    btn.type = 'button';
    const img = document.createElement('img');
    img.src = f.frame_url;
    img.alt = f.label || '';
    img.loading = 'lazy';
    const lbl = el('span', '', f.label || '');
    btn.append(img, lbl);
    btn.addEventListener('click', () => {
      if (startInput) {
        startInput.value = formatMs(f.at_ms);
        updateDurationDisplay();
      }
    });
    box.append(btn);
  }
  chatLog.append(box);
  scrollChatBottom();
}

function appendInlineClipCard(clip) {
  if (!clip || !chatLog) return;
  const card = el('div', 'clips-chat-clip-card');
  const title = el('strong', '', clip.name || `Clip #${clip.id}`);
  const meta = el(
    'small',
    'muted',
    `${clip.source_title || ''} · ${clip.aspect} · ${Math.round((clip.duration_ms || 0) / 1000)}s · ${clip.status}`
  );
  const actions = el('div', 'actions');
  if (clip.video_url) {
    const watch = el('a', 'button primary', 'Watch');
    watch.href = clip.video_url;
    watch.dataset.watchClip = String(clip.id);
    watch.dataset.videoUrl = clip.video_url;
    watch.dataset.coverUrl = clip.cover_url || '';
    watch.dataset.clipName = clip.name || `Clip #${clip.id}`;
    watch.dataset.downloadUrl = clip.download_url || '';
    watch.dataset.editUrl = `/clips?clip=${clip.id}&session=${assistant?.dataset.sessionId || ''}`;
    actions.append(watch);
  }
  const open = el('a', clip.video_url ? 'button' : 'button primary', 'Open in editor');
  open.href = `/clips?clip=${clip.id}&session=${assistant?.dataset.sessionId || ''}`;
  actions.append(open);
  if (clip.download_url) {
    const dl = el('a', 'button', 'Download MP4');
    dl.href = clip.download_url;
    actions.append(dl);
  }
  card.append(title, meta, actions);
  chatLog.append(card);
  scrollChatBottom();
  if (clip.status === 'queued' || clip.status === 'rendering' || clip.status === 'transcribing') {
    watchClipId(clip.id);
  }
}

async function sendChatMessage(text) {
  if (!assistant || !chatForm || !chatLog) return;
  const sid = assistant.dataset.sessionId;
  const clean = text.trim();
  if (!clean) return;

  document.getElementById('clips-starters')?.remove();
  appendChatMessage('user', clean);
  if (chatInput) chatInput.value = '';
  if (chatSend) chatSend.disabled = true;
  if (chatStatus) chatStatus.textContent = 'Thinking…';

  let assistantBody = null;
  let assistantBuffer = '';

  const payload = {
    message: clean,
    active_copy_id: editor?.dataset.activeCopyId ? Number(editor.dataset.activeCopyId) : null,
    active_clip_id: editor?.dataset.activeClipId ? Number(editor.dataset.activeClipId) : null,
  };

  try {
    const resp = await fetch(`/clips/chat/sessions/${sid}/turn`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j.detail) detail = j.detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let eventName = 'message';
    let dataLines = [];

    const dispatch = (evName, rawData) => {
      let data = {};
      try {
        data = JSON.parse(rawData);
      } catch {
        return;
      }
      if (evName === 'text' && typeof data.delta === 'string') {
        if (!assistantBody) assistantBody = appendChatMessage('assistant', '');
        assistantBuffer += data.delta;
        assistantBody.textContent = assistantBuffer;
        scrollChatBottom();
      } else if (evName === 'tool') {
        if (data.status === 'running' && chatStatus) {
          chatStatus.textContent = `Running ${data.name}…`;
        } else if (data.status === 'done') {
          const pill = el('div', 'clips-msg is-tool');
          pill.append(el('small', 'muted', data.summary || data.name));
          chatLog.append(pill);
          scrollChatBottom();
        }
      } else if (evName === 'movies') {
        appendMovieChips(data);
      } else if (evName === 'frames') {
        appendFrameCards(data);
      } else if (evName === 'clip') {
        appendInlineClipCard(data);
      } else if (evName === 'error') {
        const errWrap = el('div', 'clips-msg is-error');
        errWrap.append(el('div', 'clips-msg-body', data.message || 'Assistant error'));
        chatLog.append(errWrap);
        scrollChatBottom();
      } else if (evName === 'done') {
        if (chatStatus) chatStatus.textContent = '';
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf('\n')) !== -1) {
        let line = buffer.slice(0, nl);
        buffer = buffer.slice(nl + 1);
        if (line.endsWith('\r')) line = line.slice(0, -1);
        if (line === '') {
          if (dataLines.length) {
            dispatch(eventName, dataLines.join('\n'));
            eventName = 'message';
            dataLines = [];
          }
          continue;
        }
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }
  } catch (err) {
    const errWrap = el('div', 'clips-msg is-error');
    errWrap.append(el('div', 'clips-msg-body', err.message || 'Request failed'));
    chatLog.append(errWrap);
    scrollChatBottom();
  } finally {
    if (chatSend) chatSend.disabled = false;
    if (chatStatus) chatStatus.textContent = '';
  }
}

chatForm?.addEventListener('submit', (e) => {
  e.preventDefault();
  sendChatMessage(chatInput?.value || '');
});

for (const btn of document.querySelectorAll('[data-starter]')) {
  btn.addEventListener('click', () => {
    sendChatMessage(btn.dataset.starter || '');
  });
}

// ---- Status polling for queued / rendering / transcribing clips -------------

const watchedIds = new Set();
const ACTIVE_STATUSES = new Set(['queued', 'rendering', 'transcribing']);

function watchClipId(id) {
  if (!id) return;
  watchedIds.add(Number(id));
  schedulePoll();
}

if (editor?.dataset.activeClipId && ACTIVE_STATUSES.has(editor.dataset.clipStatus || '')) {
  watchedIds.add(Number(editor.dataset.activeClipId));
}
for (const card of document.querySelectorAll('[data-clip-card]')) {
  if (ACTIVE_STATUSES.has(card.dataset.clipStatus || '')) {
    watchedIds.add(Number(card.dataset.clipCard));
  }
}

let pollTimer = null;
function schedulePoll() {
  if (pollTimer || !watchedIds.size) return;
  pollTimer = setTimeout(runPoll, 2500);
}

async function runPoll() {
  pollTimer = null;
  let shouldReload = false;
  for (const id of [...watchedIds]) {
    try {
      const r = await fetch(`/clips/${id}/status`, { headers: { Accept: 'application/json' } });
      if (!r.ok) {
        watchedIds.delete(id);
        continue;
      }
      const { clip } = await r.json();
      if (!ACTIVE_STATUSES.has(clip.status)) {
        watchedIds.delete(id);
        shouldReload = true;
      }
    } catch {
      // retry next tick
    }
  }
  if (shouldReload) {
    location.reload();
    return;
  }
  if (watchedIds.size) schedulePoll();
}

if (watchedIds.size) schedulePoll();
