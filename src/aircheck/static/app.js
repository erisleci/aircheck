// Adds to pages that already work without it: confirmations, one submit per form, parts
// that renew by themselves, a stand-in for posters that don't load, one sound at a time
// and keyboard shortcuts.

const dialog = document.getElementById('confirm');
const [cancel, go] = dialog.querySelectorAll('button');
let asked = null; // the form and button waiting for an answer

function ask(form, submitter, source) {
  asked = { form, submitter };
  dialog.querySelector('p').textContent = source.dataset.confirm;
  go.textContent = source.dataset.confirmButton;
  dialog.showModal();
}
cancel.addEventListener('click', () => dialog.close());
dialog.addEventListener('close', () => {
  const back = asked?.submitter;
  asked = null;
  back?.focus();
});
go.addEventListener('click', () => {
  const { form, submitter } = asked;
  dialog.close();
  form.dataset.confirmed = '1';
  form.requestSubmit(submitter);
  delete form.dataset.confirmed;
});

document.addEventListener('submit', (e) => {
  const form = e.target;
  if (e.defaultPrevented || form.method !== 'post') return;
  if (e.submitter?.formMethod === 'get') { // asks for this page again, decides nothing
    if (e.submitter.dataset.swap) {
      e.preventDefault();
      swap(form, e.submitter);
    }
    return;
  }
  if (form.dataset.sent) { // a second click while the first is on its way
    e.preventDefault();
    return;
  }
  // The question may hang on the choice made (an <option>), the button or the whole form.
  const source = [form.querySelector('option:checked[data-confirm]'), e.submitter, form]
    .find((el) => el?.dataset.confirm);
  if (source && !form.dataset.confirmed) {
    e.preventDefault();
    ask(form, e.submitter, source);
    return;
  }
  form.dataset.sent = '1';
  const button = e.submitter;
  if (!button) return;
  button.setAttribute('aria-busy', 'true');
  if (button.dataset.busy) {
    button.dataset.label = button.textContent;
    button.textContent = button.dataset.busy;
  }
});

// A button with data-swap="id" asks for the page again with the form's fields in the
// address. Only that part is renewed, so what's typed or ticked elsewhere stays.
async function swap(form, button) {
  const old = document.getElementById(button.dataset.swap);
  if (old.hasAttribute('aria-busy')) return;
  old.setAttribute('aria-busy', 'true');
  const q = new URLSearchParams(new FormData(form));
  q.append(button.name, button.value);
  const url = `${button.formAction.split(/[?#]/)[0]}?${q}`;
  try {
    const r = await fetch(url);
    const fresh = new DOMParser().parseFromString(await r.text(), 'text/html').getElementById(old.id);
    if (!r.ok || !fresh) throw new Error('no such part');
    old.replaceWith(fresh);
    const same = [...fresh.querySelectorAll('button')]
      .find((b) => b.name === button.name && b.value === button.value && !b.disabled);
    (same ?? fresh.querySelector('[aria-pressed="true"]') ?? fresh.querySelector('button:not([hidden])'))
      ?.focus({ preventScroll: true });
    fresh.dispatchEvent(new Event('swapped', { bubbles: true }));
  } catch {
    location.href = `${url}#${old.id}`;
  }
}

// Coming back with the browser's Back button shows the page as it was left: free it.
window.addEventListener('pageshow', () => {
  for (const form of document.querySelectorAll('form[data-sent]')) delete form.dataset.sent;
  for (const button of document.querySelectorAll('[aria-busy]')) {
    button.removeAttribute('aria-busy');
    if (button.dataset.label) button.textContent = button.dataset.label;
  }
});

// A poster that can't be loaded gives way to the film sign, as when there is none.
const COVERS = 'img.cover';
function noCover(img) {
  const box = document.createElement('span');
  box.className = `${img.className} none`;
  box.append(document.getElementById('no-cover').content.cloneNode(true));
  img.replaceWith(box);
}
document.addEventListener('error', (e) => {
  if (e.target.matches?.(COVERS)) noCover(e.target);
}, true);
for (const img of document.querySelectorAll(COVERS)) {
  if (img.complete && !img.naturalWidth) noCover(img); // failed before this script ran
}

// A strip's frames can fail when several are cut at once: say so, and offer another go.
document.addEventListener('error', (e) => {
  const strip = e.target.closest?.('.frames');
  if (strip) {
    e.target.alt = 'Frame unavailable';
    e.target.dataset.failed = '1';
    const retry = strip.parentElement.querySelector('[data-retry]');
    if (retry) retry.hidden = false;
  } else if (e.target.matches?.('audio') && !e.target.nextElementSibling?.matches('.lost')) {
    e.target.insertAdjacentHTML('afterend', '<small class="bad lost" role="status">Clip unavailable</small>');
  }
}, true);
document.addEventListener('click', (e) => {
  const retry = e.target.closest('[data-retry]');
  if (!retry) return;
  retry.hidden = true;
  for (const img of retry.closest('section').querySelectorAll('img[data-failed]')) {
    delete img.dataset.failed;
    img.alt = '';
    img.src = img.src; // eslint-disable-line no-self-assign
  }
});

// On a phone a review page keeps its search folded away until it's asked for.
document.addEventListener('click', (e) => {
  const button = e.target.closest('[data-unfold]');
  if (!button) return;
  const part = document.getElementById(button.dataset.unfold);
  part.classList.remove('folded');
  button.remove();
  part.querySelector('input[type=search]').focus();
});

// One sound at a time.
document.addEventListener('play', (e) => {
  for (const a of document.querySelectorAll('audio')) if (a !== e.target) a.pause();
}, true);
// A clip button plays its sound in the player it names.
document.addEventListener('click', (e) => {
  const clip = e.target.closest('[data-clip]');
  if (!clip) return;
  e.preventDefault();
  const player = document.getElementById(clip.dataset.player);
  const playing = clip.getAttribute('aria-pressed') === 'true' && !player.paused;
  for (const b of document.querySelectorAll(`[data-player="${clip.dataset.player}"]`)) {
    b.setAttribute('aria-pressed', b === clip);
  }
  if (playing) { player.pause(); return; }
  if (player.getAttribute('src') !== clip.dataset.clip) {
    if (player.nextElementSibling?.matches('.lost')) player.nextElementSibling.remove();
    player.src = clip.dataset.clip;
  }
  player.play().catch(() => {});
});

// Frames side by side: the arrows move along the strip, Space or Enter picks.
document.addEventListener('keydown', (e) => {
  const here = e.target.closest('.frames button');
  if (!here || e.ctrlKey || e.metaKey || e.altKey) return;
  const all = [...here.closest('.frames').querySelectorAll('button')];
  const to = { ArrowLeft: all.indexOf(here) - 1, ArrowRight: all.indexOf(here) + 1, Home: 0, End: all.length - 1 }[e.key];
  if (to === undefined) return;
  e.preventDefault();
  all[to]?.focus();
});

// Letters and digits belong to the element that names them in data-key. A link is
// followed, a player starts or stops, a clip plays; a button that decides only gets the
// focus, so no key accepts, rejects or deletes.
function press(el) {
  if (el.matches('audio')) {
    if (el.paused) el.play().catch(() => {}); else el.pause();
  } else if (el.matches('a, [data-clip]')) {
    el.click();
  } else {
    el.focus();
  }
}
const BUSY = 'input, textarea, select, button, a, summary, audio, video, [contenteditable], [popover]';
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing || e.repeat || e.defaultPrevented) return;
  if (dialog.open || (CSS.supports('selector(:popover-open)') && document.querySelector(':popover-open'))) return;
  // Something in use keeps its keys, except what a shortcut has just put the focus on.
  const busy = e.target.closest(BUSY);
  if (busy && !busy.matches('button[data-key]')) return;
  if (e.key === '/') {
    const find = document.querySelector('[data-find], main input[type=search]');
    if (!find) return;
    e.preventDefault();
    find.focus();
    find.select();
  } else if (e.key === '?') {
    const keys = document.querySelector('.keys');
    keys.open = true;
    keys.querySelector('summary').focus();
  } else if (/^[a-z0-9]$/i.test(e.key)) {
    const el = document.querySelector(`main [data-key="${e.key.toLowerCase()}"]`);
    if (!el) return;
    e.preventDefault();
    press(el);
  }
});
