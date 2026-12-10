const $ = id => document.getElementById(id);
const evaluation = document.body.dataset.eval === '1';
const app = document.body.dataset.app === '1';
const modelNames = new Map([['clipstral', 'Clipstral'], ['gemma', 'EmbeddingGemma 2']]);
const sourceNames = {folder: 'フォルダ', drive: 'Google ドライブ', photos: 'Google フォト'};
const modelName = key => modelNames.get(key) ?? key;
const photoName = row => row.filename || row.location || row.id;
const thumbnail = row => /^\/?thumbs\/[a-f0-9]+\.jpg$/.test(row.thumbnail) ? '/' + row.thumbnail.replace(/^\//, '') : '';
const takenDate = row => row.taken_at?.match(/^\d{4}[:-]\d{2}[:-]\d{2}(?=$|[T ])/)?.[0].replace(/[:-]/g, '.');
const takenTime = row => row.taken_at?.match(/^\d{4}[:-]\d{2}[:-]\d{2}[T ](\d{2}:\d{2})/)?.[1];

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, action) {
  const node = element('button', text);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}

function storageRead(key, fallback) {
  try { return JSON.parse(localStorage.getItem('photosearch.' + key)) ?? fallback; }
  catch { return fallback; }
}

function storageWrite(key, value) {
  try { localStorage.setItem('photosearch.' + key, JSON.stringify(value)); }
  catch { /* The current browser session still works without storage. */ }
}

function jsonPost(body) {
  return {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
}

async function responseError(response) {
  const data = await response.json().catch(() => null);
  return Error(data?.error || '応答を読み込めませんでした（HTTP ' + response.status + '）');
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

let models = new Map();
let knownModels = [];
let view = null;
let searchView = null;
let activeRequest = null;
let maxTop = Infinity;
let defaultModel = '';
let sourceList = '';
let visibleColumns = [];
let visibleCards = [];
let shiftAnchor = null;
let previewEntry = null;
let savingLabel = false;
let resultOrder = storageRead('result-order', 'album') === 'rank' ? 'rank' : 'album';
const savedSelection = storageRead('selection', []);
const selection = new Map((Array.isArray(savedSelection) ? savedSelection : [])
  .filter(entry => typeof entry?.row?.id === 'string' && entry.context)
  .map(entry => [entry.row.id, entry]));

function setOptions(select, keys, fallback = '') {
  const previous = select.value;
  select.replaceChildren(...keys.map(key => new Option(key ? modelName(key) : '自動', key)));
  if (keys.includes(previous)) select.value = previous;
  else if (keys.includes(fallback)) select.value = fallback;
}

function updateModelOptions() {
  const keys = [...models.values()].filter(model => model.enabled && model.generation).map(model => model.name);
  const available = keys.length ? keys : knownModels;
  const signature = JSON.stringify(available);
  if ($('model').dataset.options !== signature) {
    $('model').dataset.options = signature;
    setOptions($('model'), available.length ? available : [''], defaultModel);
  }
  const alternatives = available.filter(key => key !== $('model').value);
  if ($('second-model').dataset.options !== JSON.stringify(alternatives)) {
    $('second-model').dataset.options = JSON.stringify(alternatives);
    setOptions($('second-model'), alternatives);
  }
  $('compare').disabled = available.length < 2;
  if ($('compare').disabled) $('compare').checked = false;
  $('comparison').hidden = !$('compare').checked;
}

function refreshSimilarOptions(model) {
  const available = [...models.values()].filter(item => item.enabled && item.generation).map(item => item.name);
  setOptions($('similar-model'), [...new Set([model, ...(available.length ? available : knownModels)])]);
  $('similar-model').value = model;
}

function setQueries(items) {
  const previous = $('queries').value;
  $('queries').replaceChildren(new Option('選択してください', ''), ...items.map(item => new Option(item, item)));
  if (items.includes(previous)) $('queries').value = previous;
}

function showError(error) {
  $('status').textContent = error.message;
}

function startSearch(text = $('query').value.trim()) {
  if (!text) {
    $('status').textContent = '検索文を入力してください。';
    $('query').focus();
    return;
  }
  const model = $('model').value;
  const second = $('compare').checked ? $('second-model').value : '';
  const keys = second ? [model, second] : [model];
  view = searchView = {kind: 'search', text, keys, limit: Number($('top').value),
    columns: keys.filter(Boolean).map(key => ({model: key, rows: []})),
    errors: [], labels: new Set(), more: false};
  const url = new URL(location.href);
  url.searchParams.set('q', text);
  history.replaceState(null, '', url);
  loadResults(view);
}

function startSimilar(entry, model = entry.model) {
  if ($('preview').open) $('preview').close();
  refreshSimilarOptions(model);
  view = {kind: 'similar', origin: entry, text: entry.text, keys: [model], limit: Number($('top').value),
    columns: [{model, rows: []}], errors: [], labels: new Set(), more: false};
  loadResults(view);
}

function backToSearch() {
  activeRequest?.abort();
  view = searchView;
  if (view?.loading) view.loading = false;
  if (view && view.filters !== searchFilters().toString()) reloadFilteredResults();
  else renderResults();
  $('status').focus();
}

function searchFilters() {
  const params = new URLSearchParams();
  for (const id of ['source', 'folder', 'date-from', 'date-to']) {
    if (!$(id).disabled && $(id).value) params.set(id.replace('-', '_'), $(id).value);
  }
  const count = [...params.keys()].length;
  $('view-options').querySelector('summary').textContent = '絞り込みと表示' + (count ? '（条件 ' + count + ' つ）' : '');
  if (count) $('view-options').open = true;
  return params;
}

function fetchResults(target, model, signal) {
  const params = new URLSearchParams(target.filters);
  params.set('top', target.limit);
  if (model) params.set('model', model);
  if (target.kind === 'search') params.set('q', target.text);
  else params.set('id', target.origin.row.id);
  return api('/api/' + target.kind + '?' + params, {signal});
}

async function loadResults(target) {
  activeRequest?.abort();
  const controller = new AbortController();
  activeRequest = controller;
  target.filters = searchFilters().toString();
  target.loading = true;
  target.errors = [];
  renderResults();
  const replies = await Promise.allSettled(target.keys.map(key => fetchResults(target, key, controller.signal)));
  if (controller.signal.aborted || view !== target) return;
  const columns = [];
  for (const [index, reply] of replies.entries()) {
    if (reply.status === 'rejected') {
      const key = target.keys[index];
      target.errors.push((key ? modelName(key) + ' · ' : '') + reply.reason.message);
      const oldColumn = target.columns.find(column => column.model === key);
      if (oldColumn) columns.push(oldColumn);
      continue;
    }
    if (reply.value.labels) target.labels = new Set(reply.value.labels);
    for (const [model, rows] of Object.entries(reply.value.results)) {
      columns.push({model, rows, more: reply.value.has_more?.[model] === true});
      if (!knownModels.includes(model)) knownModels.push(model);
    }
  }
  target.columns = columns;
  target.more = columns.some(column => column.more);
  target.loading = false;
  activeRequest = null;
  updateModelOptions();
  renderResults();
}

function reloadFilteredResults() {
  $('folder').disabled = Boolean($('source').value && $('source').value !== 'folder');
  if (!view) return renderResults();
  view.limit = Number($('top').value);
  view.columns = [];
  view.more = false;
  loadResults(view);
}

function modelInfo(model, full = false) {
  if (!model) return full ? '索引の枚数・世代は取得できません' : '';
  // Result headings stay short; the generation hash belongs in the settings panel.
  if (!full) return '索引 ' + model.count + ' 枚' + (model.reselect_pending ? ' · 選び直し待ち ' + model.reselect_pending + ' 枚' : '');
  return '索引 ' + model.count + ' 枚 · 世代 ' + (model.generation || '未作成') +
    ' · 選び直し待ち ' + model.reselect_pending + ' 枚';
}

function resultSections(rows, grouped) {
  const ranked = [...rows].sort((a, b) => a.rank - b.rank);
  if (!grouped) return [{rows: ranked}];
  const groups = new Map();
  for (const row of ranked) {
    const date = takenDate(row) ?? '撮影日なし';
    const root = row.source === 'folder' && row.location?.includes('/') ? row.location.split('/')[0] : '';
    const place = root || sourceNames[row.source] || row.source;
    const key = JSON.stringify([date, row.source, root ? (row.folder_id || root) : row.folder_id]);
    if (!groups.has(key)) groups.set(key, {place, date, rows: []});
    groups.get(key).rows.push(row);
  }
  return [...groups.values()];
}

function renderResults() {
  const columns = view?.columns ?? [];
  const comparison = view?.kind === 'search' && (view.keys.length > 1 || columns.length > 1);
  const order = $('result-order');
  order.disabled = comparison;
  order.value = comparison ? 'rank' : resultOrder;
  $('results').classList.toggle('compare', comparison);
  $('results').replaceChildren();
  $('similar-bar').hidden = view?.kind !== 'similar';
  if (view?.kind === 'similar') {
    const {row} = view.origin;
    const url = thumbnail(row);
    $('similar-origin').hidden = !url;
    if (url) $('similar-origin').src = url;
    $('similar-origin').alt = photoName(row);
  }
  visibleCards = [];
  shiftAnchor = null;
  visibleColumns = columns.map(({model, rows}) => {
    const groups = resultSections(rows, !comparison && order.value === 'album');
    const entries = groups.flatMap(group => group.rows.map(row => ({row, model, text: view.text})));
    const section = element('section');
    const heading = element('header', undefined, 'column-heading');
    const info = element('small');
    info.dataset.model = model;
    info.textContent = modelInfo(models.get(model));
    heading.append(element('h2', modelName(model)), info, element('small', entries.length + ' / ' + rows.length + ' 件'));
    section.append(heading);
    let offset = 0;
    for (const group of groups) {
      const gallery = element('div', undefined, 'gallery');
      gallery.append(...group.rows.map((_, index) => makeCard(entries[offset + index], entries, offset + index)));
      offset += group.rows.length;
      if (group.place) {
        const album = element('section', undefined, 'album');
        const title = element('h3', undefined, 'album-heading');
        title.append(element('span', group.place), element('small',
          group.date + ' ・ ' + group.rows.length + ' 枚 ・ 最高 ' + group.rows[0].rank + ' 位'));
        album.append(title, gallery);
        section.append(album);
      } else {
        section.append(gallery);
      }
    }
    $('results').append(section);
    return entries;
  });
  applyLayout();
  syncSelection();
  const total = visibleCards.length;
  const headings = view?.kind === 'search' ? '「' + view.text + '」 · ' : '';
  const issues = [...(view?.errors ?? [])];
  if ($('date-from').value && $('date-to').value && $('date-from').value > $('date-to').value) {
    issues.unshift('撮影日の開始日は終了日以前を指定してください。');
  }
  const count = total + ' 件を表示（取得 ' + columns.reduce((sum, column) => sum + column.rows.length, 0) + ' 件）';
  $('status').textContent = !view ? (issues[0] || '検索文を入力してください。') :
    [view.loading ? '検索中…' : headings + count, ...issues].join(' ');
  $('more').hidden = !view?.more || view.limit >= maxTop;
  $('more').disabled = Boolean(view?.loading);
}

function sourceLink(row) {
  const [source, id] = row.id.split(/:(.*)/s);
  let url;
  if (source === 'photos' && id) url = 'https://photos.google.com/lr/photo/' + encodeURIComponent(id);
  if (source === 'drive' && id) {
    url = 'https://drive.google.com/open?id=' + encodeURIComponent(id);
    try {
      const supplied = new URL(row.web_view_link);
      if (supplied.protocol === 'https:' && supplied.hostname === 'drive.google.com') url = supplied.href;
    } catch { /* The Drive ID can also open the photo. */ }
  }
  if (!url) return null;
  const link = $(source + '-link').content.firstElementChild.cloneNode(true);
  link.href = url;
  return link;
}

function selectCheck(entry, entries, index) {
  const box = element('input');
  box.type = 'checkbox';
  box.setAttribute('aria-label', photoName(entry.row) + 'を選ぶ');
  box.onclick = event => {
    const range = event.shiftKey && shiftAnchor?.entries === entries;
    const [first, last] = range ? [Math.min(index, shiftAnchor.index), Math.max(index, shiftAnchor.index)] : [index, index];
    changeSelection(entries.slice(first, last + 1), box.checked);
    shiftAnchor = {entries, index};
  };
  return box;
}

function makeCard(entry, entries, index) {
  const {row} = entry;
  const figure = element('figure');
  if (row.rank === 1) figure.className = 'first-place';
  const imageUrl = thumbnail(row);
  const open = button('', () => openPreview(entries, index));
  open.className = 'photo';
  open.setAttribute('aria-label', photoName(row) + 'を大きく見る');
  open.disabled = !imageUrl;
  if (imageUrl) {
    const image = element('img');
    image.alt = photoName(row);
    image.loading = 'lazy';
    image.addEventListener('load', () => {
      if (image.naturalHeight) figure.style.setProperty('--ratio', image.naturalWidth / image.naturalHeight);
    });
    image.addEventListener('error', () => { open.textContent = '縮小版なし'; open.disabled = true; });
    image.src = imageUrl;
    open.append(image);
  } else {
    open.textContent = '縮小版なし';
  }
  const caption = element('figcaption');
  const print = element('div', undefined, 'print-caption');
  print.append(element('strong', row.rank + ' 位', 'rank'), element('span', takenTime(row) || '時刻なし', 'muted'));
  const details = [takenDate(row) || '撮影日なし', sourceNames[row.source] || row.source, '類似度 ' + row.score.toFixed(4)];
  // Keep the print caption to rank and time; the rest is in the tooltip and the preview.
  figure.title = photoName(row) + '\n' + details.join(' · ');
  caption.append(print);
  const actions = element('div', undefined, 'line card-actions');
  const label = element('label', undefined, 'check');
  const check = selectCheck(entry, entries, index);
  label.append(check, ' 選ぶ');
  actions.append(label, button('似た写真', () => startSimilar(entry)));
  const link = sourceLink(row);
  if (link) actions.append(link);
  caption.append(actions);
  let correct;
  if (evaluation && view.kind === 'search') {
    const search = view;
    correct = button('正解にする', () => saveLabel(search, row.id, correct));
    caption.append(correct);
  }
  if (app && row.source === 'photos') {
    const remove = $('photos-remove').content.firstElementChild.cloneNode(true);
    remove.onclick = () => removePhoto(entry, remove);
    caption.append(remove);
  }
  figure.append(open, caption);
  visibleCards.push({figure, check, correct, entry, entries, index});
  return figure;
}

function applyLayout() {
  for (const gallery of $('results').querySelectorAll('.gallery')) {
    gallery.classList.toggle('justified', $('layout').value === 'justified');
    gallery.style.setProperty('--tile', $('tile-size').value + 'rem');
  }
}

function markCorrectCards() {
  for (const {correct, entry} of visibleCards) {
    if (!correct) continue;
    const isCorrect = view.labels.has(entry.row.id);
    correct.setAttribute('aria-pressed', String(isCorrect));
    correct.textContent = isCorrect ? '✓ 正解' : '正解にする';
    correct.disabled = savingLabel;
  }
}

async function saveLabel(search, id, control) {
  if (savingLabel) return;
  savingLabel = true;
  markCorrectCards();
  try {
    search.labels = new Set(await api('/api/labels', jsonPost({
      query: search.text, id, selected: !search.labels.has(id)
    })));
    if (searchView !== search && searchView?.text === search.text) searchView.labels = search.labels;
  } catch (error) { showError(error); }
  finally {
    savingLabel = false;
    markCorrectCards();
    if (control.isConnected) control.focus();
  }
}

function syncSelection() {
  for (const {figure, check, entry} of visibleCards) {
    check.checked = selection.has(entry.row.id);
    figure.dataset.selected = String(check.checked);
  }
  if (previewEntry) $('preview-select').checked = selection.has(previewEntry.row.id);
  $('select-all').disabled = !visibleCards.some(({entry}) => !selection.has(entry.row.id));
  $('clear-selection').disabled = $('export-open').disabled = !selection.size;
  markCorrectCards();
}

function renderTray() {
  const items = [...selection.values()].map(entry => {
    const item = element('li', undefined, 'tray-item');
    const {row, context} = entry;
    item.title = [photoName(row), modelName(context.model), context.query].filter(Boolean).join(' · ');
    const url = thumbnail(row);
    if (url) {
      const image = element('img');
      image.alt = photoName(row);
      image.loading = 'lazy';
      image.src = url;
      item.append(image);
    }
    const remove = button('×', () => {
      const index = [...selection.keys()].indexOf(row.id);
      changeSelection([entry], false);
      const buttons = $('tray-items').querySelectorAll('button');
      (buttons[Math.min(index, buttons.length - 1)] ?? $('query')).focus();
    });
    remove.setAttribute('aria-label', photoName(row) + 'を選択から外す');
    item.append(remove);
    return item;
  });
  $('tray-items').replaceChildren(...items);
  $('selected-count').textContent = selection.size + ' 枚';
  document.querySelector('.tray').dataset.empty = String(selection.size === 0);
  syncSelection();
}

function changeSelection(entries, checked) {
  for (const {row, model, text} of entries) {
    if (!checked) selection.delete(row.id);
    else if (!selection.has(row.id)) selection.set(row.id, {row, context: {query: text, model, score: row.score}});
  }
  persistSelection();
}

function persistSelection() {
  storageWrite('selection', [...selection.values()]);
  renderTray();
}

async function removePhoto(entry, control) {
  control.disabled = true;
  try {
    await api('/api/photos/remove', jsonPost({id: entry.row.id}));
    changeSelection([entry], false);
    if (searchView && searchView !== view) {
      for (const column of searchView.columns) column.rows = column.rows.filter(row => row.id !== entry.row.id);
    }
    if (view?.origin?.row.id === entry.row.id) backToSearch();
    if (view) loadResults(view);
    refreshIndex();
  } catch (error) { showError(error); }
  finally { control.disabled = false; }
}

let previewIndex = 0;
let previewEntries = [];
let pointerStart = null;

function openPreview(entries, index) {
  previewEntries = entries.filter(entry => thumbnail(entry.row));
  previewIndex = previewEntries.indexOf(entries[index]);
  if (previewIndex < 0) return;
  renderPreview();
  $('preview').showModal();
}

function renderPreview() {
  previewEntry = previewEntries[previewIndex];
  const {row} = previewEntry;
  $('preview-title').textContent = photoName(row);
  $('preview-photo').src = thumbnail(row);
  $('preview-photo').alt = photoName(row);
  $('preview-meta').textContent = [
    (previewIndex + 1) + ' / ' + previewEntries.length,
    row.taken_at || '撮影日なし', sourceNames[row.source] || row.source, row.location
  ].filter(Boolean).join(' · ');
  $('previous').disabled = previewIndex === 0;
  $('next').disabled = previewIndex === previewEntries.length - 1;
  $('preview-select').checked = selection.has(row.id);
  $('preview-link').replaceChildren(...[sourceLink(row)].filter(Boolean));
}

function movePreview(delta) {
  const index = previewIndex + delta;
  if (index >= 0 && index < previewEntries.length) {
    previewIndex = index;
    renderPreview();
  }
}

function applyTheme() {
  document.documentElement.dataset.theme = $('theme').value;
  storageWrite('theme', $('theme').value);
  document.querySelector('meta[name="theme-color"]').content =
    getComputedStyle(document.body).backgroundColor;
}

let refreshing = false;
let openingPicker = false;

function renderPicker(picker) {
  if (!$('photos-pick') || openingPicker) return;
  const {state, done, total, added, videos, skipped, error} = picker ?? {};
  $('photos-pick').disabled = ['waiting', 'importing'].includes(state);
  const messages = {
    waiting: 'Google フォトで写真の選択を待っています…',
    importing: '索引に追加中 ' + done + '/' + total + ' 枚',
    done: '索引に ' + added + ' 枚追加 · 動画 ' + videos + ' 件をスキップ' +
      (skipped ? ' · 読み込めない写真 ' + skipped + ' 枚。' + (error || '') : ''),
    failed: 'Google フォトの取り込みに失敗しました。' + (error || '')
  };
  if (state && $('photos-status').textContent !== messages[state]) $('photos-status').textContent = messages[state] || '';
}

async function refreshIndex() {
  if (!app || refreshing) return;
  refreshing = true;
  try {
    const data = await api('/api/status');
    maxTop = data.search_max_top ?? Infinity;
    defaultModel = data.default_model ?? '';
    if (view?.limit >= maxTop) $('more').hidden = true;
    const progress = data.progress ? ' · 更新中 ' + data.progress.join('/') : '';
    const message = '索引 ' + data.count + ' 枚' + progress + (data.error ? ' · ' + data.error : '');
    if ($('index-status').textContent !== message) $('index-status').textContent = message;
    $('model-hint').hidden = data.count > 0;
    models = new Map((data.models ?? []).map(model => [model.name, model]));
    $('model-status').replaceChildren(...[...models.values()].map(model =>
      element('li', modelName(model.name) + ' · ' + (model.enabled ? '' : '無効 · ') + modelInfo(model, true))));
    updateModelOptions();
    for (const node of $('results').querySelectorAll('.column-heading [data-model]')) {
      node.textContent = modelInfo(models.get(node.dataset.model));
    }
    renderPicker(data.picker);
  } catch (error) { $('index-status').textContent = error.message; }
  finally { refreshing = false; }
}

async function refreshSources() {
  try {
    const {folders, drive, photos} = await api('/api/sources');
    const local = location.hostname === '127.0.0.1';
    const selected = $('folder').value;
    const signature = JSON.stringify(folders);
    if (sourceList !== signature) {
      sourceList = signature;
      $('folder').replaceChildren(new Option('すべて', ''), ...folders.map(({id, name}) => new Option(name, id)));
      $('folder').value = folders.some(({id}) => id === selected) ? selected : '';
      $('source-folders').replaceChildren(...folders.map(({id, name, path_hint, count}) => {
        const item = element('li', (path_hint || name) + ' · ' + count + ' 枚');
        if (local) item.append(' ', button('外す', () => changeFolder('/remove', {id})));
        return item;
      }));
      if (selected && !$('folder').value) reloadFilteredResults();
    }
    $('folder-add').hidden = !local;
    $('drive-login').hidden = !local || !drive.enabled || drive.signed_in;
    $('drive-source-status').textContent = 'Google ドライブ · ' + sourceStatus(drive);
    $('photos-source-status').textContent = 'Google フォト · ' + sourceStatus(photos);
    if (drive.signed_in && $('source-status').dataset.driveWaiting) {
      delete $('source-status').dataset.driveWaiting;
      $('source-status').textContent = 'Google ドライブにログインしました。';
    }
  } catch (error) { $('source-status').textContent = error.message; }
}

function sourceStatus(source) {
  return (source.enabled ? (source.signed_in ? 'ログイン済み' : '未ログイン') : '無効') +
    ' · ' + source.count + ' 枚';
}

async function changeFolder(suffix, body) {
  try {
    await api('/api/sources/folders' + suffix, jsonPost(body));
    if (!suffix) $('folder-path').value = '';
    $('source-status').textContent = suffix ? 'フォルダを索引から外しました。' : 'フォルダを追加し、索引の更新を依頼しました。';
    const previousRequest = activeRequest;
    await refreshSources();
    if (suffix && previousRequest === activeRequest) reloadFilteredResults();
    refreshIndex();
  } catch (error) { $('source-status').textContent = error.message; }
}

async function openDriveLogin() {
  const tab = window.open('about:blank', '_blank');
  if (!tab) {
    $('source-status').textContent = 'ポップアップを許可してから、もう一度ログインしてください。';
    return;
  }
  tab.opener = null;
  const status = $('source-status');
  try {
    const {authorization_url} = await api('/api/sources/drive/login', jsonPost({}));
    const url = new URL(authorization_url);
    if (url.origin !== 'https://accounts.google.com') throw Error('Google ドライブの URL が正しくありません');
    status.dataset.driveWaiting = '1';
    status.textContent = 'Google ドライブのログインを待っています…';
    tab.location.replace(url.href);
    setTimeout(() => {
      if (!status.dataset.driveWaiting) return;
      delete status.dataset.driveWaiting;
      status.textContent = 'Google ドライブのログインを確認できませんでした。';
    }, 180000);
  } catch (error) {
    tab.close();
    status.textContent = error.message;
  }
}

async function openPicker() {
  const tab = window.open('about:blank', '_blank');
  if (!tab) {
    $('photos-status').textContent = 'ポップアップを許可してから、もう一度選んでください。';
    return;
  }
  tab.opener = null;
  openingPicker = $('photos-pick').disabled = true;
  $('photos-status').textContent = 'Google フォトを開いています…';
  try {
    const page = tab.document;
    const viewport = page.createElement('meta');
    viewport.name = 'viewport';
    viewport.content = 'width=device-width, initial-scale=1';
    page.head.append(viewport);
    const colors = getComputedStyle(document.body);
    for (const name of ['backgroundColor', 'color', 'fontFamily', 'lineHeight']) {
      page.body.style[name] = colors[name];
    }
    const panel = $('picker-waiting').content.cloneNode(true);
    const settingsStyle = getComputedStyle($('settings'));
    panel.firstElementChild.style.backgroundColor = settingsStyle.backgroundColor;
    panel.firstElementChild.style.borderColor = settingsStyle.borderTopColor;
    page.title = 'Google フォト';
    page.documentElement.lang = 'ja';
    page.body.append(panel);
    const {pickerUri} = await api('/api/photos/pick', jsonPost({}));
    const picker = new URL(pickerUri);
    if (picker.protocol !== 'https:' || picker.hostname !== 'photos.google.com') throw Error('Google フォトの URL が正しくありません');
    picker.pathname = picker.pathname.replace(/\/$/, '') + $('photos-status').dataset.autoclose;
    tab.location.replace(picker.href);
  } catch (error) {
    tab.close();
    $('photos-status').textContent = error.message;
    $('photos-pick').disabled = false;
  } finally {
    openingPicker = false;
    refreshIndex();
  }
}

async function uploadPhotos(event) {
  event.preventDefault();
  const files = $('files');
  const send = $('upload').querySelector('button');
  const chosen = [...files.files];
  files.disabled = send.disabled = true;
  let sent = 0;
  const failures = [];
  for (const [index, file] of chosen.entries()) {
    $('upload-status').textContent = '写真を送信中 ' + (index + 1) + '/' + chosen.length;
    try {
      const response = await fetch('/api/upload', {method: 'POST', body: file});
      if (!response.ok) throw await responseError(response);
      sent++;
    } catch (error) { failures.push(file.name + '（' + error.message + '）'); }
  }
  $('upload-status').textContent = sent + '/' + chosen.length + ' 枚を送信しました' +
    (failures.length ? '。' + failures.join('、') : '');
  files.value = '';
  files.disabled = send.disabled = false;
  refreshIndex();
}

function downloadZip(value) {
  const url = new URL(value, location.origin);
  if (url.origin !== location.origin || url.pathname !== '/api/export.zip/download') {
    throw Error('ZIP のダウンロード URL が正しくありません。');
  }
  const link = element('a');
  link.href = url.href;
  link.referrerPolicy = 'same-origin';
  document.body.append(link);
  link.click();
  link.remove();
}

async function exportPhotos(event) {
  event.preventDefault();
  if (!selection.size || $('export-submit').disabled) return;
  const form = new FormData(event.currentTarget);
  const name = form.get('export-name').trim();
  if (!name) {
    $('export-status').textContent = '書き出し先の名前を入力してください。';
    return;
  }
  const zip = form.get('destination') === 'zip';
  const request = {
    ids: [...selection.keys()], name, size: form.get('size'), naming: form.get('naming'),
    manifest: form.has('manifest'),
    context: Object.fromEntries([...selection].map(([id, entry]) => [id, entry.context]))
  };
  $('export-submit').disabled = true;
  $('export-status').textContent = '書き出し中…';
  $('export-skips').replaceChildren();
  $('export-skips').hidden = true;
  try {
    const response = await fetch(zip ? '/api/export.zip/ticket' : '/api/export', jsonPost(request));
    if (!response.ok) {
      const error = await responseError(response);
      if (response.status === 404 || (response.status === 400 && error.message === '検索文は1行で入力してください（2000文字以内）')) {
        throw Error('このサーバーでは書き出しを利用できません。書き出し API がある版を起動してください。');
      }
      throw error;
    }
    const data = await response.json();
    if (zip) {
      downloadZip(data.download_url);
      $('export-status').textContent = request.ids.length + ' 枚の ZIP のダウンロードを開始しました。';
    } else {
      $('export-status').textContent = data.count + ' 枚を書き出しました · ' + data.folder +
        (data.skipped.length ? ' · スキップ ' + data.skipped.length + ' 枚' : '');
      $('export-skips').append(...data.skipped.map(({id, reason}) =>
        element('li', (selection.has(id) ? photoName(selection.get(id).row) : id) + ' · ' + reason)));
      $('export-skips').hidden = !data.skipped.length;
    }
  } catch (error) {
    $('export-status').textContent = '書き出しに失敗しました。' + error.message;
  } finally { $('export-submit').disabled = false; }
}

$('search').onsubmit = event => { event.preventDefault(); startSearch(); };
$('queries').onchange = () => {
  if ($('queries').value) {
    $('query').value = $('queries').value;
    startSearch();
  }
};
$('add').onclick = async () => {
  try {
    const text = $('query').value.trim();
    setQueries(await api('/api/queries', jsonPost({query: text})));
    $('queries').value = text;
  } catch (error) { showError(error); }
};
if (evaluation) api('/api/queries').then(setQueries).catch(showError);
$('model').onchange = () => {
  updateModelOptions();
  if (view?.kind === 'search') startSearch(view.text);
};
$('compare').onchange = () => {
  $('comparison').hidden = !$('compare').checked;
  if (view?.kind === 'search') startSearch(view.text);
};
$('second-model').onchange = () => { if (view?.kind === 'search') startSearch(view.text); };
$('top').onchange = () => {
  if (view?.kind === 'search') startSearch(view.text);
  if (view?.kind === 'similar') startSimilar(view.origin, view.keys[0]);
};
$('similar-model').onchange = () => startSimilar(view.origin, $('similar-model').value);
$('back').onclick = backToSearch;
$('more').onclick = () => {
  view.limit += Number($('top').value);
  loadResults(view).then(() => { if ($('more').hidden && document.activeElement === document.body) $('status').focus(); });
};
$('filters').onchange = reloadFilteredResults;
$('clear-filters').onclick = () => {
  for (const id of ['source', 'folder', 'date-from', 'date-to']) $(id).value = '';
  reloadFilteredResults();
};
$('layout').onchange = applyLayout;
$('tile-size').oninput = applyLayout;
$('result-order').value = resultOrder;
$('result-order').onchange = () => {
  resultOrder = $('result-order').value;
  storageWrite('result-order', resultOrder);
  renderResults();
};
$('settings-open').onclick = () => $('settings').showModal();

const darkMode = matchMedia('(prefers-color-scheme: dark)');
$('theme').value = storageRead('theme', 'system');
if (!$('theme').value) $('theme').value = 'system';
$('theme').onchange = applyTheme;
darkMode.addEventListener('change', applyTheme);
applyTheme();

if (app) {
  $('photos-pick')?.addEventListener('click', openPicker);
  $('folder-add').onsubmit = event => {
    event.preventDefault();
    changeFolder('', {path: $('folder-path').value});
  };
  $('drive-login').onclick = openDriveLogin;
  $('upload').onsubmit = uploadPhotos;
  refreshIndex().then(() => {
    // Open a search from the address bar (?q=…&model=…), e.g. a bookmark.
    const params = new URLSearchParams(location.search);
    const text = params.get('q')?.trim();
    if (!text) return;
    $('query').value = text;
    if (params.get('model') && [...$('model').options].some(option => option.value === params.get('model'))) {
      $('model').value = params.get('model');
    }
    updateModelOptions();
    const second = params.get('compare');
    if (second && !$('compare').disabled && [...$('second-model').options].some(option => option.value === second)) {
      $('compare').checked = true;
      $('second-model').value = second;
      $('comparison').hidden = false;
    }
    startSearch(text);
  });
  refreshSources();
  setInterval(refreshIndex, 2000);
  setInterval(refreshSources, 2000);
}

$('select-all').onclick = () => {
  changeSelection(visibleColumns.flat(), true);
  $('clear-selection').focus();
};
$('clear-selection').onclick = () => {
  selection.clear();
  persistSelection();
  ($('select-all').disabled ? $('query') : $('select-all')).focus();
};
$('export-open').onclick = () => $('export-dialog').showModal();
$('export-form').onsubmit = exportPhotos;
$('export-form').elements.namedItem('destination').onchange = event => {
  $('export-name-label').textContent = event.target.value === 'zip' ? 'ZIP の名前' : 'フォルダ名';
};

$('previous').onclick = () => movePreview(-1);
$('next').onclick = () => movePreview(1);
$('preview-select').onchange = event => changeSelection([previewEntry], event.target.checked);
$('preview-similar').onclick = () => startSimilar(previewEntry);
$('preview').addEventListener('close', () => { previewEntry = pointerStart = null; });
$('preview-photo').addEventListener('pointerdown', event => {
  if (event.pointerType !== 'touch') return;
  pointerStart = {x: event.clientX, y: event.clientY};
});
$('preview-photo').addEventListener('pointercancel', () => { pointerStart = null; });
$('preview-photo').addEventListener('pointerup', event => {
  if (!pointerStart) return;
  const horizontal = event.clientX - pointerStart.x;
  const vertical = event.clientY - pointerStart.y;
  pointerStart = null;
  if (Math.abs(horizontal) > 40 && Math.abs(horizontal) > Math.abs(vertical)) movePreview(horizontal < 0 ? 1 : -1);
});
document.addEventListener('keydown', event => {
  if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey) return;
  const typing = event.target.matches('input:not([type="checkbox"]), select, textarea, [contenteditable="true"]');
  if ($('preview').open) {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      movePreview(event.key === 'ArrowRight' ? 1 : -1);
    } else if (event.key.toLowerCase() === 'x' && !event.repeat) {
      event.preventDefault();
      changeSelection([previewEntry], !selection.has(previewEntry.row.id));
    }
  } else if (!typing && !$('settings').open && !$('export-dialog').open) {
    if (event.key === '/') {
      event.preventDefault();
      $('query').focus();
    } else if (event.key === 'Escape' && view?.kind === 'similar') {
      backToSearch();
    } else if (event.key.toLowerCase() === 'x' && !event.repeat) {
      const card = visibleCards.find(({figure}) => figure.contains(event.target));
      if (card) card.check.click();
    }
  }
});

$('status').tabIndex = -1;
updateModelOptions();
renderTray();
const tray = document.querySelector('.tray');
new ResizeObserver(() => {
  document.documentElement.style.setProperty('--tray-height', tray.offsetHeight + 'px');
}).observe(tray);
