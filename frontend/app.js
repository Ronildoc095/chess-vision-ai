let bridge = null;
let calibrationPoints = [];
let moveRows = new Map();
let currentMoveCount = 0;
let aiRequestVisible = false;
let lastFen = '';

const $ = (id) => document.getElementById(id);

function toast(title, body, kind = 'success', timeout = 4200) {
  const stack = $('toast-stack');
  const item = document.createElement('div');
  item.className = `toast ${kind}`;
  item.innerHTML = `<div class="toast-title"></div><div class="toast-body"></div>`;
  item.querySelector('.toast-title').textContent = title;
  item.querySelector('.toast-body').textContent = body;
  stack.appendChild(item);
  window.setTimeout(() => item.remove(), timeout);
}

function setReady(text, mode = 'green') {
  const pill = $('ready-pill');
  pill.textContent = text;
  if (mode === 'green') {
    pill.style.color = 'var(--green)';
    pill.style.background = 'var(--green-soft)';
    pill.style.borderColor = '#245d3a';
  } else if (mode === 'amber') {
    pill.style.color = 'var(--amber)';
    pill.style.background = '#2a2110';
    pill.style.borderColor = '#6f571b';
  } else {
    pill.style.color = '#ff8d8d';
    pill.style.background = '#291313';
    pill.style.borderColor = '#6e3030';
  }
}

function setTurn(side) {
  const human = $('player-human');
  const ai = $('player-ai');
  const title = $('turn-title');
  const badge = $('turn-badge');
  if (side === 'white') {
    title.textContent = 'Sua vez — mova uma peça branca';
    badge.textContent = 'SUA VEZ';
    human.classList.add('active');
    ai.classList.remove('active');
  } else {
    title.textContent = 'Aguardando a jogada da IA';
    badge.textContent = 'VEZ DA IA';
    human.classList.remove('active');
    ai.classList.add('active');
  }
}

function setAiPill(online, model = '') {
  const pill = $('ai-pill');
  pill.innerHTML = `<span class="dot ${online ? 'green' : 'red'}"></span>${online ? 'IA ONLINE' : 'IA OFFLINE'}`;
  pill.title = model || '';
  $('ai-live-text').textContent = online ? 'ONLINE' : 'OFFLINE';
}

function setCalibration(active, message = '') {
  $('calibration-layer').classList.toggle('hidden', !active);
  $('board-wrap').classList.toggle('calibrating', !!active);
  if (active) $('calibration-message').textContent = message;
}

function getRenderedImageRect() {
  const img = $('video-feed');
  const box = $('board-wrap');
  if (!img.naturalWidth || !img.naturalHeight) return null;

  const boxRect = box.getBoundingClientRect();
  const imgRatio = img.naturalWidth / img.naturalHeight;
  const boxRatio = boxRect.width / boxRect.height;

  let width = boxRect.width;
  let height = width / imgRatio;
  let left = boxRect.left;
  let top = boxRect.top + (boxRect.height - height) / 2;

  if (height > boxRect.height) {
    height = boxRect.height;
    width = height * imgRatio;
    left = boxRect.left + (boxRect.width - width) / 2;
    top = boxRect.top;
  }

  return { left, top, width, height };
}

function renderCalibrationPoints() {
  const wrap = $('calibration-points');
  wrap.innerHTML = '';
  const box = $('board-wrap');
  const rendered = getRenderedImageRect();
  if (!rendered) return;
  const boxRect = box.getBoundingClientRect();

  calibrationPoints.forEach((p, index) => {
    const el = document.createElement('div');
    el.className = 'calibration-point';
    const x = (p.x / $('video-feed').naturalWidth) * rendered.width + (rendered.left - boxRect.left);
    const y = (p.y / $('video-feed').naturalHeight) * rendered.height + (rendered.top - boxRect.top);
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    el.innerHTML = `<span>${index + 1}</span>`;
    wrap.appendChild(el);
  });
}

function mapPointerToImage(event) {
  const rendered = getRenderedImageRect();
  const img = $('video-feed');
  if (!rendered || !img.naturalWidth || !img.naturalHeight) return null;

  const x = event.clientX;
  const y = event.clientY;
  if (x < rendered.left || x > rendered.left + rendered.width || y < rendered.top || y > rendered.top + rendered.height) {
    return null;
  }

  return {
    x: (x - rendered.left) * (img.naturalWidth / rendered.width),
    y: (y - rendered.top) * (img.naturalHeight / rendered.height),
  };
}

function clearSuggestion() {
  $('ai-thinking').classList.add('hidden');
  $('suggestion').classList.remove('hidden');
  $('ai-piece-icon').textContent = '♟';
  $('ai-piece-name').textContent = 'Aguardando sua jogada';
  $('ai-piece-type').textContent = 'PEÇA DA IA';
  $('ai-san').textContent = '—';
  $('ai-route').textContent = '— → —';
  $('ai-instruction').textContent = 'Depois do seu lance, a IA vai sugerir exatamente como mover a peça.';
  $('ai-reason').textContent = 'A explicação aparecerá aqui.';
}

function showThinking() {
  $('ai-thinking').classList.remove('hidden');
  $('suggestion').classList.add('hidden');
  $('ai-live-text').textContent = 'PENSANDO';
  aiRequestVisible = true;
}

function showSuggestion(payload) {
  $('ai-thinking').classList.add('hidden');
  $('suggestion').classList.remove('hidden');
  $('ai-live-text').textContent = 'PRONTO';
  $('ai-piece-icon').textContent = payload.piece_icon || '♟';
  $('ai-piece-name').textContent = `${payload.piece || 'Peça'} preta`;
  $('ai-piece-type').textContent = 'LANCE RECOMENDADO';
  $('ai-san').textContent = payload.san || '—';
  $('ai-route').textContent = `${payload.from || '—'} → ${payload.to || '—'}`;
  $('ai-instruction').textContent = payload.instruction || `Mova a peça de ${payload.from} para ${payload.to}.`;
  $('ai-reason').textContent = payload.reason || 'A IA selecionou o lance de acordo com a posição atual.';
  aiRequestVisible = true;
}

function addMove(payload) {
  const n = Number(payload.move_number || 1);
  if (!moveRows.has(n)) moveRows.set(n, { white: '', black: '', current: true });
  const row = moveRows.get(n);
  if (payload.side === 'brancas') row.white = payload.san;
  else row.black = payload.san;
  moveRows.forEach((r) => r.current = false);
  row.current = true;

  const body = $('moves-body');
  body.innerHTML = '';
  [...moveRows.entries()].sort((a,b)=>a[0]-b[0]).forEach(([num, r]) => {
    const tr = document.createElement('tr');
    if (r.current) tr.classList.add('current');
    tr.innerHTML = `
      <td>${num}</td>
      <td>${r.white || '<span class="empty">—</span>'}</td>
      <td class="ai-cell">${r.black || '<span class="empty">—</span>'}</td>
    `;
    body.appendChild(tr);
  });
  $('move-count').textContent = `${++currentMoveCount} lance${currentMoveCount === 1 ? '' : 's'}`;
  $('white-count').textContent = [...moveRows.values()].filter(r => r.white).length;
  $('black-count').textContent = [...moveRows.values()].filter(r => r.black).length;
}

function newGameUI() {
  moveRows.clear();
  currentMoveCount = 0;
  $('moves-body').innerHTML = '';
  $('move-count').textContent = '0 lances';
  $('white-count').textContent = '0';
  $('black-count').textContent = '0';
  $('fen-value').textContent = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
  $('motion-value').textContent = '0.0000';
  $('candidate-value').textContent = '—';
  $('status-detail').textContent = 'Coloque as peças na posição inicial.';
  setTurn('white');
  setReady('RECALIBRANDO', 'amber');
  clearSuggestion();
  calibrationPoints = [];
  renderCalibrationPoints();
  setCalibration(true, 'Clique no canto superior esquerdo.');
}

function handleMove(payload) {
  addMove(payload);
  lastFen = payload.fen || lastFen;
  $('fen-value').textContent = lastFen || '—';
  if (payload.side === 'brancas') {
    setTurn('black');
    toast('Seu lance foi registrado', `${payload.san} · a IA está analisando a posição.`);
  } else {
    setTurn('white');
    clearSuggestion();
    toast('Jogada da IA executada', 'Sua vez de jogar com as brancas.');
  }
}

function openConfig() {
  $('config-modal').classList.remove('hidden');
  $('api-key').focus();
}
function closeConfig() { $('config-modal').classList.add('hidden'); }

function initWebChannel() {
  new QWebChannel(qt.webChannelTransport, (channel) => {
    bridge = channel.objects.bridge;

    bridge.frameChanged.connect((data) => {
      const img = $('video-feed');
      img.src = data;
      img.onload = renderCalibrationPoints;
      renderCalibrationPoints();
    });
    bridge.stateChanged.connect((title, detail) => {
      $('status-detail').textContent = detail;
      $('turn-title').textContent = title;
      const lower = title.toLowerCase();
      if (lower.includes('pronto') || lower.includes('registrada')) setReady('PRONTO', 'green');
      else if (lower.includes('pensando') || lower.includes('movimento') || lower.includes('estabil') || lower.includes('calibr')) setReady('PROCESSANDO', 'amber');
      else if (lower.includes('erro')) setReady('ATENÇÃO', 'red');
    });
    bridge.motionChanged.connect((value, threshold, stable) => {
      $('motion-value').textContent = Number(value).toFixed(4) + (stable ? ' · estável' : ' · movimento');
    });
    bridge.candidateChanged.connect((value) => {
      $('candidate-value').textContent = value || '—';
    });
    bridge.calibrationChanged.connect((count, message) => {
      $('calibration-message').textContent = message;
      setCalibration(true, message);
      setReady(`PONTO ${count}/4`, 'amber');
    });
    bridge.calibrationCompleted.connect(() => {
      calibrationPoints = [];
      setCalibration(false);
      setReady('CALIBRANDO', 'amber');
      setTurn('white');
      toast('Calibração concluída', 'A câmera está aprendendo o estado inicial do tabuleiro.');
    });
    bridge.moveDetected.connect((json) => handleMove(JSON.parse(json)));
    bridge.aiThinking.connect(showThinking);
    bridge.aiSuggestion.connect((json) => {
      const payload = JSON.parse(json);
      if (payload.clear) {
        clearSuggestion();
        return;
      }
      showSuggestion(payload);
      setTurn('black');
      toast('A IA escolheu um lance', payload.instruction || `${payload.piece} de ${payload.from} para ${payload.to}.`);
    });
    bridge.aiError.connect((message) => {
      $('ai-thinking').classList.add('hidden');
      $('suggestion').classList.remove('hidden');
      $('ai-live-text').textContent = 'ERRO';
      $('ai-reason').textContent = message;
      toast('Erro da IA', message, 'error', 8000);
    });
    bridge.aiConfigured.connect((online, model) => {
      setAiPill(online, model);
      if (model) $('config-ai').title = `Modelo: ${model}`;
    });
    bridge.pgnSaved.connect((path) => toast('PGN salvo', path));
    bridge.toast.connect((title, body) => toast(title, body));
    bridge.resetCompleted.connect(newGameUI);

    bridge.getAIStatus();
    setCalibration(true, 'Clique no canto superior esquerdo.');
    setReady('PONTO 0/4', 'amber');
    $('status-detail').textContent = 'Selecione os quatro cantos do tabuleiro na imagem.';
    bridge.resetCalibration();
  });
}

window.addEventListener('resize', renderCalibrationPoints);
$('board-wrap').addEventListener('click', (event) => {
  if (!bridge || $('calibration-layer').classList.contains('hidden')) return;
  if (calibrationPoints.length >= 4) return;

  const point = mapPointerToImage(event);
  if (!point) {
    toast('Clique dentro da imagem', 'Selecione um ponto exatamente sobre o tabuleiro.', 'error', 2600);
    return;
  }

  calibrationPoints.push(point);
  renderCalibrationPoints();
  bridge.addCalibrationPoint(point.x, point.y);
});

$('new-game').addEventListener('click', () => bridge && bridge.newGame());
$('save-pgn').addEventListener('click', () => bridge && bridge.savePGN());
$('retry-ai').addEventListener('click', () => bridge && bridge.retryAI());
$('clear-ai').addEventListener('click', () => bridge && bridge.clearAISuggestion());
$('config-ai').addEventListener('click', openConfig);
$('modal-close').addEventListener('click', closeConfig);
$('modal-cancel').addEventListener('click', closeConfig);
$('modal-save').addEventListener('click', () => {
  if (!bridge) return;
  bridge.configureAI($('api-key').value, $('api-model').value);
  closeConfig();
});
$('copy-fen').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(lastFen || $('fen-value').textContent || '');
    toast('FEN copiada', 'A posição atual foi copiada para a área de transferência.');
  } catch {
    toast('Não foi possível copiar', 'Copie o FEN manualmente.', 'error');
  }
});

window.addEventListener('resize', renderCalibrationPoints);

initWebChannel();
