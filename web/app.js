// Board UI: Chessground draws and handles click/drag input, chess.js keeps the rules (legal moves, SAN, check).
// The server is stateless: every request sends the whole move list, so undo is just dropping moves here.
import { Chessground } from 'chessground';
import { Chess } from 'chess.js';

const $ = id => document.getElementById(id);
const KEY = 'chess-agent';
const START = new Chess().fen();
const NAMES = { q: 'Hậu', r: 'Xe', b: 'Tượng', n: 'Mã' };
const ROLES = { p: 'pawn', q: 'queen', r: 'rook', b: 'bishop', n: 'knight' };
const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const TONES = { move: [520, 0.06], capture: [330, 0.12], check: [880, 0.15], end: [262, 0.5] }; // Hz, seconds
// names plus what each level does (README level table); no ratings: the README's puzzle ratings overstate whole-game strength
const LEVELS = [['Mới chơi', 'Hay đi nước ngẫu nhiên'], ['Dễ', 'Nhìn trước 1 nước'], ['Trung bình', 'Nhìn trước 2 nước'],
  ['Khá', 'Nhìn trước 3 nước'], ['Mạnh', 'Tính sâu 0,3 giây'], ['Rất mạnh', 'Tính sâu 2 giây']];
const COLORS = { white: 'Trắng', random: 'Ngẫu nhiên', black: 'Đen' };
const REASONS = {
  checkmate: 'chiếu hết', stalemate: 'hết nước đi (stalemate)', insufficient: 'không đủ quân để chiếu hết',
  repetition: 'lặp lại thế cờ 3 lần', fifty: 'luật 50 nước',
};
// TODO: a handful of common openings by SAN prefix; a full ECO table would be thousands of lines
const OPENINGS = {
  'e4': 'Khai cuộc Tốt Vua', 'd4': 'Khai cuộc Tốt Hậu', 'c4': 'Khai cuộc Anh', 'Nf3': 'Khai cuộc Réti',
  'e4 c5': 'Phòng thủ Sicilia', 'e4 e6': 'Phòng thủ Pháp', 'e4 c6': 'Phòng thủ Caro-Kann', 'e4 d5': 'Phòng thủ Scandinavia',
  'e4 d6': 'Phòng thủ Pirc', 'e4 Nf6': 'Phòng thủ Alekhine', 'e4 e5 f4': 'Gambit Vua', 'e4 e5 Nc3': 'Khai cuộc Vienna',
  'e4 e5 Nf3 Nf6': 'Phòng thủ Petrov', 'e4 e5 Nf3 d6': 'Phòng thủ Philidor', 'e4 e5 Nf3 Nc6 d4': 'Khai cuộc Scotland',
  'e4 e5 Nf3 Nc6 Bb5': 'Khai cuộc Tây Ban Nha', 'e4 e5 Nf3 Nc6 Bc4': 'Khai cuộc Ý', 'e4 e5 Nf3 Nc6 Bc4 Bc5': 'Khai cuộc Ý - Giuoco Piano',
  'e4 e5 Nf3 Nc6 Bc4 Nf6': 'Phòng thủ Hai Mã', 'd4 d5 c4': 'Gambit Hậu', 'd4 d5 c4 dxc4': 'Gambit Hậu chấp nhận',
  'd4 d5 c4 e6': 'Gambit Hậu từ chối', 'd4 d5 c4 c6': 'Phòng thủ Slav', 'd4 f5': 'Phòng thủ Hà Lan',
  'd4 d5 Bf4': 'Hệ thống London', 'd4 Nf6 Bf4': 'Hệ thống London',
};
// phone action bar buttons that forward to the desktop ones
const MIRROR = [['m-new', 'new'], ['m-undo', 'undo'], ['m-hint', 'hint'], ['m-prev', 'prev'], ['m-next', 'next'], ['m-flip', 'flip']];

let chess = new Chess(), moves = [], color = 'white', over = '', thinking = false, level = 3, pick = 'white', undos = 0;
let view = null, flipped = false, hintMove = null, audio = null; // view = ply count being reviewed, null = live
let req = 0, ctrl = null; // req numbers engine calls so a late answer after undo/new game is dropped
const opts = { sound: true };

const cg = Chessground($('board'), {
  movable: { free: false, showDests: true, events: { after: onUserMove } },
  highlight: { lastMove: true, check: true },
  premovable: { enabled: false },
  animation: { duration: 200 },
  // thin orange arrow at chessground's default width (10 = 0.16 of a square)
  drawable: { brushes: { hint: { key: 'hint', color: '#f08a24', opacity: 0.85, lineWidth: 10 } } },
});

const other = c => (c === 'white' ? 'black' : 'white');
const turn = () => (chess.turn() === 'w' ? 'white' : 'black');
const isMine = i => (i % 2 === 0) === (color === 'white'); // ply index i was played by the user
const toMove = uci => ({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
const kind = m => (/[+#]$/.test(m.san) ? 'check' : m.captured ? 'capture' : 'move');
const el = (tag, props) => Object.assign(document.createElement(tag), props);

function dests() {
  const d = new Map();
  for (const m of chess.moves({ verbose: true })) d.set(m.from, [...(d.get(m.from) || []), m.to]);
  return d;
}

function render() {
  const hist = chess.history({ verbose: true });
  const n = view ?? moves.length, m = hist[n - 1];
  const playable = view === null && turn() === color && !over && !thinking;
  const orient = flipped ? other(color) : color;
  const shape = view === null && hintMove && { orig: hintMove.slice(0, 2), dest: hintMove.slice(2, 4), brush: 'hint' };
  cg.set({
    fen: m ? m.after : START, orientation: orient, turnColor: n % 2 ? 'black' : 'white',
    lastMove: m ? [m.from, m.to] : undefined,
    check: /[+#]$/.test(m?.san) && (n % 2 ? 'black' : 'white'),
    movable: { color: playable ? color : undefined, dests: playable ? dests() : new Map() },
    highlight: { custom: new Map(shape ? [[shape.orig, 'hint-from'], [shape.dest, 'hint-to']] : []) },
  });
  cg.setAutoShapes(shape ? [shape] : []);
  renderStatus(hist, n, shape);
  renderMoves(hist, n);
  renderBars(hist, n, m ? m.after : START, orient);
  $('undo').disabled = !moves.some((_, i) => isMine(i));
  $('hint').disabled = !playable;
  $('live').hidden = $('next').disabled = $('last').disabled = view === null;
  $('first').disabled = $('prev').disabled = n === 0;
  for (const [mb, id] of MIRROR) $(mb).disabled = $(id).disabled;
  for (const id of ['hint', 'm-hint']) $(id).setAttribute('aria-pressed', !!shape);
  $('sound').setAttribute('aria-pressed', opts.sound);
  save();
}

function result() {
  if (over === 'checkmate') {
    const win = turn() !== color; // the side to move is the one mated
    return { title: win ? 'Bạn thắng!' : 'Bạn thua', reason: REASONS.checkmate, cls: win ? 'win' : 'loss' };
  }
  return { title: 'Hòa', reason: REASONS[over] || over, cls: 'draw' };
}

// status line, then the hint (when shown) or the opening name
function renderStatus(hist, n, shape) {
  let text = '', cls = '';
  if (over) {
    const r = result();
    text = `${r.title} - ${r.reason}`;
    cls = r.cls;
  } else if (thinking) [text, cls] = ['Máy đang nghĩ', 'thinking'];
  else if (turn() === color) [text, cls] = chess.inCheck() ? ['Lượt bạn - bạn đang bị chiếu!', 'check'] : ['Lượt bạn', ''];
  $('status').textContent = text;
  $('status').className = `status ${cls}`;
  const sans = hist.slice(0, Math.min(n, 12)).map(h => h.san);
  let name = '';
  for (let k = sans.length; k && !name; k--) name = OPENINGS[sans.slice(0, k).join(' ')] || '';
  $('sub').replaceChildren(...(shape
    ? ['Gợi ý: ', el('b', { textContent: new Chess(chess.fen()).move(toMove(hintMove)).san })]
    : [name]));
}

function renderMoves(hist, n) {
  const ol = $('moves'), refocus = ol.contains(document.activeElement);
  ol.replaceChildren();
  for (let i = 0; i < hist.length; i += 2) {
    const li = el('li');
    li.append(el('b', { textContent: `${i / 2 + 1}.` }));
    for (const j of [i, i + 1].filter(j => j < hist.length)) {
      li.append(el('button', { type: 'button', textContent: hist[j].san, onclick: () => goTo(j + 1) }));
    }
    ol.append(li);
  }
  const cur = ol.querySelectorAll('button')[n - 1];
  cur?.classList.add('cur');
  cur?.setAttribute('aria-current', 'step');
  if (refocus) cur?.focus();
  // a vertical list on desktop, a horizontal strip on phones
  ol.scrollTop = cur ? cur.offsetTop - ol.clientHeight / 2 : 0;
  ol.scrollLeft = cur ? cur.offsetLeft - ol.clientWidth / 2 : 0;
}

// name, level, pieces this side has captured, material lead and whose turn it is, for each edge of the board
function renderBars(hist, n, fen, orient) {
  let diff = 0; // white minus black
  for (const c of fen.split(' ')[0]) diff += (VALUE[c.toLowerCase()] || 0) * (c < 'a' ? 1 : -1);
  const caps = { w: [], b: [] };
  for (const m of hist.slice(0, n)) if (m.captured) caps[m.color].push(m.captured);
  for (const [id, side] of [['bar-top', other(orient)], ['bar-bottom', orient]]) {
    const bar = $(id), lead = side === 'white' ? diff : -diff, me = side === color;
    const active = view === null && !over && turn() === side;
    bar.classList.toggle('me', me);
    bar.classList.toggle('turn', active);
    bar.classList.toggle('thinking', active && thinking && !me);
    bar.querySelector('.name').textContent = me ? 'Bạn' : 'Máy';
    bar.querySelector('.badge').textContent = me ? '' : `Cấp ${level} - ${LEVELS[level - 1][0]}`;
    bar.querySelector('.tag').textContent = active && me ? 'Lượt bạn' : '';
    bar.querySelector('.caps').replaceChildren(...caps[side[0]].sort((a, b) => VALUE[a] - VALUE[b]).map(p =>
      el('piece', { className: `${ROLES[p]} ${other(side)}` })));
    bar.querySelector('.adv').textContent = lead > 0 ? `+${lead}` : '';
  }
}

function goTo(n) {
  view = n >= moves.length ? null : Math.max(0, n);
  render();
}

function onUserMove(from, to) {
  if (chess.get(from)?.type === 'p' && (to[1] === '8' || to[1] === '1')) return choosePromotion(from, to);
  play(from + to);
}

function play(uci) {
  sound(kind(chess.move(toMove(uci))));
  moves.push(uci);
  hintMove = null;
  ask();
}

// POST the game to the engine; aborts any earlier request still in flight
async function post(lv) {
  ctrl?.abort();
  ctrl = new AbortController();
  const r = await fetch('/', { method: 'POST', body: JSON.stringify({ moves, level: lv }), signal: ctrl.signal });
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
  return d;
}

async function ask() {
  const id = ++req;
  thinking = true;
  $('error').hidden = true;
  render();
  try {
    const d = await post(level);
    if (id !== req) return;
    thinking = false;
    let m = null;
    if (d.agent) {
      m = chess.move(toMove(d.agent));
      moves.push(d.agent);
      $('announce').textContent = `Máy đi ${m.san}`;
    }
    over = d.status;
    view = null;
    render();
    if (over || m) sound(over ? 'end' : kind(m));
    if (over) showEnd();
  } catch (e) {
    if (id !== req || e.name === 'AbortError') return;
    thinking = false;
    render();
    $('error-text').textContent = `Không nhận được nước đi của máy (${e.message}).`;
    $('error').hidden = false;
  }
}

// the strongest level's move for the user, drawn as an arrow but not played; pressing again hides it
async function hint() {
  if ($('hint').disabled) return;
  if (hintMove) { hintMove = null; return render(); }
  const id = ++req;
  try {
    const d = await post(6);
    if (id !== req || !d.agent) return;
    hintMove = d.agent;
    $('announce').textContent = `Gợi ý: ${new Chess(chess.fen()).move(toMove(d.agent)).san}`;
    render();
  } catch (e) {
    if (id === req && e.name !== 'AbortError') $('announce').textContent = 'Không lấy được gợi ý';
  }
}

function rebuild() {
  chess = new Chess();
  for (const m of moves) chess.move(toMove(m));
}

// back to the user's previous turn: drop the engine's reply (if any) and the user's last move
function undo() {
  if ($('undo').disabled) return;
  req++;
  ctrl?.abort();
  thinking = false;
  while (moves.length && !isMine(moves.length - 1)) moves.pop();
  moves.pop();
  rebuild();
  over = '';
  undos++;
  view = hintMove = null;
  $('end').close();
  $('error').hidden = true;
  hidePromotion();
  render();
}

function newGame() {
  req++;
  ctrl?.abort();
  chess = new Chess();
  moves = [];
  over = '';
  thinking = false;
  undos = 0;
  view = hintMove = null;
  color = pick === 'random' ? (Math.random() < 0.5 ? 'white' : 'black') : pick;
  $('end').close();
  $('setup').close();
  $('error').hidden = true;
  hidePromotion();
  render();
  if (turn() !== color) ask();
}

// new-game dialog: one pressed card per group (levels, colours)
const chosen = () => [+$('levels').querySelector('[aria-pressed="true"]').dataset.level,
  $('colors').querySelector('[aria-pressed="true"]').dataset.color];
function press(box, value) {
  for (const b of box.children) b.setAttribute('aria-pressed', (b.dataset.level ?? b.dataset.color) === String(value));
  const [lv, pk] = chosen();
  $('start').textContent = `Bắt đầu - Cấp ${lv}, ${COLORS[pk].toLowerCase()}`;
}

function openSetup() {
  press($('levels'), level);
  press($('colors'), pick);
  $('setup').showModal();
}

function showEnd() {
  const r = result(), n = Math.ceil(moves.length / 2);
  $('end').className = r.cls;
  $('end-title').textContent = r.title;
  $('end-reason').textContent = `${r.reason[0].toUpperCase()}${r.reason.slice(1)} ở nước ${n}.`;
  $('end-icon').replaceChildren(r.cls === 'draw' ? el('span', { textContent: '½' }) : el('piece', { className: `king ${color}` }));
  $('stat-moves').textContent = n;
  $('stat-level').textContent = `Cấp ${level}`;
  $('stat-undos').textContent = undos;
  $('end-new').textContent = r.cls === 'win' && level < 6 ? `Thử cấp ${level + 1}` : r.cls === 'loss' ? 'Chơi lại' : 'Ván mới';
  $('end-undo').hidden = $('undo').disabled;
  $('end').showModal();
}

// short synthesized beeps: no audio files to ship or license
function sound(name) {
  if (!opts.sound) return;
  try {
    audio ??= new AudioContext();
    const [hz, len] = TONES[name], t = audio.currentTime, o = audio.createOscillator(), g = audio.createGain();
    o.type = 'triangle';
    o.frequency.value = hz;
    g.gain.setValueAtTime(0.25, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + len);
    o.connect(g).connect(audio.destination);
    o.start(t);
    o.stop(t + len);
  } catch { /* no Web Audio: play silently */ }
}

function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify({ moves, color, over, level: String(level), pick, undos, opts }));
  } catch { /* storage blocked: the game just won't survive a reload */ }
}

// chess.com-style picker: a column of 4 pieces dropping from the promotion square
function choosePromotion(from, to) {
  const box = $('promo'), orient = cg.state.orientation;
  const file = to.charCodeAt(0) - 97;
  box.style.left = `${(orient === 'white' ? file : 7 - file) * 12.5}%`;
  box.classList.toggle('bottom', orient !== color); // board flipped: the promotion rank is at the bottom
  box.replaceChildren(...['q', 'n', 'r', 'b'].map(p => {
    const b = el('button', { type: 'button', onclick: () => { hidePromotion(); play(from + to + p); } });
    b.setAttribute('aria-label', NAMES[p]);
    b.append(el('piece', { className: `${ROLES[p]} ${color}` }));
    return b;
  }));
  $('shade').hidden = box.hidden = false;
  box.firstChild.focus();
}

function hidePromotion() {
  $('shade').hidden = $('promo').hidden = true;
}

function cancelPromotion() {
  hidePromotion();
  render(); // puts the pawn back
}

function flip() {
  flipped = !flipped;
  render();
}

// saves from older versions may carry extra keys (dots, challenge, ...) or end in 'resign': both are ignored
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* no storage or bad JSON: start fresh */ }
opts.sound = saved.opts?.sound !== false;
if (+saved.level >= 1 && +saved.level <= LEVELS.length) level = +saved.level;
if (Object.hasOwn(COLORS, saved.pick ?? '')) pick = saved.pick;
if (Number.isInteger(saved.undos)) undos = saved.undos;
LEVELS.forEach(([name, desc], i) => {
  const b = el('button', { type: 'button', className: 'opt' });
  b.dataset.level = i + 1;
  b.setAttribute('aria-pressed', i === 0); // every group always has a pressed card; openSetup moves it
  b.append(el('span', { className: 'num', textContent: i + 1 }), el('strong', { textContent: name }), el('small', { textContent: desc }));
  $('levels').append(b);
});
for (const box of [$('levels'), $('colors')]) {
  box.onclick = e => { const b = e.target.closest('.opt'); if (b) press(box, b.dataset.level ?? b.dataset.color); };
}
$('start').onclick = () => { [level, pick] = chosen(); newGame(); };
$('setup-close').onclick = () => $('setup').close();
$('new').onclick = openSetup;
$('undo').onclick = undo;
$('hint').onclick = hint;
$('flip').onclick = flip;
$('sound').onclick = () => { opts.sound = !opts.sound; render(); };
$('live').onclick = $('last').onclick = () => goTo(moves.length);
$('first').onclick = () => goTo(0);
$('prev').onclick = () => goTo((view ?? moves.length) - 1);
$('next').onclick = () => goTo((view ?? moves.length) + 1);
for (const [mb, id] of MIRROR) $(mb).onclick = () => $(id).click();
$('retry').onclick = ask;
$('end-new').onclick = () => { if (result().cls === 'win' && level < 6) level++; newGame(); };
$('end-swap').onclick = () => { pick = other(color); newGame(); };
$('end-undo').onclick = undo;
$('end-close').onclick = () => $('end').close();
$('shade').onclick = cancelPromotion;
document.addEventListener('keydown', e => {
  if (!$('promo').hidden) return e.key === 'Escape' && cancelPromotion();
  if (e.target.closest('dialog') || e.altKey) return;
  const mod = e.ctrlKey || e.metaKey, at = view ?? moves.length;
  const nav = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: moves.length }[e.key];
  if ((e.key === 'z' && mod) || e.key === 'Backspace') { e.preventDefault(); undo(); }
  else if (nav !== undefined && !mod) { e.preventDefault(); goTo(nav); }
  else if (e.key.toLowerCase() === 'f' && !mod) flip();
});

try {
  if (!Array.isArray(saved.moves) || !['white', 'black'].includes(saved.color)) throw new Error('no saved game');
  if (saved.over && !Object.hasOwn(REASONS, saved.over)) throw new Error('unknown result');
  ({ moves, color } = saved);
  over = saved.over || '';
  rebuild();
  // no slide from the start position: clicks during that animation lost the legal-move dots
  cg.set({ animation: { enabled: false } });
  render();
  cg.set({ animation: { enabled: true } });
  if (!over && turn() !== color) ask();
} catch {
  newGame();
}
