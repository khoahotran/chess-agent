// Browser checks for the board UI. Needs the server running on :8000 (engine/target/release/serve).
// Engine replies are mocked where a scripted line is needed. Run: npm install && npm test
// Env: CHROME = Chromium binary, SHOTS = screenshot folder (default: the OS temp dir).
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const URL = 'http://localhost:8000/';
const CHROME = process.env.CHROME ?? `${process.env.HOME}/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome`;
const SHOTS = process.env.SHOTS ?? tmpdir();
const browser = await chromium.launch({ executablePath: CHROME });
const errors = [], cdn = [];
let passed = 0;
const ok = name => { passed++; console.log(`ok ${passed} - ${name}`); };

// every page gets a fresh context, so localStorage starts empty; oscillator pitches are recorded to check sounds;
// the CDN is blocked, so every check also proves the page runs on the vendored libraries alone
async function newPage(opts) {
  const page = await browser.newPage(opts);
  await page.route('**/cdn.jsdelivr.net/**', r => { cdn.push(r.request().url()); return r.abort(); });
  page.on('console', m => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', e => errors.push(e.message));
  await page.addInitScript(() => {
    window.tones = [];
    const start = OscillatorNode.prototype.start;
    OscillatorNode.prototype.start = function (...a) { window.tones.push(this.frequency.value); return start.apply(this, a); };
  });
  return page;
}
async function open(page) {
  await page.goto(URL);
  await page.waitForSelector('cg-board piece');
}
async function sq(page, key) {
  const b = await page.locator('cg-board').boundingBox();
  const white = await page.locator('.cg-wrap.orientation-white').count();
  let f = key.charCodeAt(0) - 97, r = +key[1] - 1;
  if (!white) { f = 7 - f; r = 7 - r; }
  return { x: b.x + (f + 0.5) * b.width / 8, y: b.y + (7 - r + 0.5) * b.height / 8 };
}
// chessground measures the board on the first frames after load; clicks before that miss
async function reload(page) {
  await page.reload();
  await page.waitForSelector('cg-board piece');
  await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
}
async function click(page, key) { const p = await sq(page, key); await page.mouse.click(p.x, p.y); }
const plies = page => page.locator('#moves button').allTextContents();
const status = page => page.locator('#status').textContent();
const waitPlies = (page, n) => page.waitForFunction(k => document.querySelectorAll('#moves button').length === k, n);
// my move, then wait for the (mocked or real) reply
async function move(page, from, to) {
  const n = (await plies(page)).length;
  await click(page, from); await click(page, to);
  await waitPlies(page, n + 2);
}
// square -> "white pawn" once animations finish (chessground keeps the square on the element)
async function board(page) {
  await page.waitForFunction(() => !document.querySelector('cg-board piece.anim, cg-board piece.fading'));
  return page.evaluate(() => Object.fromEntries([...document.querySelectorAll('cg-board piece')]
    .map(p => [p.cgKey, p.className.split(' ').slice(0, 2).join(' ')])));
}
const tones = page => page.evaluate(() => window.tones);
const arrows = page => page.locator('cg-container svg.cg-shapes line').count();
const hintSquares = page => page.locator('square.hint-from, square.hint-to').count();
// no em/en dash anywhere the user can see or hear (text, titles, aria-labels, options)
async function noDash(page, where) {
  const bad = await page.evaluate(() => [document.title, document.body.textContent,
    ...[...document.querySelectorAll('[title], [aria-label]')].flatMap(e => [e.title, e.getAttribute('aria-label')])]
    .filter(t => /[\u2013\u2014]/.test(t ?? '')));
  assert.deepEqual(bad, [], `no em/en dash (${where})`);
}
// new game through the dialog, optionally picking a level and colour card first
async function newGame(page, { level, color } = {}) {
  await page.click('#new');
  if (level) await page.click(`#levels [data-level="${level}"]`);
  if (color) await page.click(`#colors [data-color="${color}"]`);
  await page.click('#start');
}
// engine replies from a script; level-6 requests are hints and get `hint` instead
function mock(page, replies, { statusAt = {}, hint = 'g1f3', delay = {} } = {}) {
  let n = 0;
  return page.route(URL, async (route, req) => {
    if (req.method() !== 'POST') return route.continue();
    const body = JSON.parse(req.postData());
    const i = body.level === 6 ? 'hint' : n++;
    if (delay[i]) await new Promise(r => setTimeout(r, delay[i]));
    const agent = i === 'hint' ? hint : replies[i] ?? null;
    await route.fulfill({ contentType: 'application/json', body: JSON.stringify({ agent, fen: '', status: statusAt[i] ?? '' }) }).catch(() => {});
  });
}

// 1. click-to-move with destination dots, real engine reply; drag; undo; real hint
{
  const page = await newPage();
  await open(page);
  await noDash(page, 'start');
  await click(page, 'e2');
  assert.equal(await page.locator('square.move-dest').count(), 2, 'e2 pawn shows 2 destination dots');
  await click(page, 'e4');
  await waitPlies(page, 2);
  assert.equal(await status(page), 'Lượt bạn');
  assert.equal(await page.locator('square.last-move').count(), 2, 'last move highlighted');
  ok('click-to-move with dots, engine replies');
  const a = await sq(page, 'd2'), b = await sq(page, 'd4');
  await page.mouse.move(a.x, a.y); await page.mouse.down(); await page.mouse.move(b.x, b.y, { steps: 5 }); await page.mouse.up();
  await waitPlies(page, 4);
  ok('drag to move');
  await page.click('#hint');
  await page.waitForFunction(() => document.querySelectorAll('cg-container svg.cg-shapes line').length > 0, null, { timeout: 15000 });
  assert.match(await page.locator('#announce').textContent(), /^Gợi ý: /);
  assert.equal((await plies(page)).length, 4, 'hint is not played');
  ok('hint from the real engine drawn as an arrow');
  await page.keyboard.press('Control+z');
  assert.equal((await plies(page)).length, 2, 'undo back to after move 1');
  assert.equal(await arrows(page), 0, 'undo clears the hint arrow');
  assert.equal(await hintSquares(page), 0, 'undo clears the hint squares');
  await page.click('#undo');
  assert.equal((await plies(page)).length, 0, 'undo back to start');
  assert.ok(await page.locator('#undo').isDisabled(), 'undo disabled at start');
  ok('undo (Ctrl+Z and button)');
  await page.close();
}

// 2. losing by checkmate: dialog with reason, sounds, undo from the dialog resumes the game
{
  const page = await newPage();
  await mock(page, ['e7e5', 'd8h4'], { statusAt: { 1: 'checkmate' } });
  await open(page);
  await move(page, 'f2', 'f3');
  await click(page, 'g2'); await click(page, 'g4');
  await page.waitForSelector('dialog#end[open]');
  assert.equal(await page.locator('#end-title').textContent(), 'Bạn thua');
  assert.match(await page.locator('#end-reason').textContent(), /Chiếu hết/);
  assert.equal(await page.locator('#end-new').textContent(), 'Chơi lại', 'loss: primary action replays');
  assert.equal(await page.locator('#stat-level').textContent(), 'Cấp 3');
  assert.equal(await status(page), 'Bạn thua - chiếu hết');
  await noDash(page, 'end dialog');
  assert.equal(await page.locator('square.check').count(), 1, 'mated king highlighted');
  assert.deepEqual(await tones(page), [520, 520, 520, 262], 'move sounds, then the game-end sound');
  await page.screenshot({ path: join(SHOTS, 'ui-mate.png') });
  await page.click('#end-undo');
  assert.equal(await page.locator('dialog#end[open]').count(), 0, 'dialog closed');
  assert.deepEqual(await plies(page), ['f3', 'e5'], 'back before g4');
  assert.equal(await status(page), 'Lượt bạn');
  ok('checkmate dialog, end sound, undo from dialog');
  await page.close();
}

// 3. promotion picker: 4 choices, picking a knight sends b7a8n
{
  const page = await newPage();
  await mock(page, ['h7h6', 'h6h5', 'h5h4', 'g7g6', 'g6g5']);
  await open(page);
  for (const [f, t] of [['a2', 'a4'], ['a4', 'a5'], ['a5', 'a6'], ['a6', 'b7']]) await move(page, f, t);
  await click(page, 'b7'); await click(page, 'a8');
  await page.waitForSelector('#promo:not([hidden])');
  assert.equal(await page.locator('#promo button').count(), 4);
  await page.screenshot({ path: join(SHOTS, 'ui-promo.png') });
  await page.keyboard.press('Escape');
  assert.ok(await page.locator('#promo').isHidden(), 'Esc cancels');
  await click(page, 'b7'); await click(page, 'a8');
  await page.click('#promo button[aria-label="Mã"]');
  await page.waitForFunction(() => [...document.querySelectorAll('#moves button')].some(s => s.textContent.startsWith('bxa8=N')));
  ok('promotion picker');
  await page.close();
}

// 4. move-list review: click, arrow keys, Home/End, view-only board, back to live when the engine replies
{
  const page = await newPage();
  await mock(page, ['e7e5', 'b8c6', 'g8f6'], { delay: { 2: 600 } });
  await open(page);
  await move(page, 'e2', 'e4');
  await move(page, 'g1', 'f3');
  assert.ok(await page.locator('#live').isHidden(), 'live: no return button');
  await page.locator('#moves button', { hasText: 'e5' }).click();
  let pos = await board(page);
  assert.equal(pos.e5, 'black pawn'); assert.equal(pos.g1, 'white knight'); assert.equal(pos.f3, undefined);
  assert.equal(await page.locator('#moves button.cur').textContent(), 'e5', 'viewed move highlighted');
  assert.ok(await page.locator('#live').isVisible(), 'return button shown while reviewing');
  await page.keyboard.press('Home');
  pos = await board(page);
  assert.equal(pos.e2, 'white pawn'); assert.equal(pos.e4, undefined);
  assert.equal(await page.locator('#moves button.cur').count(), 0, 'start position: nothing highlighted');
  await click(page, 'd2');
  assert.equal(await page.locator('square.move-dest').count(), 0, 'board is view-only while reviewing');
  await page.keyboard.press('ArrowRight');
  assert.equal((await board(page)).e4, 'white pawn');
  assert.equal(await page.locator('#moves button.cur').textContent(), 'e4');
  await page.keyboard.press('End');
  assert.equal((await board(page)).f3, 'white knight');
  assert.ok(await page.locator('#live').isHidden(), 'End returns to live');
  await page.keyboard.press('ArrowLeft');
  await page.click('#live');
  assert.equal((await board(page)).c6, 'black knight', '"Về vị trí hiện tại" returns to live');
  // engine reply (delayed) arrives while reviewing: the board jumps back to live
  await click(page, 'f1'); await click(page, 'c4');
  await page.keyboard.press('Home');
  await waitPlies(page, 6);
  assert.ok(await page.locator('#live').isHidden(), 'engine reply returns to live');
  assert.equal((await board(page)).f6, 'black knight');
  ok('move-list review');
  await page.close();
}

// 5. player bars, captures, material, capture/check sounds, flip
{
  const page = await newPage();
  await mock(page, ['d7d5', 'd8d5', 'd5e5']);
  await open(page);
  assert.equal(await page.locator('#bar-top .name').textContent(), 'Máy');
  assert.equal(await page.locator('#bar-top .badge').textContent(), 'Cấp 3 - Trung bình');
  assert.equal(await page.locator('#bar-bottom .name').textContent(), 'Bạn');
  await move(page, 'e2', 'e4');
  await click(page, 'e4'); await click(page, 'd5');
  await waitPlies(page, 4);
  assert.deepEqual(await page.locator('#bar-bottom .caps piece').evaluateAll(p => p.map(x => x.className)), ['pawn black']);
  assert.equal(await page.locator('#bar-top .caps piece').count(), 1, 'engine recaptured');
  assert.equal(await page.locator('#bar-bottom .adv').textContent(), '', 'material even');
  await move(page, 'b1', 'c3');
  assert.deepEqual((await tones(page)).slice(2), [330, 330, 520, 880], 'capture, capture, move, check sounds');
  assert.equal(await status(page), 'Lượt bạn - bạn đang bị chiếu!');
  await noDash(page, 'in check, after moves');
  // material lead shows on the leading side
  await page.keyboard.press('Home');
  await page.keyboard.press('ArrowRight'); await page.keyboard.press('ArrowRight'); await page.keyboard.press('ArrowRight');
  assert.equal(await page.locator('#bar-bottom .adv').textContent(), '+1', 'reviewed position: user a pawn up');
  await page.keyboard.press('End');
  await page.click('#flip');
  assert.equal(await page.locator('.cg-wrap.orientation-black').count(), 1, 'flip button');
  assert.equal(await page.locator('#bar-bottom .name').textContent(), 'Máy', 'bars follow the flip');
  await page.screenshot({ path: join(SHOTS, 'ui-flipped.png') });
  await page.keyboard.press('f');
  assert.equal(await page.locator('.cg-wrap.orientation-white').count(), 1, 'F key flips back');
  await newGame(page, { level: 5 });
  assert.equal(await page.locator('#bar-top .badge').textContent(), 'Cấp 5 - Mạnh', 'level picked in the dialog shows in the bar');
  ok('player bars, captures, material, sounds, flip');
  await page.close();
}

// 6. hint: orange arrow and tinted squares, not played, cleared by the next move and a new game; a late hint is dropped
const hintLook = page => page.evaluate(() => {
  const line = document.querySelector('cg-container svg.cg-shapes line');
  const sqs = [...document.querySelectorAll('square.hint-from, square.hint-to')].map(s => {
    const cs = getComputedStyle(s);
    return { key: s.cgKey, cls: s.className, bg: cs.backgroundColor, ring: cs.boxShadow };
  });
  return { layer: getComputedStyle(document.querySelector('svg.cg-shapes')).opacity, opacity: line?.getAttribute('opacity'),
    width: +line?.getAttribute('stroke-width'), stroke: line?.getAttribute('stroke'), sqs };
});
{
  const page = await newPage({ viewport: { width: 1100, height: 900 } });
  await mock(page, ['e7e5', 'b8c6', 'g8f6', 'd7d5'], { hint: 'g1f3', delay: { hint: 500 } });
  await open(page);
  await move(page, 'e2', 'e4');
  await page.click('#hint');
  await page.waitForFunction(() => document.querySelectorAll('cg-container svg.cg-shapes line').length > 0);
  assert.equal((await plies(page)).length, 2, 'hint not played');
  assert.equal(await page.locator('#announce').textContent(), 'Gợi ý: Nf3');
  const h = await hintLook(page);
  assert.equal(h.layer, '1', 'shape layer not faded: the brush sets the opacity');
  assert.ok(+h.opacity >= 0.7 && +h.opacity < 1, `arrow slightly transparent (${h.opacity})`);
  assert.ok(h.width <= 12 / 64, `arrow no thicker than chessground's default + 2 (${h.width})`);
  assert.equal(h.stroke, '#f08a24');
  assert.equal(await page.locator('#sub').textContent(), 'Gợi ý: Nf3', 'hint named under the status');
  assert.equal(await page.locator('#hint').getAttribute('aria-pressed'), 'true', 'hint button shows it is on');
  const cls = Object.fromEntries(h.sqs.map(s => [s.key, s.cls]));
  assert.ok(h.sqs.length === 2 && /hint-from/.test(cls.g1) && /hint-to/.test(cls.f3), 'from/to squares highlighted');
  for (const s of h.sqs) {
    assert.equal(s.bg, 'rgba(240, 138, 36, 0.38)', 'softly tinted square');
    assert.equal(s.ring, 'none', 'no border');
  }
  await board(page);
  await page.screenshot({ path: join(SHOTS, 'ui-hint.png') });
  await move(page, 'd2', 'd4');
  assert.equal(await arrows(page), 0, 'next move clears the arrow');
  assert.equal(await hintSquares(page), 0, 'next move clears the squares');
  await page.click('#hint');
  await page.waitForFunction(() => document.querySelectorAll('square.hint-from').length === 1);
  await newGame(page);
  assert.equal(await arrows(page) + await hintSquares(page), 0, 'new game clears the hint');
  await move(page, 'e2', 'e4');
  await page.click('#hint');
  await move(page, 'd2', 'd4'); // before the hint answer arrives
  await page.waitForTimeout(800);
  assert.equal(await arrows(page) + await hintSquares(page), 0, 'stale hint ignored');
  ok('hint arrow and squares');
  await page.close();
}

// 7. no resign, piece map, mistake walkthrough or settings panel controls
{
  const page = await newPage();
  await open(page);
  const gone = '#resign, #map, #map-kind, #map-panel, #overlay, #learn, #end-learn, #coach, details, .settings, input[type=checkbox]';
  assert.equal(await page.locator(gone).count(), 0, 'removed elements');
  const texts = await page.locator('button, label, summary').allTextContents();
  assert.ok(!texts.some(t => /Xin thua|Bản đồ|Học từ|Cài đặt|Thử thách/.test(t)), texts.join('|'));
  ok('removed features absent');
  await page.close();
}

// 8. sound toggle and the saved game survive a reload; dots always on; random colour
{
  const page = await newPage();
  await mock(page, ['e7e5', 'g8f6']);
  await open(page);
  assert.equal(await page.locator('#sound').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#sound').getAttribute('aria-label'), 'Âm thanh');
  await newGame(page, { level: 2 });
  await move(page, 'e2', 'e4');
  assert.equal((await tones(page)).length, 2, 'sound on by default');
  await page.click('#sound');
  assert.equal(await page.locator('#sound').getAttribute('aria-pressed'), 'false');
  assert.ok(await page.locator('#sound .off').isVisible() && await page.locator('#sound .on').isHidden(), 'muted icon');
  await reload(page);
  assert.deepEqual(await plies(page), ['e4', 'e5'], 'moves restored');
  assert.equal(await page.locator('#bar-top .badge').textContent(), 'Cấp 2 - Dễ', 'level restored');
  assert.equal(await page.locator('#sound').getAttribute('aria-pressed'), 'false', 'sound off restored');
  await click(page, 'g1');
  assert.equal(await page.locator('square.move-dest').count(), 3, 'dots always on: Nf3, Nh3, Ne2');
  await click(page, 'f3');
  await waitPlies(page, 4);
  assert.deepEqual(await tones(page), [], 'sound off');
  await page.click('#sound');
  assert.equal(await page.locator('#sound').getAttribute('aria-pressed'), 'true');
  assert.ok(await page.locator('#sound .on').isVisible(), 'sound-on icon');
  ok('sound toggle and saved game persist');
  // black, restored with the engine to move first
  await page.unroute(URL);
  await mock(page, ['d2d4', 'd2d4']);
  await newGame(page, { color: 'black' });
  await waitPlies(page, 1);
  await reload(page);
  assert.equal(await page.locator('.cg-wrap.orientation-black').count(), 1, 'colour restored');
  assert.deepEqual(await plies(page), ['d4']);
  await page.click('#new');
  assert.equal(await page.locator('#colors [data-color="black"]').getAttribute('aria-pressed'), 'true', 'colour choice restored');
  assert.equal(await page.locator('#levels [data-level="2"]').getAttribute('aria-pressed'), 'true', 'level choice restored');
  await page.click('#colors [data-color="random"]');
  await page.click('#start');
  await page.waitForFunction(() => document.querySelector('#status').textContent === 'Lượt bạn');
  const black = await page.locator('.cg-wrap.orientation-black').count();
  assert.equal((await plies(page)).length, black, 'random colour: engine opens only when the user is black');
  ok(`random colour (got ${black ? 'black' : 'white'})`);
  await page.close();
}

// 9. saved games: corrupt falls back to a new game; an old save with removed settings loads; an old resigned game starts fresh
async function withSave(json) {
  const page = await newPage();
  await page.addInitScript(j => { if (!sessionStorage.done) { sessionStorage.done = 1; localStorage.setItem('chess-agent', j); } }, json);
  await open(page);
  return page;
}
{
  const page = await withSave('{"moves":["e2e5"],"color":"white"}');
  assert.deepEqual(await plies(page), []);
  assert.equal(await status(page), 'Lượt bạn');
  ok('corrupt saved game ignored');
  await page.close();
}
{
  const page = await withSave(JSON.stringify({ moves: ['e2e4', 'e7e5'], color: 'white', over: '', level: '4', pick: 'white',
    opts: { sound: false, dots: false, deep: true, challenge: true } }));
  assert.deepEqual(await plies(page), ['e4', 'e5']);
  assert.equal(await page.locator('#bar-top .badge').textContent(), 'Cấp 4 - Khá');
  assert.equal(await page.locator('#sound').getAttribute('aria-pressed'), 'false', 'old sound setting kept');
  assert.ok(await page.locator('#undo').isEnabled() && await page.locator('#hint').isEnabled(), 'old challenge flag ignored');
  await click(page, 'g1');
  assert.equal(await page.locator('square.move-dest').count(), 3, 'old dots flag ignored');
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('chess-agent')).opts);
  assert.deepEqual(saved, { sound: false }, 'removed fields dropped on the next save');
  await page.close();
  const p2 = await withSave('{"moves":["e2e4","e7e5"],"color":"white","over":"resign","opts":{}}');
  assert.deepEqual(await plies(p2), [], 'resigned game replaced by a new one');
  assert.equal(await p2.locator('dialog#end[open]').count(), 0);
  ok('old saved game with removed fields loads');
  await p2.close();
}

// 10. desktop and phone screenshots; phone width has no sideways scroll
{
  const page = await newPage({ viewport: { width: 1100, height: 900 } });
  await mock(page, ['e7e5', 'b8c6', 'g8f6']);
  await open(page);
  await move(page, 'e2', 'e4');
  await move(page, 'g1', 'f3');
  await click(page, 'f3'); await click(page, 'e5');
  await waitPlies(page, 6);
  await page.locator('#moves button', { hasText: 'Nc6' }).click();
  await board(page); // let the pieces finish moving
  await page.screenshot({ path: join(SHOTS, 'ui-desktop.png') });
  await page.close();
}
{
  const page = await newPage({ viewport: { width: 375, height: 800 } });
  await mock(page, ['e7e5', 'd7d5']);
  await open(page);
  await move(page, 'e2', 'e4');
  await move(page, 'd2', 'd4');
  await page.click('#m-prev');
  assert.equal(await page.locator('#moves button.cur').textContent(), 'd4', 'phone action bar steps back');
  await page.click('#m-next');
  assert.ok(await page.locator('#live').isHidden(), 'and forward to live');
  const x = await page.evaluate(() => { scrollTo(200, 0); return scrollX; });
  assert.equal(x, 0, 'page cannot scroll sideways at 375px');
  const small = await page.$$eval('button:not([hidden]), select', els =>
    els.filter(e => e.offsetParent && (e.getBoundingClientRect().height < 44 || e.getBoundingClientRect().width < 44)).map(e => e.id || e.textContent));
  assert.deepEqual(small, [], 'controls at least 44px');
  await page.screenshot({ path: join(SHOTS, 'ui-mobile.png'), fullPage: true });
  ok('375px: no sideways scroll, 44px targets');
  await page.close();
}

// 11. new-game dialog: level cards are plain names plus what the level does (no misleading ratings), values stay 1-6
{
  const page = await newPage();
  await open(page);
  await page.click('#new');
  const cards = await page.locator('#levels .opt').evaluateAll(o => o.map(x => [x.dataset.level, x.querySelector('strong').textContent]));
  assert.deepEqual(cards, [['1', 'Mới chơi'], ['2', 'Dễ'], ['3', 'Trung bình'], ['4', 'Khá'], ['5', 'Mạnh'], ['6', 'Rất mạnh']]);
  assert.equal(await page.locator('#levels [aria-pressed="true"]').getAttribute('data-level'), '3', 'default level 3');
  assert.equal(await page.locator('#start').textContent(), 'Bắt đầu - Cấp 3, trắng');
  await page.click('#levels [data-level="6"]');
  assert.equal(await page.locator('#start').textContent(), 'Bắt đầu - Cấp 6, trắng', 'start button follows the choice');
  await noDash(page, 'new-game dialog');
  await page.screenshot({ path: join(SHOTS, 'ui-setup.png') });
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('dialog#setup[open]').count(), 0, 'Esc closes the dialog');
  assert.equal(await page.locator('#bar-top .badge').textContent(), 'Cấp 3 - Trung bình', 'closing keeps the current game');
  ok('new-game dialog and level cards');
  await page.close();
}

// 12. whose turn: the active player's bar is marked, and the engine's bar shows it thinking while its reply is pending
{
  const page = await newPage();
  await mock(page, ['e7e5'], { delay: { 0: 800 } });
  await open(page);
  assert.ok(await page.locator('#bar-bottom.turn').count(), 'user to move: bottom bar active');
  assert.equal(await page.locator('#bar-bottom .tag').textContent(), 'Lượt bạn');
  assert.equal(await page.locator('#bar-top.turn').count(), 0);
  await click(page, 'e2'); await click(page, 'e4');
  await page.waitForSelector('#bar-top.turn.thinking');
  assert.ok(await page.locator('#bar-top .think').isVisible(), 'thinking dots on the engine bar');
  assert.equal(await page.locator('#bar-bottom.turn').count(), 0, 'user bar no longer active');
  assert.equal(await page.locator('#bar-bottom .tag').textContent(), '');
  await waitPlies(page, 2);
  assert.ok(await page.locator('#bar-top .think').isHidden(), 'dots gone after the reply');
  assert.equal(await page.locator('#bar-top.turn').count(), 0);
  assert.ok(await page.locator('#bar-bottom.turn').count(), 'back to the user');
  ok('turn indicator and engine thinking indicator');
  await page.close();
}

await browser.close();
assert.deepEqual(cdn, [], 'nothing requested from the CDN');
assert.deepEqual(errors, [], 'no console errors');
ok('no console errors');
console.log(`all ${passed} browser checks passed; screenshots in ${SHOTS}`);
