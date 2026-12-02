const assert = require('node:assert/strict');
const { test } = require('node:test');
const { mkdtempSync, writeFileSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { once } = require('node:events');
const { loadConfig, ThinCastleDiscordBot } = require('./pbs-discord-bot.thin.js');

test('a fractional host timeout cannot silently disable the native deadline', () => {
  const timeout = raw => loadConfig({ 'host-timeout-sec': raw }).hostTimeoutSec;
  assert.equal(timeout('0'), 0);
  assert.equal(timeout('15'), 15);
  assert.equal(timeout('0.5'), 240);
});

test('a second challenge during the acceptance reply gets a busy response', async () => {
  const bot = new ThinCastleDiscordBot({ approvedChannelId: '1', replyTriggerText: 'accepted' });
  bot.botUserId = '999';
  bot.log = () => {};
  const replies = [];
  const launches = [];
  let finishReply;
  const pending = new Promise(resolve => { finishReply = resolve; });
  bot.sendChannelMessage = async (channel, content, reference) => {
    replies.push({ channel, content, reference });
    if (content === 'accepted') await pending;
  };
  bot.launchCastleMatch = state => launches.push(state);
  const message = { channel_id: '1', author: { id: '42' }, content: '<@999>' };
  const first = bot.handleMessage({ ...message, id: '1' });
  try {
    await bot.handleMessage({ ...message, id: '2' });
    assert.equal(replies.length, 2);
    assert.equal(replies[1].reference, '2');
    assert.match(replies[1].content, /対戦中/);
    assert.equal(launches.length, 0);
  } finally {
    finishReply();
    await first;
  }
  assert.deepEqual(launches, [bot.activeMatch]);
});

function fixtureDir(t) {
  const dir = mkdtempSync(join(tmpdir(), 'castle-events-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('child close waits for the single pending entry greeting before sending thanks', async t => {
  const dir = fixtureDir(t);
  const bin = join(dir, 'fixture');
  writeFileSync(bin, `#!/bin/sh
cat <<'EVENTS'
{"event":"entry_status","status":"success"}
{"event":"entry_status","status":"failed"}
{"event":"match_end","decisions":1,"timed_out":false}
EVENTS
`, { mode: 0o700 });

  const bot = new ThinCastleDiscordBot({ botBin: bin, roomEnterGreetText: 'entered', postMatchThanksText: 'thanks' });
  const sends = [];
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  bot.log = () => {};
  bot.sendChannelMessage = async (channel, content) => {
    assert.equal(channel, '1');
    sends.push(content);
    if (content.startsWith('entered')) await pending;
  };
  const state = { channelId: '1', tier: 'default' };
  bot.activeMatch = state;
  bot.launchCastleMatch(state);
  try {
    const [code] = await once(state.child, 'close');
    assert.equal(code, 0);
    assert.equal(sends.length, 1);
    assert.match(sends[0], /^entered\n/);
  } finally {
    release();
  }
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(sends.slice(1), ['thanks']);
});

test('spawn error releases the room before close and preserves a newer reservation', async t => {
  const bot = new ThinCastleDiscordBot({ botBin: join(fixtureDir(t), 'missing') });
  const failed = { channelId: '1', tier: 'default' };
  const newer = { channelId: '1', tier: 'mercy' };
  const sends = [];
  bot.log = () => {};
  bot.sendChannelMessage = async (_, content) => { sends.push(content); };
  bot.activeMatch = failed;
  bot.launchCastleMatch(failed);
  let reservationAtError;
  failed.child.once('error', () => {
    reservationAtError = bot.activeMatch;
    bot.activeMatch = newer;
  });
  await new Promise(resolve => failed.child.once('close', resolve));
  assert.equal(reservationAtError, null);
  assert.equal(bot.activeMatch, newer);
  assert.deepEqual(sends, ['現在部屋が利用できません']);
});
