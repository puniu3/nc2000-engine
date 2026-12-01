const assert = require('node:assert/strict');
const { test } = require('node:test');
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
