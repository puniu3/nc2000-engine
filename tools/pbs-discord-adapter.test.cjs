'use strict';

const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const { readFileSync } = require('node:fs');
const { PassThrough } = require('node:stream');
const { test } = require('node:test');
const { compileFunction } = require('node:vm');

const filename = require.resolve('./pbs-discord-bot.thin.js');
const load = compileFunction(readFileSync(filename, 'utf8'),
  ['require', 'module', '__dirname', 'setTimeout', 'clearTimeout', 'fetch', 'process'], { filename });
const tick = () => new Promise(resolve => setImmediate(resolve));

function fixture(fetch = assert.fail) {
  const children = [];
  const timers = [];
  const replies = [];
  const sockets = [];
  const sent = [];
  class Socket extends EventEmitter {
    static OPEN = 1;
    constructor() {
      super();
      this.readyState = Socket.OPEN;
      sockets.push(this);
    }
    send(json) { sent.push(JSON.parse(json)); }
    terminate() { this.emit('close', 1006); }
    close(code) { this.emit('close', code); }
  }
  function spawn(bin, args) {
    const child = Object.assign(new EventEmitter(), {
      bin, args, stdout: new PassThrough(), stderr: new PassThrough(), signals: [],
      kill(signal) { this.signals.push(signal); this.killed = true; },
    });
    children.push(child);
    return child;
  }
  const imports = name => {
    if (name === 'ws') return Socket;
    if (name === 'child_process') return { spawn };
    assert.ok(['readline', 'path', 'fs'].includes(name), 'unexpected dependency ' + name);
    return require(name);
  };
  const later = (callback, ms) => {
    const timer = { callback, ms, unref() {} };
    timers.push(timer);
    return timer;
  };
  const module = { exports: {} };
  load(imports, module, __dirname, later, () => {}, fetch,
    { platform: process.platform, exit: assert.fail });
  const bot = new module.exports.MinimalCastleDiscordBot({
    botBin: '/test/bot', approvedChannelId: 'room', room: 'K', pbsName: 'Red',
    pbsPass: 'test', pbsMsg: 'Hi', hostTimeoutSec: 30, roomEnterGreetText: 'Entered',
  });
  bot.botUserId = '42';
  bot.log = () => {};
  bot.sendChannelMessage = async (channel, content, reference) => {
    replies.push({ channel, content, reference });
    return true;
  };
  return { bot, children, replies, sockets, sent, timers };
}

function challenge(extra = {}) {
  return { id: 'm1', channel_id: 'room', author: { id: '7' }, mentions: [{ id: '42' }],
    content: '<@42>', ...extra };
}

function entry(child) {
  child.stdout.write('{"event":"entry_status","status":"success","room_url":"http://castle.invalid/PBS/_/K/PS.cgi"}\n');
}

test('approved mention launches once, returns the native room link and terminates its child on shutdown', async () => {
  const { bot, children, replies } = fixture();
  await bot.handleMessage(challenge({ channel_id: 'other' }));
  await bot.handleMessage(challenge({ author: { id: '7', bot: true } }));
  assert.equal(children.length, 0);
  await Promise.all([bot.handleMessage(challenge()), bot.handleMessage(challenge({ id: 'm2' }))]);
  assert.equal(children.length, 1);
  const [child] = children;
  assert.ok(child.args.includes('--events-stdout'));
  assert.deepEqual(child.args.slice(0, 7), ['castle', '--room', 'K', '--mode', 'host', '--games', '1']);
  assert.equal(replies[0].reference, 'm2');
  entry(child);
  await tick();
  assert.deepEqual(replies[1], {
    channel: 'room', reference: 'm1', content: 'Entered\nhttp://castle.invalid/PBS/_/K/PS.cgi?ACTION=TITLE',
  });
  bot.shutdown('SIGTERM');
  assert.deepEqual(child.signals, ['SIGTERM']);
  child.stdout.end();
  child.emit('close', 0);
  await tick();
  assert.equal(replies.length, 2);
  assert.equal(bot.activeMatch, null);
});

test('mention syntax quoted inside a code span does not start a match', async () => {
  const { bot, children } = fixture();
  await bot.handleMessage(challenge({ mentions: [], content: 'Use the syntax `<@42>`.' }));
  assert.equal(children.length, 0, 'Gateway reported zero mentions');
});

test('an undelivered success greeting cannot change a successful entry into an unavailable room', async () => {
  const { bot, children } = fixture();
  const messages = [];
  bot.sendChannelMessage = async (_, text) => {
    messages.push(text);
    return messages.length > 1;
  };
  await bot.handleMessage(challenge());
  entry(children[0]);
  await tick();
  children[0].stdout.end();
  children[0].emit('close', 0);
  await tick();
  assert.equal(bot.activeMatch, null);
  assert.match(messages[0], /ACTION=TITLE/);
  assert.ok(messages.every(message => !message.includes('利用できません')), JSON.stringify(messages));
});

for (const [code, label] of [[4007, 'invalid sequence'], [4009, 'session timed out']]) {
  test('Gateway reconnect identifies a fresh session after ' + label, () => {
    const { bot, sockets, sent, timers } = fixture();
    const packet = (socket, data) => socket.emit('message', Buffer.from(JSON.stringify(data)));
    bot.startGateway();
    const hello = { op: 10, d: { heartbeat_interval: 45000 } };
    packet(sockets[0], hello);
    assert.equal(sent.at(-1).op, 2);
    packet(sockets[0], { op: 0, s: 17, t: 'READY', d: { session_id: 'old', user: { id: '42' } } });
    sockets[0].emit('close', code);
    timers.at(-1).callback();
    packet(sockets[1], hello);
    assert.equal(sent.at(-1).op, 2, 'reconnected with the invalidated session');
  });
}

test('Discord REST waits out a long retry_after before sending again', async () => {
  let attempts = 0;
  const { bot, timers } = fixture(async () => {
    attempts++;
    if (attempts === 1) {
      return { status: 429, ok: false, text: async () => '{"retry_after":30}' };
    }
    return { status: 200, ok: true };
  });
  delete bot.sendChannelMessage; // Exercise the real REST method with a fake clock and fetch.
  const delivery = bot.sendChannelMessage('room', 'Entered', 'm1');
  await tick();
  assert.equal(attempts, 1);
  const [retry] = timers;
  retry.callback();
  assert.equal(await delivery, true);
  assert.ok(retry.ms >= 30000, '30-second retry_after shortened to ' + retry.ms + ' ms');
});
