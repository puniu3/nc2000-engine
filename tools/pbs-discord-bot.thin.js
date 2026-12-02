#!/usr/bin/env node
/**
 * Minimal Discord Gateway adapter for Gym Leader's Castle (`PS.cgi`).
 *
 * Single responsibility: listen for @mention in the approved channel, spawn
 * `nc2000-bot castle --events-stdout` to enter the room, and reply with the room link
 * (or unavailable notice). Terminates any active child on SIGINT/SIGTERM.
 *
 * Dependencies: Node >= 18 + `ws` (`npm install ws`).
 */
'use strict';

const fs = require('fs');
const path = require('path');
const readline = require('readline');
const { spawn } = require('child_process');
const WebSocket = require('ws');

const DEFAULT_ROOM = 'K';
const DEFAULT_APPROVED_CHANNEL_ID = '989231786288611388';
const DISCORD_REST_TIMEOUT_MS = 10000;
const DISCORD_REST_MAX_ATTEMPTS = 3;
const RECONNECT_BASE_MS = 5000;
const RECONNECT_MAX_MS = 60000;
const DEFAULT_GATEWAY_URL = 'wss://gateway.discord.gg';
const FATAL_GATEWAY_CLOSE_CODES = new Set([4004, 4010, 4011, 4012, 4013, 4014]);
const NON_RESUMABLE_CLOSE_CODES = new Set([1000, 1001, 4007, 4009]);

const ROOM_ALIASES = {
  '第1': 'C', '第一': 'C', '第１': 'C',
  '第2': 'D', '第二': 'D', '第２': 'D',
  '第3': 'E', '第三': 'E', '第３': 'E',
  '第4': 'F', '第四': 'F', '第４': 'F',
  '第5': 'G', '第五': 'G', '第５': 'G',
  '第6': 'H', '第六': 'H', '第６': 'H',
};

function sleepMs(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function gatewayUrlWithParams(baseUrl) {
  const u = new URL(baseUrl || DEFAULT_GATEWAY_URL);
  u.searchParams.set('v', '10');
  u.searchParams.set('encoding', 'json');
  return u.toString();
}

const VALUE_FLAGS = new Set([
  'config', 'token', 'bot-bin', 'channel', 'room', 'name', 'pass', 'msg',
  'greet-text', 'host-timeout-sec', 'log-dir', 'team-dir',
]);

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const key = a.slice(2);
    if (!VALUE_FLAGS.has(key)) continue;
    const next = argv[i + 1];
    if (next !== undefined && !next.startsWith('--')) {
      out[key] = next;
      i++;
    }
  }
  return out;
}

function parseNonNegativeInt(raw, fallback) {
  if (raw === undefined || raw === null) return fallback;
  const s = String(raw).trim();
  if (!/^\d+$/.test(s)) return fallback;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : fallback;
}

function roomTitleLink(room) {
  const trimmed = String(room || DEFAULT_ROOM).trim();
  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    try {
      const u = new URL(trimmed);
      u.hash = '';
      u.searchParams.set('ACTION', 'TITLE');
      return u.toString();
    } catch {
      return trimmed;
    }
  }
  const mapped = ROOM_ALIASES[trimmed] || trimmed;
  const ascii = mapped.replace(/[Ａ-Ｚａ-ｚ]/g, ch =>
    String.fromCharCode(ch.charCodeAt(0) - 0xfee0)
  );
  const tag = /^[A-Za-z]$/.test(ascii) ? ascii.toUpperCase() : DEFAULT_ROOM;
  return `http://psense.lib.net/PBS/_/${tag}/PS.cgi?ACTION=TITLE`;
}

function isChallengeMention(msg, botUserId) {
  if (!msg || !botUserId) return false;
  if (msg.author?.id === botUserId || msg.author?.bot) return false;
  // When Discord supplies the parsed `mentions` array, treat it as authoritative so
  // mention syntax quoted inside code spans (`<@id>`) cannot false-trigger a match.
  if (Array.isArray(msg.mentions)) {
    return msg.mentions.some(u => u && u.id === botUserId);
  }
  const content = String(msg.content || '');
  return content.includes(`<@${botUserId}>`) || content.includes(`<@!${botUserId}>`);
}

function loadConfig(cliArgs = {}) {
  const candidates = [
    cliArgs.config ? path.resolve(String(cliArgs.config)) : null,
    path.resolve(process.cwd(), 'pbs-bot.config.json'),
    path.resolve(__dirname, 'pbs-bot.config.json'),
  ].filter(Boolean);

  let fileCfg = {};
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      fileCfg = JSON.parse(fs.readFileSync(p, 'utf8'));
      console.log(`[discord-bot] Loaded configuration from ${p}`);
      break;
    }
  }

  const strOpt = (a, b, c, def) => {
    for (const v of [a, b, c]) {
      if (typeof v === 'string' && v.trim() !== '') return v;
    }
    return def;
  };

  return {
    discordToken: strOpt(cliArgs.token, process.env.DISCORD_TOKEN, fileCfg.discordToken, ''),
    botBin: path.resolve(
      strOpt(cliArgs['bot-bin'], process.env.NC2000_BOT_BIN, fileCfg.botBin, './nc2000-bot')
    ),
    approvedChannelId: strOpt(
      cliArgs.channel,
      process.env.APPROVED_CHANNEL_ID,
      fileCfg.approvedChannelId !== undefined ? String(fileCfg.approvedChannelId) : '',
      DEFAULT_APPROVED_CHANNEL_ID
    ),
    room: strOpt(cliArgs.room, process.env.PBS_ROOM, fileCfg.room, DEFAULT_ROOM),
    pbsName: strOpt(cliArgs.name, process.env.PBS_NAME, fileCfg.pbsName, 'NC2000Bot'),
    pbsPass: strOpt(cliArgs.pass, process.env.PBS_PASS, fileCfg.pbsPass, 'nc2000pass'),
    pbsMsg: strOpt(cliArgs.msg, process.env.PBS_MSG, fileCfg.pbsMsg, 'よろしくお願いします'),
    roomEnterGreetText: strOpt(
      cliArgs['greet-text'],
      process.env.ROOM_ENTER_GREET_TEXT,
      fileCfg.roomEnterGreetText,
      'よろしくお願いします'
    ),
    hostTimeoutSec: parseNonNegativeInt(
      cliArgs['host-timeout-sec'] ?? process.env.HOST_TIMEOUT_SEC ?? fileCfg.hostTimeoutSec,
      240
    ),
    logDir: strOpt(cliArgs['log-dir'], process.env.NC2000_LOG_DIR, fileCfg.logDir, ''),
    teamDir: strOpt(cliArgs['team-dir'], process.env.PBS_TEAM_DIR, fileCfg.teamDir, ''),
  };
}

class MinimalCastleDiscordBot {
  constructor(config) {
    this.config = config;
    this.botUserId = null;
    this.ws = null;
    this.heartbeatTimer = null;
    this.heartbeatJitterTimer = null;
    this.reconnectTimer = null;
    this.reconnectDelayMs = RECONNECT_BASE_MS;
    this.heartbeatAcked = true;
    this.lastSeq = null;
    this.sessionId = null;
    this.resumeGatewayUrl = null;
    this.activeMatch = null;
    this.shuttingDown = false;
  }

  log(msg) {
    console.log(`[discord-bot ${new Date().toISOString()}] ${msg}`);
  }

  clearHeartbeatTimers() {
    if (this.heartbeatJitterTimer) {
      clearTimeout(this.heartbeatJitterTimer);
      this.heartbeatJitterTimer = null;
    }
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  scheduleReconnect() {
    if (this.shuttingDown || this.reconnectTimer) return;
    const delay = this.reconnectDelayMs;
    this.reconnectDelayMs = Math.min(RECONNECT_MAX_MS, this.reconnectDelayMs * 2);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.startGateway();
    }, delay);
  }

  safeWsSend(ws, payload) {
    if (this.ws !== ws || ws.readyState !== WebSocket.OPEN) return false;
    try {
      ws.send(JSON.stringify(payload));
      return true;
    } catch (err) {
      this.log(`Gateway send error: ${err.message}`);
      this.clearHeartbeatTimers();
      try { ws.terminate(); } catch {}
      return false;
    }
  }

  sendHeartbeat(ws) {
    if (this.ws !== ws || ws.readyState !== WebSocket.OPEN) return;
    if (!this.heartbeatAcked) {
      this.log('Gateway heartbeat ACK missed; reconnecting.');
      this.clearHeartbeatTimers();
      try { ws.terminate(); } catch {}
      return;
    }
    this.heartbeatAcked = false;
    this.safeWsSend(ws, { op: 1, d: this.lastSeq });
  }

  async sendChannelMessage(channelId, content, replyToMessageId = null) {
    const body = {
      content,
      allowed_mentions: { parse: ['users'], replied_user: true },
    };
    if (replyToMessageId) {
      body.message_reference = { message_id: replyToMessageId, fail_if_not_exists: false };
    }
    const payload = JSON.stringify(body);
    for (let attempt = 1; attempt <= DISCORD_REST_MAX_ATTEMPTS; attempt++) {
      try {
        const res = await fetch(`https://discord.com/api/v10/channels/${channelId}/messages`, {
          method: 'POST',
          headers: {
            Authorization: `Bot ${this.config.discordToken}`,
            'Content-Type': 'application/json',
          },
          body: payload,
          signal: AbortSignal.timeout(DISCORD_REST_TIMEOUT_MS),
        });
        if (res.ok) return true;
        const text = await res.text().catch(() => '');
        if (res.status === 429 && attempt < DISCORD_REST_MAX_ATTEMPTS) {
          let retryMs = 1000;
          try {
            const parsed = JSON.parse(text);
            if (typeof parsed.retry_after === 'number' && Number.isFinite(parsed.retry_after)) {
              retryMs = Math.ceil(parsed.retry_after * 1000);
            }
          } catch {
            const hdr = Number(res.headers?.get?.('retry-after'));
            if (Number.isFinite(hdr) && hdr > 0) retryMs = Math.ceil(hdr * 1000);
          }
          retryMs = Math.max(100, Math.min(120000, retryMs));
          this.log(`Discord REST 429 rate-limited; retrying in ${retryMs}ms (attempt ${attempt}/${DISCORD_REST_MAX_ATTEMPTS}).`);
          await sleepMs(retryMs);
          continue;
        }
        if (res.status >= 500 && attempt < DISCORD_REST_MAX_ATTEMPTS) {
          this.log(`Discord REST POST ${res.status}; retrying (attempt ${attempt}/${DISCORD_REST_MAX_ATTEMPTS}).`);
          await sleepMs(500 * attempt);
          continue;
        }
        this.log(`Discord REST POST failed (${res.status}): ${text.slice(0, 200)}`);
        return false;
      } catch (err) {
        this.log(`Discord REST error (attempt ${attempt}/${DISCORD_REST_MAX_ATTEMPTS}): ${err.message}`);
        if (attempt < DISCORD_REST_MAX_ATTEMPTS) {
          await sleepMs(500 * attempt);
          continue;
        }
        return false;
      }
    }
    return false;
  }

  async handleMessage(msg) {
    if (this.shuttingDown || !msg) return;
    const channelId = String(msg.channel_id || '');
    if (channelId !== this.config.approvedChannelId) return;
    if (!isChallengeMention(msg, this.botUserId)) return;

    if (this.activeMatch) {
      await this.sendChannelMessage(
        channelId,
        '現在対戦中です。終了後にまたお声がけください！',
        msg.id
      );
      return;
    }

    // Reserve synchronously to block concurrent double-launches.
    const matchState = { channelId, replyToId: msg.id, child: null };
    this.activeMatch = matchState;
    this.launchCastleMatch(matchState);
  }

  launchCastleMatch(matchState) {
    const { channelId, replyToId } = matchState;
    const cliArgs = [
      'castle',
      '--room', this.config.room,
      '--mode', 'host',
      '--games', '1',
      '--name', this.config.pbsName,
      '--pass', this.config.pbsPass,
      '--msg', this.config.pbsMsg,
      '--host-timeout-sec', String(this.config.hostTimeoutSec),
      '--events-stdout',
    ];
    if (this.config.logDir) cliArgs.push('--log-dir', this.config.logDir);
    if (this.config.teamDir) cliArgs.push('--team-dir', this.config.teamDir);

    this.log(`Spawning nc2000-bot castle (room=${this.config.room}).`);
    const child = spawn(this.config.botBin, cliArgs, {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    matchState.child = child;

    let entryReplied = false;
    let entryStatusReceived = false;
    let entryReplyInFlight = null;
    const respondEntry = (status, reason, roomUrl = null) => {
      if (entryReplied) return Promise.resolve(true);
      if (entryReplyInFlight) return entryReplyInFlight;
      this.log(`Castle entry_status=${status} reason=${reason || 'none'}`);
      const linkTarget = roomUrl || this.config.room;
      const text =
        status === 'success'
          ? `${this.config.roomEnterGreetText}\n${roomTitleLink(linkTarget)}`
          : '現在部屋が利用できません';
      const p = this.sendChannelMessage(channelId, text, replyToId)
        .then(ok => {
          if (ok) entryReplied = true;
          return ok;
        })
        .finally(() => {
          if (entryReplyInFlight === p) entryReplyInFlight = null;
        });
      entryReplyInFlight = p;
      return p;
    };

    const rl = readline.createInterface({ input: child.stdout });
    rl.on('line', line => {
      const trimmed = line.trim();
      if (!trimmed.startsWith('{')) return;
      let ev;
      try { ev = JSON.parse(trimmed); } catch { return; }
      if (ev.event === 'entry_status') {
        entryStatusReceived = true;
        void respondEntry(ev.status, ev.reason, ev.room_url || null);
      }
    });

    child.stderr.on('data', chunk => process.stderr.write(chunk));

    let settled = false;
    const finish = async reason => {
      if (settled) return;
      settled = true;
      rl.close();
      if (entryReplyInFlight) {
        await entryReplyInFlight;
      }
      if (!entryReplied && !entryStatusReceived) {
        await respondEntry('failed', reason);
      }
      if (this.activeMatch === matchState) this.activeMatch = null;
    };

    child.on('error', err => {
      this.log(`nc2000-bot process error: ${err.message}`);
      void finish('process_error');
    });

    child.on('close', code => {
      this.log(`nc2000-bot exited (code=${code}).`);
      void finish('process_closed_before_entry');
    });
  }

  shutdown(signal, exitCode = 0) {
    if (this.shuttingDown) return;
    this.shuttingDown = true;
    this.log(`Received ${signal}; shutting down.`);
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.clearHeartbeatTimers();
    if (this.ws) {
      try { this.ws.close(1000); } catch {}
      this.ws = null;
    }
    if (this.activeMatch?.child && !this.activeMatch.child.killed) {
      try { this.activeMatch.child.kill('SIGTERM'); } catch {}
    }
    setTimeout(() => process.exit(exitCode), 200).unref();
  }

  clearSession() {
    this.sessionId = null;
    this.resumeGatewayUrl = null;
    this.lastSeq = null;
  }

  startGateway() {
    if (this.shuttingDown) return;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.clearHeartbeatTimers();
    if (this.ws) {
      const prev = this.ws;
      this.ws = null;
      try { prev.terminate(); } catch {}
    }

    const canResume = Boolean(this.sessionId && this.lastSeq !== null);
    this.heartbeatAcked = true;

    const url = gatewayUrlWithParams(canResume ? this.resumeGatewayUrl : DEFAULT_GATEWAY_URL);
    const ws = new WebSocket(url);
    this.ws = ws;

    ws.on('message', raw => {
      if (this.ws !== ws) return;
      let pkt;
      try { pkt = JSON.parse(raw.toString('utf8')); } catch { return; }
      if (pkt.s !== null && pkt.s !== undefined) this.lastSeq = pkt.s;
      switch (pkt.op) {
        case 10: {
          const intervalMs = pkt.d?.heartbeat_interval || 41250;
          this.clearHeartbeatTimers();
          this.heartbeatAcked = true;
          const jitterMs = Math.max(1000, Math.floor(intervalMs * Math.random()));
          this.heartbeatJitterTimer = setTimeout(() => {
            this.heartbeatJitterTimer = null;
            this.sendHeartbeat(ws);
            if (this.ws === ws && ws.readyState === WebSocket.OPEN) {
              this.heartbeatTimer = setInterval(() => this.sendHeartbeat(ws), intervalMs);
            }
          }, jitterMs);
          if (this.sessionId && this.lastSeq !== null) {
            this.log(`Sending RESUME (session=${this.sessionId}, seq=${this.lastSeq}).`);
            this.safeWsSend(ws, {
              op: 6,
              d: {
                token: this.config.discordToken,
                session_id: this.sessionId,
                seq: this.lastSeq,
              },
            });
          } else {
            // GUILD_MESSAGES (1 << 9) alone delivers `msg.mentions` for direct @mentions
            // without requiring the privileged MESSAGE_CONTENT intent (avoids 4014 fatal close).
            this.safeWsSend(ws, {
              op: 2,
              d: {
                token: this.config.discordToken,
                intents: 1 << 9,
                properties: { os: process.platform, browser: 'nc2000-bot', device: 'nc2000-bot' },
              },
            });
          }
          break;
        }
        case 11:
          this.heartbeatAcked = true;
          break;
        case 1:
          this.safeWsSend(ws, { op: 1, d: this.lastSeq });
          break;
        case 7:
          this.log('Gateway requested RESUME reconnect (op 7).');
          this.clearHeartbeatTimers();
          try { ws.close(4000); } catch {}
          break;
        case 9:
          this.log(`Gateway INVALID_SESSION (resumable=${Boolean(pkt.d)}).`);
          if (!pkt.d) {
            this.clearSession();
          }
          this.clearHeartbeatTimers();
          try { ws.terminate(); } catch {}
          break;
        case 0:
          if (pkt.t === 'READY') {
            this.reconnectDelayMs = RECONNECT_BASE_MS;
            this.botUserId = pkt.d?.user?.id || null;
            this.sessionId = pkt.d?.session_id || null;
            this.resumeGatewayUrl = pkt.d?.resume_gateway_url || null;
            this.log(
              `READY as ${pkt.d?.user?.username || 'Bot'} (id=${this.botUserId}) channel=${this.config.approvedChannelId} room=${this.config.room}.`
            );
          } else if (pkt.t === 'RESUMED') {
            this.reconnectDelayMs = RECONNECT_BASE_MS;
            this.log('Gateway session RESUMED.');
          } else if (pkt.t === 'MESSAGE_CREATE') {
            this.handleMessage(pkt.d).catch(err => this.log(`Error: ${err.message}`));
          }
          break;
      }
    });

    ws.on('close', (code, reasonBuf) => {
      if (this.ws !== ws) return;
      this.clearHeartbeatTimers();
      this.ws = null;
      const reason = reasonBuf ? reasonBuf.toString('utf8') : '';
      this.log(`Gateway closed (code=${code}${reason ? `, reason=${reason}` : ''}).`);
      if (FATAL_GATEWAY_CLOSE_CODES.has(code)) {
        console.error(`[discord-bot] FATAL gateway close code ${code}; terminating active child and exiting.`);
        this.shutdown(`fatal_gateway_${code}`, 1);
        return;
      }
      if (NON_RESUMABLE_CLOSE_CODES.has(code)) {
        this.clearSession();
      }
      this.scheduleReconnect();
    });

    ws.on('error', err => {
      if (this.ws !== ws) return;
      this.log(`Gateway error: ${err.message}`);
    });
  }
}

if (require.main === module) {
  const config = loadConfig(parseArgs(process.argv));
  if (!config.discordToken) {
    console.error('[discord-bot] ERROR: discordToken not configured.');
    process.exit(1);
  }
  const bot = new MinimalCastleDiscordBot(config);
  process.on('SIGINT', () => bot.shutdown('SIGINT'));
  process.on('SIGTERM', () => bot.shutdown('SIGTERM'));
  bot.startGateway();
}

module.exports = {
  MinimalCastleDiscordBot,
  parseArgs,
  parseNonNegativeInt,
  roomTitleLink,
  isChallengeMention,
  loadConfig,
};
