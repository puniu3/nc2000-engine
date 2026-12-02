#!/usr/bin/env node
/**
 * Thin Discord Gateway adapter for Gym Leader's Castle (`#2000-一撃なし`).
 *
 * Zero dependency on `nc2000-engine` source, WASM, `live-search.json`, or `pbs-client.js`.
 * Spawns the upstream-built native `nc2000-bot castle --events-stdout` binary and speaks
 * the language-agnostic NDJSON stdout event contract (`docs/BOT-BINARY-BOUNDARY.md`).
 *
 * Dependencies: Node >= 18 + `ws` (`npm install ws`).
 */
'use strict';

const fs = require('fs');
const path = require('path');
const readline = require('readline');
const { spawn } = require('child_process');
const WebSocket = require('ws');

const K_ROOM_URL = 'http://psense.lib.net/PBS/_/K/PS.cgi';
const K_ROOM_LINK = 'http://psense.lib.net/PBS/_/K/PS.cgi?ACTION=TITLE';
const DEFAULT_APPROVED_CHANNEL_ID = '989231786288611388';
const DISCORD_REST_TIMEOUT_MS = 10000;
const GATEWAY_RECONNECT_DELAY_MS = 5000;
const FATAL_GATEWAY_CLOSE_CODES = new Set([4004, 4010, 4011, 4012, 4013, 4014]);

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith('--')) {
        out[key] = next;
        i++;
      } else {
        out[key] = true;
      }
    }
  }
  return out;
}

function normalizeFullwidthAscii(str) {
  return String(str || '')
    .replace(/\u3000/g, ' ')
    .replace(/[Ａ-Ｚａ-ｚ０-９]/g, ch =>
      String.fromCharCode(ch.charCodeAt(0) - 0xfee0)
    );
}

function detectRequestedTier(rawText) {
  const norm = normalizeFullwidthAscii(String(rawText || '')).toLowerCase();
  const mercyKeywords = [
    '手加減', 'てかげん', 'ハンデ', '別パ', 'サブパ', 'サブ',
    'tier a', 'tiera', 'tier-a', 'tier1', 'tier 1',
    '弱め', 'やさしく', '優しく', 'mercy', 'handicap',
  ];
  return mercyKeywords.some(kw => norm.includes(kw)) ? 'mercy' : 'default';
}

function parseChallengeMention(msg, botUserId) {
  if (!msg || !botUserId) return null;
  if (msg.author?.id === botUserId || msg.author?.bot) return null;
  const content = String(msg.content || '');
  const mentioned =
    (Array.isArray(msg.mentions) && msg.mentions.some(u => u && u.id === botUserId)) ||
    content.includes(`<@${botUserId}>`) ||
    content.includes(`<@!${botUserId}>`);
  if (!mentioned) return null;
  return {
    tier: detectRequestedTier(content),
    challengerId: msg.author?.id || null,
    challengerName:
      msg.member?.nick || msg.author?.global_name || msg.author?.username || 'Challenger',
  };
}

function parseNonNegativeInt(raw, fallback) {
  if (raw === undefined || raw === null) return fallback;
  const s = String(raw).trim();
  if (!/^\d+$/.test(s)) return fallback;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : fallback;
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

  const rawChannel =
    cliArgs.channel ??
    process.env.APPROVED_CHANNEL_ID ??
    fileCfg.approvedChannelId ??
    DEFAULT_APPROVED_CHANNEL_ID;
  const approvedChannelId = String(rawChannel).trim() || DEFAULT_APPROVED_CHANNEL_ID;

  return {
    discordToken: cliArgs.token || process.env.DISCORD_TOKEN || fileCfg.discordToken || '',
    botBin: path.resolve(
      cliArgs['bot-bin'] || process.env.NC2000_BOT_BIN || fileCfg.botBin || './nc2000-bot'
    ),
    approvedChannelId,
    pbsName: cliArgs.name || process.env.PBS_NAME || fileCfg.pbsName || 'NC2000Bot',
    pbsPass: cliArgs.pass || process.env.PBS_PASS || fileCfg.pbsPass || 'nc2000pass',
    pbsMsg: cliArgs.msg || process.env.PBS_MSG || fileCfg.pbsMsg || 'よろしくお願いします',
    replyTriggerText:
      cliArgs['reply-text'] ?? process.env.REPLY_TRIGGER_TEXT ?? fileCfg.replyTriggerText ?? '応戦します',
    replyMode: cliArgs['reply-mode'] || process.env.REPLY_MODE || fileCfg.replyMode || 'reply',
    roomEnterGreetText:
      cliArgs['greet-text'] ?? process.env.ROOM_ENTER_GREET_TEXT ?? fileCfg.roomEnterGreetText ?? 'よろしくお願いします',
    postMatchThanksText:
      cliArgs['thanks-text'] ?? process.env.POST_MATCH_THANKS_TEXT ?? fileCfg.postMatchThanksText ?? 'ありがとうございました',
    hostTimeoutSec: parseNonNegativeInt(
      cliArgs['host-timeout-sec'] ?? process.env.HOST_TIMEOUT_SEC ?? fileCfg.hostTimeoutSec,
      240
    ),
    logDir: cliArgs['log-dir'] || process.env.NC2000_LOG_DIR || fileCfg.logDir || '',
    stateDir: cliArgs['state-dir'] || process.env.NC2000_STATE_DIR || fileCfg.stateDir || '',
    nameSalt: cliArgs['name-salt'] || process.env.NC2000_LOG_SALT || fileCfg.nameSalt || '',
    teamDir: cliArgs['team-dir'] || process.env.PBS_TEAM_DIR || fileCfg.teamDir || '',
    observeOnly: Boolean(cliArgs.observe || fileCfg.observeOnly),
    dryRunPbs: Boolean(cliArgs['dry-run-pbs'] || fileCfg.dryRunPbs),
  };
}

class ThinCastleDiscordBot {
  constructor(config) {
    this.config = config;
    this.botUserId = null;
    this.botUsername = null;
    this.ws = null;
    this.heartbeatTimer = null;
    this.heartbeatJitterTimer = null;
    this.reconnectTimer = null;
    this.heartbeatAcked = true;
    this.lastSeq = null;
    this.activeMatch = null;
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

  scheduleReconnect(delayMs = GATEWAY_RECONNECT_DELAY_MS) {
    if (this.reconnectTimer) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.startGateway();
    }, delayMs);
  }

  sendHeartbeat(ws) {
    if (this.ws !== ws || ws.readyState !== WebSocket.OPEN) return;
    if (!this.heartbeatAcked) {
      this.log('Discord Gateway heartbeat ACK missed (zombie connection); terminating socket.');
      this.clearHeartbeatTimers();
      ws.terminate();
      return;
    }
    this.heartbeatAcked = false;
    try {
      ws.send(JSON.stringify({ op: 1, d: this.lastSeq }));
    } catch (err) {
      this.log(`Discord Gateway heartbeat send error: ${err.message}`);
      this.clearHeartbeatTimers();
      ws.terminate();
    }
  }

  async sendChannelMessage(channelId, content, replyToMessageId = null) {
    const body = {
      content,
      allowed_mentions: { parse: ['users'], replied_user: true },
    };
    if (replyToMessageId) {
      body.message_reference = { message_id: replyToMessageId, fail_if_not_exists: false };
    }
    try {
      const res = await fetch(`https://discord.com/api/v10/channels/${channelId}/messages`, {
        method: 'POST',
        headers: {
          Authorization: `Bot ${this.config.discordToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(DISCORD_REST_TIMEOUT_MS),
      });
      if (!res.ok) {
        const text = await res.text().catch(() => '');
        this.log(`Discord REST POST failed (${res.status}): ${text.slice(0, 200)}`);
      }
    } catch (err) {
      this.log(`Discord REST error: ${err.message}`);
    }
  }

  async handleMessage(msg) {
    if (!msg) return;
    const channelId = String(msg.channel_id || '');
    if (channelId !== this.config.approvedChannelId) return;
    if (msg.author?.id && msg.author.id === this.botUserId) return;

    if (this.config.observeOnly) {
      this.log(`[OBSERVE] ch=${channelId} tier=${detectRequestedTier(msg.content)}`);
      return;
    }

    const challenge = parseChallengeMention(msg, this.botUserId);
    if (!challenge) return;

    if (this.activeMatch) {
      await this.sendChannelMessage(
        channelId,
        `現在 ${this.activeMatch.roomLabel}で対戦中です。終了後にまたお声がけください！`,
        msg.id
      );
      return;
    }

    // Reserve synchronously before awaiting Discord REST to prevent concurrent double-accepts.
    const matchState = { channelId, tier: challenge.tier, roomLabel: '第K', child: null };
    this.activeMatch = matchState;

    this.log(`Challenge accepted (tier=${challenge.tier}); launching native nc2000-bot castle in Room K.`);
    try {
      if (this.config.replyTriggerText) {
        if (this.config.replyMode === 'mention' && challenge.challengerId) {
          await this.sendChannelMessage(channelId, `<@${challenge.challengerId}> ${this.config.replyTriggerText}`);
        } else if (this.config.replyMode === 'plain') {
          await this.sendChannelMessage(channelId, this.config.replyTriggerText);
        } else {
          await this.sendChannelMessage(channelId, this.config.replyTriggerText, msg.id);
        }
      }
      this.launchCastleMatch(matchState);
    } catch (err) {
      if (this.activeMatch === matchState && !matchState.child) {
        this.activeMatch = null;
      }
      throw err;
    }
  }

  launchCastleMatch(matchState) {
    const { channelId, tier } = matchState;
    const cliArgs = [
      'castle',
      '--room', K_ROOM_URL,
      '--name', this.config.pbsName,
      '--pass', this.config.pbsPass,
      '--msg', this.config.pbsMsg,
      '--tier', tier,
      '--games', '1',
      '--mode', 'host',
      '--host-timeout-sec', String(this.config.hostTimeoutSec),
      '--events-stdout',
    ];
    if (this.config.logDir) cliArgs.push('--log-dir', this.config.logDir);
    if (this.config.stateDir) cliArgs.push('--state-dir', this.config.stateDir);
    if (this.config.nameSalt) cliArgs.push('--name-salt', this.config.nameSalt);
    if (this.config.teamDir) cliArgs.push('--team-dir', this.config.teamDir);

    if (this.config.dryRunPbs) {
      this.log(`[DRY-RUN] Would spawn: ${this.config.botBin} ${cliArgs.join(' ')}`);
      if (this.activeMatch === matchState) this.activeMatch = null;
      return;
    }

    const child = spawn(this.config.botBin, cliArgs, {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    matchState.child = child;

    let entryReplied = false;
    let entryReplyPromise = Promise.resolve();
    let matchSummary = null;

    const respondEntry = (status, reason) => {
      if (entryReplied) return entryReplyPromise;
      entryReplied = true;
      this.log(`Castle entry_status=${status} reason=${reason || 'none'}`);
      entryReplyPromise = (async () => {
        if (status === 'success') {
          await this.sendChannelMessage(channelId, `${this.config.roomEnterGreetText}\n${K_ROOM_LINK}`);
        } else {
          await this.sendChannelMessage(channelId, '現在部屋が利用できません');
        }
      })();
      return entryReplyPromise;
    };

    const rl = readline.createInterface({ input: child.stdout });
    rl.on('line', line => {
      let ev;
      try {
        ev = JSON.parse(line);
      } catch {
        return;
      }
      if (ev.event === 'entry_status') {
        void respondEntry(ev.status, ev.reason);
      } else if (ev.event === 'match_end') {
        matchSummary = ev;
      }
    });

    child.stderr.on('data', chunk => process.stderr.write(chunk));

    child.on('error', err => {
      rl.close();
      if (this.activeMatch === matchState) this.activeMatch = null;
      this.log(`nc2000-bot process error: ${err.message}`);
      void respondEntry('failed', 'process_error');
    });

    child.on('close', async code => {
      rl.close();
      if (this.activeMatch === matchState) this.activeMatch = null;
      if (!entryReplied) {
        await respondEntry('failed', 'process_closed_before_entry');
      } else {
        await entryReplyPromise;
      }
      const decisions = matchSummary?.decisions ?? 0;
      const timedOut = Boolean(matchSummary?.timed_out);
      const outcome = matchSummary?.outcome ?? 'UNKNOWN';
      this.log(`nc2000-bot exited code=${code} outcome=${outcome} decisions=${decisions} timedOut=${timedOut}`);
      if (decisions > 0 && !timedOut && this.config.postMatchThanksText) {
        await this.sendChannelMessage(channelId, this.config.postMatchThanksText);
      }
    });
  }

  startGateway() {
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

    // Fresh IDENTIFY session: never carry over a sequence number from a prior socket.
    this.lastSeq = null;
    this.heartbeatAcked = true;

    const ws = new WebSocket('wss://gateway.discord.gg/?v=10&encoding=json');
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
          ws.send(JSON.stringify({
            op: 2,
            d: {
              token: this.config.discordToken,
              intents: (1 << 0) | (1 << 9) | (1 << 12) | (1 << 15),
              properties: { os: process.platform, browser: 'nc2000-thin-discord', device: 'nc2000-thin-discord' },
            },
          }));
          break;
        }
        case 11:
          this.heartbeatAcked = true;
          break;
        case 1:
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ op: 1, d: this.lastSeq }));
          }
          break;
        case 7:
        case 9:
          this.log(`Discord Gateway requested reconnect (op ${pkt.op}); resetting socket.`);
          this.clearHeartbeatTimers();
          ws.terminate();
          break;
        case 0:
          if (pkt.t === 'READY') {
            this.botUserId = pkt.d?.user?.id || null;
            this.botUsername = pkt.d?.user?.username || 'Bot';
            this.log(
              `READY as ${this.botUsername} (id=${this.botUserId}) watching channel=${this.config.approvedChannelId} botBin=${this.config.botBin}.`
            );
          } else if (pkt.t === 'MESSAGE_CREATE') {
            this.handleMessage(pkt.d).catch(err => this.log(`Error: ${err.message}`));
          }
          break;
        default:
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
        console.error(`[discord-bot] FATAL gateway close code ${code}; check token and MESSAGE CONTENT intent.`);
        process.exit(1);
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
  const cliArgs = parseArgs(process.argv);
  const config = loadConfig(cliArgs);
  if (!config.discordToken) {
    console.error('[discord-bot] Missing discordToken (set DISCORD_TOKEN or pbs-bot.config.json).');
    process.exit(1);
  }
  const bot = new ThinCastleDiscordBot(config);
  bot.startGateway();
}

module.exports = { detectRequestedTier, parseChallengeMention, loadConfig, ThinCastleDiscordBot };
