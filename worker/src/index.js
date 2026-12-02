// FXSignals Cloudflare Worker: instant Telegram replies (commands + Groq chat), TAKE/SKIP buttons,
// and a /sync endpoint the GitHub bot calls to share alert data.
// Secrets: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, GROQ_API_KEY, TWELVEDATA_API_KEY, SYNC_SECRET. KV binding: KV.

const SYMBOLS = ["EURUSD", "GBPUSD", "USDCAD", "AUDUSD", "NZDUSD", "USDJPY", "GBPJPY", "GBPAUD", "XAUUSD"];
const PIP = { USDJPY: 0.01, GBPJPY: 0.01, XAUUSD: 0.1 };
const ROUND = { USDJPY: 1, GBPJPY: 1, XAUUSD: 50 };
const HELP = `Commands:
/signals – today's setup alerts
/open – alerts still being tracked
/score – results of the last 7 days
/levels EURUSD – key levels for a pair
/size gold 15 – lot size for a $15 gold stop (or /size EURUSD 20 pips; add balance and risk%: /size gold 15 1000 1)
Or just ask a question in plain words.`;
const SYSTEM = `You are the assistant inside a forex setup-alert Telegram bot used for DEMO-account practice by a day trader in Kenya (HFM/MT5). The bot watches EURUSD GBPUSD USDCAD AUDUSD NZDUSD USDJPY GBPJPY GBPAUD XAUUSD on H1 for: previous-day high/low break, LWMA 50/200 cross, RSI 70/30, round-number cross. Each alert gives a reference entry, SL = 1x ATR(14), TP = 2R, a session/timing window, and is tracked to SL, TP or 24h. Backtests of simple strategies (London breakout, pullbacks, range fades, NY momentum, MA votes) all FAILED to beat costs, so never claim a setup is profitable or guaranteed. Teach, explain and help the user think; use the bot data below; say when you don't know. Encourage 1% risk per trade and always using a stop. You are not a licensed advisor: don't tell the user what to do with real money. Keep answers short (under 150 words), plain English, for Telegram.
GOLD: 1 lot = 100 oz, so $1 move = $100 per lot, $1 per 0.01 lot. Gold moves ~$15-20/hour, ~$80-120/day, so on $1000 even 0.01 lot with a normal stop risks 1.5-2%. Gold usually moves opposite the US dollar and real yields; big movers: US CPI, NFP, FOMC/Fed, geopolitics, central-bank buying. Most active: London open, 15:00 London fix, NY open (13:30-15:00 GMT). The bot's 8-year gold tests found no edge after costs; stress small size, always a stop, no adding to losers.`;

const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json" } });

async function tg(env, method, payload) {
  const r = await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload) });
  return r.json();
}

async function getJSON(env, key, fallback) {
  const v = await env.KV.get(key);
  return v ? JSON.parse(v) : fallback;
}

// ---------- market data (Twelve Data) ----------
const tdSymbol = (s) => (s === "XAUUSD" ? "XAU/USD" : `${s.slice(0, 3)}/${s.slice(3)}`);

async function candles(env, sym, n = 300) {
  const u = `https://api.twelvedata.com/time_series?symbol=${encodeURIComponent(tdSymbol(sym))}&interval=1h&outputsize=${n}&timezone=UTC&apikey=${env.TWELVEDATA_API_KEY}`;
  const js = await (await fetch(u)).json();
  if (js.status !== "ok") throw new Error(js.message || "Twelve Data error");
  return js.values.reverse().map((v) => ({ t: v.datetime, o: +v.open, h: +v.high, l: +v.low, c: +v.close }));
}

async function lastPrice(env, sym) {
  const js = await (await fetch(`https://api.twelvedata.com/price?symbol=${encodeURIComponent(tdSymbol(sym))}&apikey=${env.TWELVEDATA_API_KEY}`)).json();
  if (!js.price) throw new Error(js.message || "price unavailable");
  return +js.price;
}

function wilder(values, n) {
  let out = values[0];
  for (let i = 1; i < values.length; i++) out += (values[i] - out) / n;
  return out;
}

function lwma(closes, n) {
  const s = closes.slice(-n);
  let num = 0, den = 0;
  s.forEach((c, i) => { num += c * (i + 1); den += i + 1; });
  return num / den;
}

async function levels(env, raw) {
  const sym = normSym(raw);
  if (!SYMBOLS.includes(sym)) return `Unknown symbol. Try: gold ${SYMBOLS.filter((s) => s !== "XAUUSD").join(" ")}`;
  const k = await candles(env, sym);
  const last = k[k.length - 1];
  const tr = k.slice(1).map((b, i) => Math.max(b.h - b.l, Math.abs(b.h - k[i].c), Math.abs(b.l - k[i].c)));
  const atr = wilder(tr, 14);
  const ch = k.slice(1).map((b, i) => b.c - k[i].c);
  const up = wilder(ch.map((x) => Math.max(x, 0)), 14), dn = wilder(ch.map((x) => Math.max(-x, 0)), 14);
  const rsi = 100 - 100 / (1 + up / dn);
  const today = last.t.slice(0, 10);
  const prev = k.filter((b) => b.t.slice(0, 10) < today);
  const yday = prev.filter((b) => b.t.slice(0, 10) === prev[prev.length - 1].t.slice(0, 10));
  const step = ROUND[sym] || 0.01, lo = Math.floor(last.c / step) * step;
  const closes = k.map((b) => b.c);
  const f = (x) => +x.toPrecision(6);
  return `${sym} (H1, ${last.t.slice(5, 16)} GMT)\nLast close ${f(last.c)}\nYesterday high ${f(Math.max(...yday.map((b) => b.h)))} · low ${f(Math.min(...yday.map((b) => b.l)))}\nRound levels ${f(lo)} / ${f(lo + step)}\nATR(14) ${(atr / (PIP[sym] || 0.0001)).toFixed(0)} pips · RSI ${rsi.toFixed(0)} · LWMA50 ${lwma(closes, 50) > lwma(closes, 200) ? "above" : "below"} LWMA200`;
}

const normSym = (s) => ({ GOLD: "XAUUSD", XAU: "XAUUSD" })[s.toUpperCase()] || s.toUpperCase().replace("/", "");

async function size(env, args) {
  if (args.length < 2) return "Usage: /size gold 15  (stop $15)  or  /size EURUSD 20  (stop 20 pips). Optional: balance risk%, e.g. /size gold 15 1000 1";
  const sym = normSym(args[0]);
  const stop = +args[1], balance = args[2] ? +args[2] : 1000, riskPct = args[3] ? +args[3] : 1;
  if (![stop, balance, riskPct].every(Number.isFinite)) return "Numbers only, e.g. /size gold 15 1000 1";
  if (!SYMBOLS.includes(sym)) return `Unknown symbol. Try: gold ${SYMBOLS.filter((s) => s !== "XAUUSD").join(" ")}`;
  const risk = (balance * riskPct) / 100;
  let perLot, unit;
  if (sym === "XAUUSD") { perLot = stop * 100; unit = `$${stop} stop`; }
  else {
    const pipVal = 100000 * (PIP[sym] || 0.0001), quote = sym.slice(3);
    let usd;
    if (quote === "USD") usd = pipVal;
    else if (sym.startsWith("USD")) usd = pipVal / (await lastPrice(env, sym));
    else if (quote === "JPY") usd = pipVal / (await lastPrice(env, "USDJPY"));
    else usd = pipVal * (await lastPrice(env, quote + "USD"));
    perLot = stop * usd; unit = `${stop}-pip stop`;
  }
  const lots = risk / perLot, minRisk = perLot * 0.01;
  let msg = `${sym}, ${unit}, $${balance.toLocaleString()} account, ${riskPct}% risk = $${risk.toFixed(2)}\n➡️ Size: ${lots.toFixed(3)} lots (0.01 lot risks $${minRisk.toFixed(2)})`;
  if (lots < 0.01) msg += `\n⚠️ Below the 0.01 minimum: the smallest trade risks ${((100 * minRisk) / balance).toFixed(1)}% of the account. Use a tighter stop or skip.`;
  return msg;
}

// ---------- Groq ----------
async function askGroq(env, question) {
  const snap = await getJSON(env, "snapshot", {});
  const history = await getJSON(env, "chat", []);
  const context = `Bot data (updated ${snap.updated || "unknown"}):\n${snap.signals || ""}\n${snap.open || ""}\n${snap.score || ""}`;
  const messages = [{ role: "system", content: `${SYSTEM}\n\n${context}` }, ...history.slice(-6), { role: "user", content: question }];
  const headers = { Authorization: `Bearer ${env.GROQ_API_KEY}`, "content-type": "application/json" };
  let model = (await env.KV.get("groq_model")) || "openai/gpt-oss-120b";
  const tried = [];
  for (let attempt = 0; attempt < 3; attempt++) {
    tried.push(model);
    const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST", headers, body: JSON.stringify({ model, messages, max_tokens: 400, temperature: 0.3 }) });
    if (r.ok) {
      const answer = (await r.json()).choices[0].message.content.trim();
      await env.KV.put("groq_model", model);
      await env.KV.put("chat", JSON.stringify([...history, { role: "user", content: question }, { role: "assistant", content: answer }].slice(-10)));
      return answer;
    }
    if (r.status !== 400 && r.status !== 404) return `AI chat error (${r.status}). Try again later.`;
    const models = ((await (await fetch("https://api.groq.com/openai/v1/models", { headers })).json()).data || []).map((m) => m.id);
    const skip = ["guard", "whisper", "tts", "playai", "prompt", "distil", "orpheus", "compound"];
    const ok = models.filter((m) => !skip.some((s) => m.toLowerCase().includes(s)) && !tried.includes(m))
      .sort((a, b) => (b.includes("gpt-oss-120b") - a.includes("gpt-oss-120b")) || (b.includes("70b") - a.includes("70b")));
    if (!ok.length) break;
    model = ok[0];
  }
  return "AI chat unavailable right now.";
}

// ---------- Telegram handling ----------
async function handleUpdate(env, u) {
  const chatId = String(env.TELEGRAM_CHAT_ID);
  if (u.callback_query) {
    const cq = u.callback_query;
    if (String(cq.message.chat.id) !== chatId) return;
    const [id, choice] = cq.data.split("|");
    if (id === "noop") return tg(env, "answerCallbackQuery", { callback_query_id: cq.id });
    const label = choice === "T" ? "TAKE" : "SKIP";
    const decisions = await getJSON(env, "decisions", {});
    decisions[id] = label;
    await env.KV.put("decisions", JSON.stringify(decisions));
    await tg(env, "answerCallbackQuery", { callback_query_id: cq.id, text: `Marked ${label}` });
    return tg(env, "editMessageReplyMarkup", { chat_id: cq.message.chat.id, message_id: cq.message.message_id,
      reply_markup: { inline_keyboard: [[{ text: `Marked: ${label}`, callback_data: "noop|x" }]] } });
  }
  const msg = u.message;
  if (!msg || !msg.text || String(msg.chat.id) !== chatId) return;
  const text = msg.text.trim();
  const parts = text.split(/\s+/);
  const cmd = text.startsWith("/") ? parts[0].toLowerCase().split("@")[0] : "";
  const snap = await getJSON(env, "snapshot", {});
  let answer;
  try {
    if (cmd === "/start" || cmd === "/help") answer = HELP;
    else if (cmd === "/signals") answer = snap.signals || "No data yet. The bot syncs every 5 minutes.";
    else if (cmd === "/open") answer = snap.open || "No data yet.";
    else if (cmd === "/score") answer = snap.score || "No data yet.";
    else if (cmd === "/levels") answer = parts[1] ? await levels(env, parts[1]) : "Usage: /levels EURUSD";
    else if (cmd === "/size") answer = await size(env, parts.slice(1));
    else {
      await tg(env, "sendChatAction", { chat_id: msg.chat.id, action: "typing" });
      answer = await askGroq(env, text);
    }
  } catch (e) {
    answer = `Sorry, that failed: ${e.message}`;
  }
  return tg(env, "sendMessage", { chat_id: msg.chat.id, text: answer.slice(0, 4000) });
}

export default {
  async fetch(req, env, ctx) {
    const url = new URL(req.url);
    if (req.method === "POST" && url.pathname === "/telegram") {
      if (req.headers.get("X-Telegram-Bot-Api-Secret-Token") !== env.SYNC_SECRET) return new Response("forbidden", { status: 403 });
      const update = await req.json();
      ctx.waitUntil(handleUpdate(env, update));
      return new Response("ok");
    }
    const authed = req.headers.get("Authorization") === `Bearer ${env.SYNC_SECRET}`;
    if (req.method === "POST" && url.pathname === "/sync" && authed) {
      const body = await req.json();
      if (body.snapshot) await env.KV.put("snapshot", JSON.stringify({ ...body.snapshot, updated: new Date().toISOString() }));
      return json({ decisions: await getJSON(env, "decisions", {}) });
    }
    if (req.method === "POST" && url.pathname === "/setup" && authed) {
      const res = await tg(env, "setWebhook", { url: `${url.origin}/telegram`, secret_token: env.SYNC_SECRET,
        allowed_updates: ["message", "callback_query"], drop_pending_updates: false });
      return json(res);
    }
    return new Response("FXSignals worker is running.");
  },
};
