"use strict";
// Round 19f: lets the assistant see and do everything a user can do in their
// own portal. The list of endpoints (method, path, roles, body fields) is read
// from this backend's own source files, so new screens are picked up
// automatically.
//
// - Reads: the endpoints that match the question are called right away with the
//   user's own login and the result is given to the model (no confirmation).
// - Changes: the model may propose any endpoint the user's role can call; it
//   becomes a button with a Confirm step and runs with the user's own login.
// Every endpoint still checks ownership itself, so a user can never reach
// another user's data through the assistant.

const fs = require("fs");
const path = require("path");

// Endpoints the assistant must never call: logins, passwords, account deletion,
// file uploads/downloads, the chat itself and device-only flows.
const EXCLUDE = /\/auth\/|login|logout|otp|password|account\/delete|\/chat\/|assistant|download|attachments|devices|voice|qr-token|\/updates$|\/admin\/|webhook|upload|documents|evidence|interactions|recommendations|match-scores|credentials|invitations\/accept|signup|register|payment-destinations/i;
const SECRET_KEY = /password|token|secret|hash|otp|session_key|api_key/i;

let ROUTES = null;

function load() {
  if (ROUTES) return ROUTES;
  ROUTES = [];
  const dir = __dirname;
  const files = fs.readdirSync(dir).filter((f) => f.endsWith(".js") && f !== "route_catalog.js");
  // Round 20: routes written with single or double quotes.
  const re = /\bapp\.(get|post|put|patch|delete)\(\s*["'`](\/api\/[^"'`]+)["'`]/g;
  for (const file of files) {
    let src;
    try { src = fs.readFileSync(path.join(dir, file), "utf8"); } catch (_) { continue; }
    const hits = [...src.matchAll(re)];
    hits.forEach((m, i) => {
      const [, method, route] = m;
      if (EXCLUDE.test(route)) return;
      const end = i + 1 < hits.length ? hits[i + 1].index : Math.min(src.length, m.index + 6000);
      const body = src.slice(m.index, Math.min(end, m.index + 6000));
      const head = body.slice(0, 400);
      if (!/requireAuth/.test(head)) return; // public or unauthenticated routes are not needed here
      const roleMatch = head.match(/requireRole\(([^)]*)\)/);
      const roles = roleMatch ? [...roleMatch[1].matchAll(/["'](\w+)["']/g)].map((r) => r[1]) : ["*"];
      const fields = new Set();
      for (const f of body.matchAll(/req\.body\??\.(\w+)/g)) fields.add(f[1]);
      for (const f of body.matchAll(/req\.body\[["'](\w+)["']\]/g)) fields.add(f[1]);
      for (const d of body.matchAll(/(?:const|let)\s*\{([^}]{1,400})\}\s*=\s*req\.body/g)) {
        for (const name of d[1].split(",")) { const k = name.split(/[:=]/)[0].trim(); if (/^\w+$/.test(k)) fields.add(k); }
      }
      for (const f of body.matchAll(/\b(?:value|text|str|num|int|bool|field)\(\s*["'](\w+)["']/g)) fields.add(f[1]);
      const query = new Set();
      for (const f of body.matchAll(/req\.query\??\.(\w+)/g)) query.add(f[1]);
      ROUTES.push({
        method: method.toUpperCase(), path: route, roles,
        fields: [...fields].filter((f) => !SECRET_KEY.test(f)).slice(0, 18),
        query: [...query].slice(0, 6),
        words: route.replace(/^\/api\//, "").split(/[/\-_]/).filter((w) => w && !w.startsWith(":")).map(stem),
        pattern: new RegExp("^" + route.replace(/:[A-Za-z_]+/g, "[A-Za-z0-9_.-]+") + "$"),
      });
    });
  }
  return ROUTES;
}

function stem(word) {
  let w = String(word).toLowerCase();
  if (w.endsWith("ies")) w = w.slice(0, -3) + "y";
  else if (w.endsWith("s") && !w.endsWith("ss")) w = w.slice(0, -1);
  if (w.length > 5 && w.endsWith("ing")) w = w.slice(0, -3);
  else if (w.length > 5 && w.endsWith("ed")) w = w.slice(0, -2);
  return w;
}

// Everyday words mapped to the words used in endpoint paths.
const SYNONYMS = {
  rent: ["fee", "invoice", "rent"], fee: ["fee", "invoice"], dues: ["fee", "invoice"], bill: ["invoice", "fee"],
  pay: ["payment", "receipt", "fee"], paid: ["payment", "receipt", "invoice"], receipt: ["receipt"],
  notice: ["announcement"], news: ["announcement"], kid: ["children"], child: ["children"], son: ["children"], daughter: ["children"],
  message: ["conversation", "message"], chat: ["conversation"], text: ["conversation", "message"],
  fine: ["penalty"], penalt: ["penalty"], issue: ["complaint"], problem: ["complaint"], complain: ["complaint"],
  guardian: ["parent", "guardian"], resident: ["student"], gate: ["attendance"], scan: ["attendance"],
  zone: ["geofence"], area: ["geofence"], geofence: ["geofence"], alert: ["alert", "emergency", "exception"], sos: ["emergency"],
  favourite: ["favorite"], saved: ["favorite"], review: ["feedback"], rate: ["feedback"], menu: ["meal"], food: ["meal"], mess: ["meal"],
  listing: ["hostel"], publish: ["hostel", "status"], pause: ["hostel", "status"], meeting: ["meeting"], call: ["meeting"],
  leave: ["leave"], holiday: ["leave"], roommate: ["roommate", "match", "preference"], shift: ["room", "change"], move: ["room", "change", "assign"],
  booking: ["booking"], book: ["booking"], cancel: ["cancel"], warden: ["warden"], profile: ["profile"], setting: ["setting", "preference"],
  notification: ["notification"], curfew: ["attendance", "setting"], policy: ["attendance", "setting", "rule"], location: ["location"],
  where: ["location", "attendance"], schedule: ["schedule", "timetable"], timetable: ["timetable"], report: ["report"],
  income: ["report", "revenue"], revenue: ["report"], occupancy: ["report", "room"], discipline: ["discipline"], appeal: ["appeal"],
};

function tokens(message) {
  const words = String(message || "").toLowerCase().match(/[a-z]{3,}/g) || [];
  const out = new Set();
  for (const w of words) {
    const s = stem(w);
    out.add(s);
    for (const [key, list] of Object.entries(SYNONYMS)) if (s.startsWith(key)) list.forEach((x) => out.add(stem(x)));
  }
  return out;
}

function allowed(route, role) {
  return route.roles.includes("*") || route.roles.includes(role);
}

function relevant(role, message, methods, limit) {
  const t = tokens(message);
  return load()
    .filter((r) => allowed(r, role) && methods.includes(r.method))
    .map((r) => {
      const score = r.words.filter((w) => w !== role && w !== "api" && t.has(w)).length + (r.roles.includes(role) ? 0.3 : 0);
      return { r, score };
    })
    .filter((x) => x.score >= 1)
    .sort((a, b) => b.score - a.score || a.r.path.length - b.r.path.length)
    .slice(0, limit)
    .map((x) => x.r);
}

// Short list of change endpoints for the model's prompt.
function actionPrompt(role, message) {
  const list = relevant(role, message, ["POST", "PUT", "PATCH", "DELETE"], 7);
  if (!list.length) return "";
  return "\nMORE ACTIONS (api_call): when the user asks to change something and no action above fits, propose name \"api_call\" with "
    + "args_json {\"method\",\"path\",\"body\",\"summary\"}. Use one of these endpoints, filling :params with real ids from authorized_live_data; "
    + "summary is a short plain-English description of the change shown on the button. Never use api_call just to show data.\n"
    + list.map((r) => `- ${r.method} ${r.path}${r.fields.length ? ` body: ${r.fields.join(", ")}` : ""}`).join("\n");
}

const NOISE = /^(student_user_id|parent_user_id|warden_user_id|owner_user_id|hostel_id|source|external_identifier|external_event_id|device_id|metadata|updated_at|created_at|created_by|created_by_user_id|idempotency_key|request_id|corrected|effective_occurred_at|from|to)$/;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
// Newest rows first: lists sorted oldest-first are reversed before they are cut.
const stamp = (row) => row && typeof row === "object" ? String(row.date || row.occurred_at || row.created_at || row.billing_month || "") : "";
const PKT = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Karachi", weekday: "short", day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: true });
const pkTime = (iso) => { const d = new Date(iso); return Number.isNaN(d.getTime()) ? iso : PKT.format(d).replace(/,/g, "") + " PKT"; };

function scrub(value, depth = 0) {
  if (value == null || depth > 5) return value;
  if (Array.isArray(value)) {
    let list = value;
    if (list.length > 1 && stamp(list[0]) && stamp(list[0]) < stamp(list[list.length - 1])) list = [...list].reverse();
    return list.slice(0, 15).map((v) => scrub(v, depth + 1));
  }
  if (typeof value === "object") {
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      if (SECRET_KEY.test(k) || NOISE.test(k) || v == null || v === "") continue;
      if (/(_url|photo|image|avatar|signature|file_path|storage_key)$/i.test(k) && typeof v === "string" && v.length > 60) continue;
      out[k] = scrub(v, depth + 1);
    }
    return out;
  }
  if (typeof value === "string" && UUID.test(value)) return undefined;
  if (typeof value === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d/.test(value)) return pkTime(value);
  if (typeof value === "string") return value.length > 200 ? value.slice(0, 200) + "…" : value;
  return value;
}

// Fill :params from the user's own dashboard; routes that cannot be filled are skipped.
function fillParams(route, role, message, dash) {
  const names = [...route.path.matchAll(/:(\w+)/g)].map((m) => m[1]);
  if (!names.length) return [route.path];
  const lower = String(message || "").toLowerCase();
  const number = (String(message).match(/#?\b(\d{1,7})\b/) || [])[1];
  const hostels = (dash?.my_hostels || dash?.hostels || []).map((h) => h.hostel_id ?? h.id).filter(Boolean);
  const studentHostel = dash?.my_stay?.hostel_id || dash?.booking?.hostel_id || dash?.hostel?.hostel_id;
  const namedHostel = (dash?.my_hostels || []).find((h) => h.hostel && lower.includes(String(h.hostel).toLowerCase()));
  const children = dash?.children || [];
  const namedChild = children.find((c) => c.name && lower.includes(String(c.name).toLowerCase().split(" ")[0]));
  const students = dash?.students || dash?.residents || [];
  const namedStudent = students.find((s) => (s.name || s.student) && lower.includes(String(s.name || s.student).toLowerCase()));
  const candidates = {};
  for (const n of names) {
    if (/student/i.test(n)) {
      if (role === "parent") candidates[n] = namedChild ? [namedChild.student_id] : children.slice(0, 2).map((c) => c.student_id);
      else if (namedStudent) candidates[n] = [namedStudent.student_id];
    } else if (/hostel/i.test(n) || (n === "id" && /\/hostels\/:id/.test(route.path))) {
      const h = namedHostel?.hostel_id || (role === "student" ? studentHostel : null) || (hostels.length === 1 ? hostels[0] : null);
      if (h) candidates[n] = [h];
    } else if (number) {
      candidates[n] = [number];
    }
    if (!candidates[n] || !candidates[n].length) return [];
  }
  // At most two concrete paths (e.g. two children).
  const first = names[0];
  return candidates[first].slice(0, 2).map((v0) => names.reduce((p, n) => p.replace(`:${n}`, String(n === first ? v0 : candidates[n][0])), route.path));
}

// Reads: call matching GET endpoints with the user's own login.
async function fetchExtra({ role, message, dash, auth, port, signal }) {
  if (!auth) return null;
  const routes = relevant(role, message, ["GET"], 3);
  const out = [];
  for (const route of routes) {
    for (const p of fillParams(route, role, message, dash)) {
      if (out.length >= 2) break;
      try {
        const ctl = new AbortController();
        const timer = setTimeout(() => ctl.abort(), 4000);
        signal?.addEventListener?.("abort", () => ctl.abort(), { once: true });
        const res = await fetch(`http://127.0.0.1:${port}${p}`, { headers: { Authorization: auth }, signal: ctl.signal });
        clearTimeout(timer);
        if (!res.ok) continue;
        let data = scrub(await res.json());
        let text = JSON.stringify(data);
        if (text.length > 1600) text = text.slice(0, 1600) + "…(more on the screen)";
        out.push({ endpoint: `${route.method} ${p}`, data: text });
      } catch (err) { if (process.env.CHAT_DEBUG === "1") console.log("extra read failed", p, err.message); }
    }
  }
  if (!out.length) return null;
  return { type: "more_portal_data", records: out,
    note: `Extra data from this user's own portal screens, read just now with their own login. Times are Pakistan time. Today is ${PKT.format(new Date()).replace(/,/g, "").split(" ").slice(0, 4).join(" ")}: never describe days after today. Lists may be cut short; say so if the answer needs older records.` };
}

// Turn an api_call proposal into a confirm-first button, if the endpoint is allowed for this role.
function buildApiCall(role, args) {
  const method = String(args?.method || "").toUpperCase();
  const p = String(args?.path || "").split("?")[0];
  if (!["POST", "PUT", "PATCH", "DELETE"].includes(method)) return null;
  if (!/^\/api\/[A-Za-z0-9_\-/.]+$/.test(p) || p.includes("..") || EXCLUDE.test(p)) return null;
  const route = load().find((r) => r.method === method && allowed(r, role) && r.pattern.test(p));
  if (!route) return null;
  let body = args?.body && typeof args.body === "object" && !Array.isArray(args.body) ? args.body : {};
  if (route.fields.length) body = Object.fromEntries(Object.entries(body).filter(([k]) => route.fields.includes(k)));
  for (const k of Object.keys(body)) if (SECRET_KEY.test(k)) delete body[k];
  const summary = String(args?.summary || "").replace(/\s+/g, " ").trim().slice(0, 90);
  const label = summary || `${method === "DELETE" ? "Remove" : "Update"}: ${p.replace(/^\/api\//, "")}`;
  const id = "api_call:" + require("crypto").createHash("sha1").update(method + p + JSON.stringify(body)).digest("hex").slice(0, 12);
  return { type: "api", requires_confirmation: true, id, target: "api_call", label, method, path: p, body,
    idempotency_key: method === "POST" ? id + ":" + Date.now() : undefined, success_message: "Done." };
}

module.exports = { load, relevant, actionPrompt, fetchExtra, buildApiCall, tokens };
