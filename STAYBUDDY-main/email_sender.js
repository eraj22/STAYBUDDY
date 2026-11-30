// Sends StayBuddy emails.
//
// * When GMAIL_CLIENT_ID/GMAIL_CLIENT_SECRET/GMAIL_REFRESH_TOKEN are set, emails go
//   through the Gmail API over HTTPS (free; works where SMTP is blocked).
// * When BREVO_API_KEY is set, emails go through Brevo's HTTPS API. Use this on
//   hosts that block outgoing SMTP (Railway's trial/Hobby plans, Render free).
//   The sender (EMAIL_FROM, else EMAIL_USER) must be a verified sender in Brevo.
// * Otherwise they go through Gmail SMTP with EMAIL_USER + EMAIL_PASS (an app password).
//
// createMailer() returns an object with the same sendMail({ from, to, subject, text, html })
// call as a nodemailer transport, so existing code does not change.
const nodemailer = require("nodemailer");

function senderAddress(from) {
  const raw = String(from || process.env.EMAIL_FROM || process.env.EMAIL_USER || "").trim();
  const match = raw.match(/^(.*)<([^>]+)>$/);
  return match
    ? { name: match[1].trim().replace(/^"|"$/g, "") || "StayBuddy", email: match[2].trim() }
    : { name: "StayBuddy", email: raw };
}

// Gmail API over HTTPS (free): sends as the Gmail account that authorised the
// app. Needs GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET and GMAIL_REFRESH_TOKEN
// (created once with scripts/gmail_authorize.js).
let gmailToken = { value: null, expiresAt: 0 };
async function gmailAccessToken() {
  if (gmailToken.value && Date.now() < gmailToken.expiresAt - 60000) return gmailToken.value;
  const response = await fetch("https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      client_id: process.env.GMAIL_CLIENT_ID,
      client_secret: process.env.GMAIL_CLIENT_SECRET,
      refresh_token: process.env.GMAIL_REFRESH_TOKEN,
      grant_type: "refresh_token",
    }),
    signal: AbortSignal.timeout(15000),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok || !body.access_token) throw new Error(`Gmail authorisation failed: ${body.error_description || body.error || response.status}`);
  gmailToken = { value: body.access_token, expiresAt: Date.now() + Number(body.expires_in || 3600) * 1000 };
  return gmailToken.value;
}

function mimeMessage({ from, to, subject, text, html }) {
  const sender = senderAddress(from);
  const encodedSubject = `=?UTF-8?B?${Buffer.from(String(subject || ""), "utf8").toString("base64")}?=`;
  const recipients = Array.isArray(to) ? to.join(", ") : String(to);
  const boundary = `sb_${Date.now().toString(36)}`;
  const lines = [
    `From: "${sender.name}" <${sender.email}>`,
    `To: ${recipients}`,
    `Subject: ${encodedSubject}`,
    "MIME-Version: 1.0",
  ];
  if (html && text) {
    lines.push(`Content-Type: multipart/alternative; boundary="${boundary}"`, "",
      `--${boundary}`, "Content-Type: text/plain; charset=UTF-8", "", text,
      `--${boundary}`, "Content-Type: text/html; charset=UTF-8", "", html, `--${boundary}--`);
  } else {
    lines.push(`Content-Type: ${html ? "text/html" : "text/plain"}; charset=UTF-8`, "", html || text || "");
  }
  return Buffer.from(lines.join("\r\n"), "utf8").toString("base64url");
}

function createMailer() {
  if (process.env.GMAIL_REFRESH_TOKEN && process.env.GMAIL_CLIENT_ID && process.env.GMAIL_CLIENT_SECRET) {
    return {
      provider: "gmail_api",
      async sendMail(message) {
        const response = await fetch("https://gmail.googleapis.com/gmail/v1/users/me/messages/send", {
          method: "POST",
          headers: { Authorization: `Bearer ${await gmailAccessToken()}`, "Content-Type": "application/json" },
          body: JSON.stringify({ raw: mimeMessage(message) }),
          signal: AbortSignal.timeout(20000),
        });
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(`Gmail API ${response.status}: ${body.error?.message || "email not sent"}`);
        return { messageId: body.id || null };
      },
    };
  }
  if (process.env.BREVO_API_KEY) {
    return {
      provider: "brevo",
      async sendMail({ from, to, subject, text, html }) {
        const recipients = (Array.isArray(to) ? to : String(to).split(","))
          .map((email) => String(email).trim()).filter(Boolean).map((email) => ({ email }));
        const response = await fetch("https://api.brevo.com/v3/smtp/email", {
          method: "POST",
          headers: { "api-key": process.env.BREVO_API_KEY, "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify({
            sender: senderAddress(from),
            to: recipients,
            subject,
            ...(html ? { htmlContent: html } : {}),
            ...(text ? { textContent: text } : {}),
          }),
          signal: AbortSignal.timeout(20000),
        });
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(`Brevo ${response.status}: ${body.message || "email not accepted"}`);
        return { messageId: body.messageId || null };
      },
    };
  }
  const transport = nodemailer.createTransport({
    service: process.env.EMAIL_SERVICE || "gmail",
    auth: { user: process.env.EMAIL_USER, pass: process.env.EMAIL_PASS },
  });
  return { provider: "smtp", sendMail: (message) => transport.sendMail(message) };
}

module.exports = { createMailer };
