// Sends StayBuddy emails.
//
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

function createMailer() {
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
