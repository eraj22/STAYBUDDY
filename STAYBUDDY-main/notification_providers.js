const nodemailer = require("nodemailer");

function deliveryMode() {
  return String(process.env.NOTIFICATION_DELIVERY_MODE || "fake").toLowerCase();
}

async function sendExternalDelivery({ channel, recipient, subject, body }) {
  try {
    const mode = deliveryMode();
    if (mode === "fake") return { delivered: true, provider: "fake", providerReference: `fake-${channel}-${Date.now()}` };
    if (channel === "email") {
      if (!recipient.email) return { delivered: false, provider: "smtp", error: "Recipient has no email address" };
      if (!process.env.EMAIL_USER || !process.env.EMAIL_PASS) return { delivered: false, provider: "smtp", error: "SMTP credentials are not configured" };
      const transport = nodemailer.createTransport({ service: process.env.EMAIL_SERVICE || "gmail", auth: { user: process.env.EMAIL_USER, pass: process.env.EMAIL_PASS } });
      const info = await transport.sendMail({ from: process.env.EMAIL_FROM || process.env.EMAIL_USER, to: recipient.email, subject, text: body });
      return { delivered: true, provider: "smtp", providerReference: info.messageId || null };
    }
    return { delivered: false, provider: mode, error: `${channel} provider is not configured` };
  } catch (error) {
    return { delivered: false, provider: "smtp", error: error.message || "Provider delivery failed" };
  }
}

module.exports = { sendExternalDelivery, deliveryMode };
