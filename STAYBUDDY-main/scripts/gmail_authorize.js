// One-time setup so StayBuddy can send email through the Gmail API (HTTPS).
//
//   node scripts/gmail_authorize.js <path-to-downloaded-client_secret.json>
//
// 1. Opens Google's consent page in your browser (sign in as the sending
//    Gmail account and allow "Send email on your behalf").
// 2. Saves GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET and GMAIL_REFRESH_TOKEN on the
//    Railway "api" service through the Railway CLI (values are not printed).
// 3. Sends one test email to the same Gmail account.
const fs = require("node:fs");
const http = require("node:http");
const { execFileSync, spawnSync } = require("node:child_process");

const file = process.argv[2];
if (!file || !fs.existsSync(file)) {
  console.error("Usage: node scripts/gmail_authorize.js <path-to-client_secret.json>");
  process.exit(1);
}
const json = JSON.parse(fs.readFileSync(file, "utf8"));
const client = json.installed || json.web;
if (!client?.client_id || !client?.client_secret) {
  console.error("That file is not an OAuth client file. Download it from Google Cloud → Credentials → your Desktop client → Download JSON.");
  process.exit(1);
}

function setRailwayVariable(name, value, deploy = false) {
  const args = ["variable", "set", "--service", "api", ...(deploy ? [] : ["--skip-deploys"]), "--stdin", name];
  const result = spawnSync("railway.cmd", args, {
    input: value, encoding: "utf8", shell: true, windowsHide: true,
  });
  if (result.status !== 0) throw new Error(`Could not save ${name} to Railway: ${(result.stderr || result.stdout || "").trim()}`);
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  const code = url.searchParams.get("code");
  if (!code) { res.end(url.searchParams.get("error") || "Waiting for Google..."); return; }
  try {
    const redirect = `http://127.0.0.1:${server.address().port}`;
    const tokenResponse = await fetch("https://oauth2.googleapis.com/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ code, client_id: client.client_id, client_secret: client.client_secret, redirect_uri: redirect, grant_type: "authorization_code" }),
    });
    const tokens = await tokenResponse.json();
    if (!String(tokens.scope || "").includes("gmail.send")) {
      throw new Error('Google did not grant "Send email on your behalf". Run this again and tick that checkbox on the Google screen (or choose "Select all").');
    }
    if (!tokens.refresh_token) throw new Error(`Google did not return a refresh token (${tokens.error_description || tokens.error || "no details"}). Remove StayBuddy's access at https://myaccount.google.com/permissions and run this again.`);

    const profile = await (await fetch("https://openidconnect.googleapis.com/v1/userinfo", { headers: { Authorization: `Bearer ${tokens.access_token}` } })).json();
    const sender = profile.email;
    if (!sender) throw new Error("Could not read the Gmail address from Google.");

    setRailwayVariable("GMAIL_CLIENT_ID", client.client_id);
    setRailwayVariable("GMAIL_CLIENT_SECRET", client.client_secret);
    setRailwayVariable("GMAIL_REFRESH_TOKEN", tokens.refresh_token);
    console.log(`Saved Gmail API settings to Railway for ${sender}.`);

    // Prove it works with one email to the same account.
    process.env.GMAIL_CLIENT_ID = client.client_id;
    process.env.GMAIL_CLIENT_SECRET = client.client_secret;
    process.env.GMAIL_REFRESH_TOKEN = tokens.refresh_token;
    const { createMailer } = require("../email_sender");
    await createMailer().sendMail({ from: `StayBuddy <${sender}>`, to: sender, subject: "StayBuddy email is working", text: "This test message confirms StayBuddy can send email through the Gmail API." });
    console.log(`Test email sent to ${sender}. Check that inbox.`);

    // Saving the last setting without --skip-deploys restarts the backend with all of them.
    setRailwayVariable("EMAIL_FROM", `StayBuddy <${sender}>`, true);
    console.log("The backend is restarting with Gmail API email. Done.");
    res.end("StayBuddy can now send email. You can close this tab and return to PowerShell.");
  } catch (error) {
    console.error("Failed:", error.message);
    res.end("Something went wrong - see the PowerShell window.");
  } finally {
    server.close();
  }
});

server.listen(0, "127.0.0.1", () => {
  const redirect = `http://127.0.0.1:${server.address().port}`;
  const auth = new URL("https://accounts.google.com/o/oauth2/v2/auth");
  auth.search = new URLSearchParams({
    client_id: client.client_id, redirect_uri: redirect, response_type: "code",
    scope: "https://www.googleapis.com/auth/gmail.send openid email",
    access_type: "offline", prompt: "consent",
  }).toString();
  console.log("Opening Google in your browser. Sign in as the Gmail account that should send StayBuddy emails.");
  console.log(`If it does not open, paste this link into your browser:\n${auth}\n`);
  try { execFileSync("cmd", ["/c", "start", "", auth.toString().replace(/&/g, "^&")]); } catch {}
});
