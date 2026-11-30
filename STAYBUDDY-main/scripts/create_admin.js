// Creates (or resets the password of) a StayBuddy admin account.
//
// Usage (PowerShell, from STAYBUDDY-main):
//   $env:DATABASE_URL = "<database connection string>"; $env:DB_SSL = "true"
//   node scripts/create_admin.js --email you@example.com --name "Your Name"
//
// The password is typed at a hidden prompt and only its hash is stored.
const readline = require("node:readline");
const { Pool } = require("pg");
const { hashPassword, isPassword } = require("../passwords");

function arg(name) {
  const index = process.argv.indexOf(`--${name}`);
  return index > -1 ? String(process.argv[index + 1] || "").trim() : "";
}

function hiddenPrompt(question) {
  return new Promise((resolve) => {
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout, terminal: true });
    rl._writeToOutput = (text) => { if (text.includes(question)) rl.output.write(text); };
    rl.question(question, (answer) => { rl.close(); process.stdout.write("\n"); resolve(answer); });
  });
}

(async () => {
  const email = arg("email").toLowerCase();
  const name = arg("name") || "StayBuddy Admin";
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) throw new Error("Pass a valid --email");
  if (!process.env.DATABASE_URL) throw new Error("Set DATABASE_URL first");
  const password = await hiddenPrompt("Admin password (min 8 characters): ");
  if (!isPassword(password)) throw new Error("Password must be at least 8 characters");
  const again = await hiddenPrompt("Type it again: ");
  if (again !== password) throw new Error("Passwords do not match");

  // With DB_SSL=true the ssl option below decides; an sslmode in the URL would override it.
  const connectionString = process.env.DB_SSL === "true"
    ? process.env.DATABASE_URL.replace(/([?&])sslmode=[^&]*&?/, "$1").replace(/[?&]$/, "")
    : process.env.DATABASE_URL;
  const pool = new Pool({
    connectionString,
    ssl: process.env.DB_SSL === "true" ? { rejectUnauthorized: false } : undefined,
  });
  try {
    const hash = await hashPassword(password);
    const result = await pool.query(
      `INSERT INTO users (name,email,password_hash,role)
       VALUES ($1,$2,$3,'admin')
       ON CONFLICT (email) DO UPDATE SET password_hash=EXCLUDED.password_hash, role='admin', name=EXCLUDED.name
       RETURNING id,email,role`,
      [name, email, hash],
    );
    console.log(`Admin ready: ${result.rows[0].email} (id ${result.rows[0].id}). Log in from Role screen → Admin.`);
  } finally {
    await pool.end();
  }
})().catch((error) => { console.error("Failed:", error.message); process.exit(1); });
