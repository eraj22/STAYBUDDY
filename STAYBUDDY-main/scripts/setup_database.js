// Creates every StayBuddy table in a new, empty PostgreSQL database.
//   npm run db:setup
// Needs psql on PATH (or its full path in PSQL_PATH) and the database settings
// from .env (DATABASE_URL, or DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME).
// It refuses to run on a database that already has StayBuddy tables.
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const root = path.join(__dirname, "..");
require("dotenv").config({ path: path.join(root, ".env"), quiet: true });

const env = { ...process.env, PGCLIENTENCODING: "UTF8", PGPASSWORD: process.env.DB_PASSWORD || process.env.PGPASSWORD || "" };
const target = process.env.DATABASE_URL ? ["-d", process.env.DATABASE_URL]
  : ["-h", process.env.DB_HOST || "localhost", "-p", process.env.DB_PORT || "5432", "-U", process.env.DB_USER || "postgres", "-d", process.env.DB_NAME || "staybuddy"];

function psql(args) {
  const run = spawnSync(process.env.PSQL_PATH || "psql", [...target, "-X", "-q", ...args], { env, encoding: "utf8" });
  if (run.error) throw new Error(run.error.code === "ENOENT" ? "psql was not found. Install the PostgreSQL client or set PSQL_PATH." : run.error.message);
  return run;
}
// Older PostgreSQL versions do not know transaction_timeout; that line is harmless.
const problems = (run) => run.stderr.split(/\r?\n/).filter((line) => /ERROR|FATAL/.test(line) && !/transaction_timeout/.test(line));

async function main() {
  const check = psql(["-At", "-c", "SELECT to_regclass('public.hostels') IS NOT NULL"]);
  if (check.status !== 0) throw new Error(check.stderr.trim() || "Could not connect to the database");
  if (check.stdout.trim() === "t") throw new Error("This database already has StayBuddy tables. Use a new, empty database.");

  const files = fs.readdirSync(path.join(root, "migrations")).filter((name) => name.endsWith(".sql")).sort();
  const apply = (name) => problems(psql(["-f", path.join(root, "migrations", name)]));

  console.log("1/4 Base tables");
  const base = problems(psql(["-f", path.join(root, "staybuddy_schema.sql")]));
  if (base.length) throw new Error(base.join("\n"));
  console.log("2/4 Migrations");
  for (const name of files) apply(name); // some wait for tables made in step 3
  console.log("3/4 Tables created by the server at start-up");
  process.env.AUTH_SECRET = process.env.AUTH_SECRET || "database-setup-only";
  const { pool, createStartupTables } = require("../index");
  await createStartupTables();
  await new Promise((resolve) => setTimeout(resolve, 3000)); // route modules add a few of their own
  await pool.end();
  console.log("4/4 Remaining migrations");
  const failed = [];
  for (const name of files.filter((file) => file >= "028")) {
    const left = apply(name).filter((line) => !/already exists|current transaction is aborted/.test(line));
    if (left.length) failed.push(`${name}: ${left[0]}`);
  }
  // Migration 038 above puts back an older list of attendance flags; keep 044's.
  psql(["-c", `ALTER TABLE attendance_exceptions DROP CONSTRAINT IF EXISTS attendance_exceptions_exception_type_check;
    ALTER TABLE attendance_exceptions ADD CONSTRAINT attendance_exceptions_exception_type_check
    CHECK (exception_type IN ('early_exit','late_exit','late_return','absent_at_curfew','unusual_pattern'))`]);
  if (failed.length) throw new Error(`These migrations did not apply:\n${failed.join("\n")}`);
  console.log("Database is ready.");
}

main().then(() => process.exit(0), (error) => { console.error(`Database setup failed: ${error.message}`); process.exit(1); });
