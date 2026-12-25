// Runs the scheduled jobs (monthly rent bills, overdue marking, rent reminders,
// curfew checks, complaint deadlines, booking expiry, location clean-up) inside
// the API process. Hosts that run only one service, such as Railway, have no
// separate worker, so these jobs never ran there. Turn it on with
// RUN_BACKGROUND_JOBS=true. Do not also start scripts/worker_service.js.
const { runDueJobs, enqueueRecurringJobs } = require("./operational_job_worker");

function startBackgroundJobs(pool, { ready } = {}) {
  const interval = Math.max(15000, Number(process.env.WORKER_INTERVAL_MS) || 60000);
  let running = false, stopped = false;
  async function cycle() {
    if (running || stopped) return;
    running = true;
    try {
      await ready;
      await enqueueRecurringJobs(pool);
      const results = await runDueJobs(pool, { limit: Number(process.env.OPERATIONAL_JOB_LIMIT || 25) });
      for (const result of results) if (!result.delivered) console.error(`Job ${result.type} failed: ${result.error || "unknown error"}`);
    } catch (error) {
      console.error("Background jobs failed:", error.message);
    } finally { running = false; }
  }
  const first = setTimeout(cycle, 10000);
  const timer = setInterval(cycle, interval);
  console.log(`Background jobs are on (every ${Math.round(interval / 1000)} seconds)`);
  return () => { stopped = true; clearTimeout(first); clearInterval(timer); };
}

module.exports = { startBackgroundJobs };
