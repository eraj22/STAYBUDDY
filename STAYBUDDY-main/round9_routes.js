// Round 9 (Dec 2026): leave-hostel requests, student booking removal,
// rejected-request data clean-up, free-bed counts and "bed is free" alerts.
function registerRound9Routes({ app, pool, requireAuth, requireRole, isValidInt, notifyUserSafe, notifyHostelStaff, releaseHostelCapacity, documentStorage }) {
  const ready = (async () => {
    await pool.query(`CREATE TABLE IF NOT EXISTS hostel_leave_requests (
      id BIGSERIAL PRIMARY KEY,
      booking_id INTEGER NOT NULL REFERENCES bookings(id) ON DELETE CASCADE,
      student_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
      hostel_id INTEGER NOT NULL REFERENCES hostels(id) ON DELETE CASCADE,
      reason TEXT,
      status VARCHAR(20) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected','cancelled')),
      review_note TEXT,
      reviewed_by_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
      reviewed_at TIMESTAMPTZ,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())`);
    await pool.query("CREATE UNIQUE INDEX IF NOT EXISTS hostel_leave_requests_one_open ON hostel_leave_requests(booking_id) WHERE status='pending'");
    await pool.query("ALTER TABLE bookings ADD COLUMN IF NOT EXISTS student_hidden_at TIMESTAMPTZ");
    await pool.query(`CREATE TABLE IF NOT EXISTS penalty_reminder_events (
      penalty_id INTEGER NOT NULL,
      reminder_code VARCHAR(40) NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      PRIMARY KEY (penalty_id, reminder_code))`);
  })().catch((error) => console.error("Round 9 setup failed:", error.message));

  // ---- Unpaid penalty reminders to the student and their parents ----
  // Sent 3, 7, 14 and 30 days after the penalty date; each one only once.
  async function sendPenaltyReminders() {
    await ready;
    const rows = await pool.query(`SELECT p.id,p.student_user_id,p.amount,p.reason,p.penalty_date,
        (CURRENT_DATE - COALESCE(p.penalty_date, p.created_at::date))::int AS days,u.name AS student_name
      FROM warden_penalties p JOIN users u ON u.id=p.student_user_id
      WHERE p.status <> 'paid' AND (CURRENT_DATE - COALESCE(p.penalty_date, p.created_at::date)) IN (3,7,14,30)`);
    for (const p of rows.rows) {
      const ev = await pool.query("INSERT INTO penalty_reminder_events (penalty_id,reminder_code) VALUES ($1,$2) ON CONFLICT DO NOTHING RETURNING penalty_id", [p.id, `unpaid_${p.days}_days`]);
      if (!ev.rowCount) continue;
      const amount = new Intl.NumberFormat('en-PK', { maximumFractionDigits: 2 }).format(Number(p.amount));
      await notifyUserSafe(p.student_user_id, "penalty_reminder", "Penalty not paid yet",
        `Your penalty of PKR ${amount} (${p.reason}) has been unpaid for ${p.days} days. Open My Penalties to pay it.`, { penalty_id: p.id }, "fee_reminders");
      const parents = await pool.query("SELECT parent_user_id FROM parent_student_links WHERE student_user_id=$1 AND status='active'", [p.student_user_id]);
      for (const parent of parents.rows) {
        await notifyUserSafe(parent.parent_user_id, "penalty_reminder", `${p.student_name}'s penalty is not paid`,
          `A penalty of PKR ${amount} (${p.reason}) has been unpaid for ${p.days} days.`, { penalty_id: p.id, student_id: p.student_user_id }, "fee_reminders");
      }
    }
  }
  const runPenaltyReminders = () => sendPenaltyReminders().catch((error) => console.error("Penalty reminders failed:", error.message));
  setTimeout(runPenaltyReminders, 15000).unref?.();
  setInterval(runPenaltyReminders, 60 * 60 * 1000).unref?.();

  // ---- Dues: unpaid rent invoices that are due, and unpaid penalties ----
  async function duesFor(studentId, hostelId) {
    const invoices = await pool.query(`SELECT COUNT(*)::int AS count, COALESCE(SUM(i.amount),0)::numeric AS amount
      FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id JOIN bookings b ON b.id=a.booking_id
      WHERE a.student_user_id=$1 AND b.hostel_id=$2 AND i.status<>'paid' AND i.due_date<=CURRENT_DATE`, [studentId, hostelId]).catch(() => ({ rows: [{ count: 0, amount: 0 }] }));
    const penalties = await pool.query(`SELECT COUNT(*)::int AS count, COALESCE(SUM(amount),0)::numeric AS amount
      FROM warden_penalties WHERE student_user_id=$1 AND hostel_id=$2 AND status<>'paid'`, [studentId, hostelId]).catch(() => ({ rows: [{ count: 0, amount: 0 }] }));
    const rent = invoices.rows[0], fines = penalties.rows[0];
    return {
      unpaid_rent_count: rent.count, unpaid_rent_amount: Number(rent.amount),
      unpaid_penalty_count: fines.count, unpaid_penalty_amount: Number(fines.amount),
      clear: rent.count === 0 && fines.count === 0,
    };
  }

  // ---- A bed became free: tell students who asked for a room/bed change ----
  async function notifyBedFree(hostelId, roomId) {
    try {
      const room = roomId ? await pool.query("SELECT room_number,floor_label,room_type FROM rooms WHERE id=$1", [roomId]) : { rows: [] };
      const label = room.rows[0] ? `${room.rows[0].floor_label || ""} Room ${room.rows[0].room_number}`.trim() : "a room";
      const waiting = await pool.query(`SELECT DISTINCT student_user_id FROM student_room_change_requests
        WHERE hostel_id=$1 AND status IN ('pending','submitted','open')`, [hostelId]);
      for (const row of waiting.rows) {
        await notifyUserSafe(row.student_user_id, "bed_available", "A bed is now free",
          `A bed has become free in ${label}. Open Room/Bed Change to request it.`, { hostel_id: hostelId, room_id: roomId || null }, "availability_updates");
      }
    } catch (error) { console.error("Bed-free notification failed:", error.message); }
  }

  // ---- Owner/warden rejected a request: remove what the student sent ----
  async function purgeRejectedRequest(bookingId) {
    const booking = await pool.query("SELECT b.id,b.user_id,b.hostel_id,h.name AS hostel_name FROM bookings b JOIN hostels h ON h.id=b.hostel_id WHERE b.id=$1", [bookingId]);
    if (!booking.rowCount) return;
    const docs = await pool.query("SELECT id,storage_key FROM booking_documents WHERE booking_id=$1", [bookingId]).catch(() => ({ rows: [] }));
    for (const doc of docs.rows) { try { await documentStorage.remove(doc.storage_key); } catch (_) { /* file already gone */ } }
    for (const sql of [
      "DELETE FROM booking_document_events WHERE booking_document_id IN (SELECT id FROM booking_documents WHERE booking_id=$1)",
      "DELETE FROM booking_documents WHERE booking_id=$1",
      "DELETE FROM booking_applications WHERE booking_id=$1",
      "DELETE FROM hostel_access_credentials WHERE booking_id=$1",
    ]) { try { await pool.query(sql, [bookingId]); } catch (error) { console.error("Purge step failed:", error.message); } }
    // The booking row itself only links student and hostel; try to remove it
    // too, and keep it (as "rejected", hidden from the owner) only if other
    // records still point at it.
    try { await pool.query("DELETE FROM booking_status_history WHERE booking_id=$1", [bookingId]); await pool.query("DELETE FROM bookings WHERE id=$1", [bookingId]); }
    catch (_) { /* referenced elsewhere; personal data is already removed */ }
    const b = booking.rows[0];
    await notifyUserSafe(b.user_id, "booking_cancelled", `Booking cancelled — ${b.hostel_name}`,
      `${b.hostel_name} could not accept your booking request #${b.id} because no room is available.\n\n• Your booking has been cancelled.\n• The details and documents you sent to this hostel have been deleted from their side.\n• You can apply to other hostels from Find hostels.`,
      { booking_id: b.id, hostel_id: b.hostel_id, status: "cancelled" });
  }

  // Owner and warden reject routes call this after their own update succeeds.
  app.locals.purgeRejectedRequest = purgeRejectedRequest;
  app.locals.notifyBedFree = notifyBedFree;

  // ---- Free beds per hostel (owner): Approve is disabled when 0 ----
  app.get("/api/owner/free-beds", requireAuth, requireRole("owner"), async (req, res) => {
    try {
      const result = await pool.query(`SELECT h.id AS hostel_id,
          COALESCE((SELECT SUM(GREATEST(r.available_capacity,0)) FROM rooms r WHERE r.hostel_id=h.id),0)::int AS free_beds,
          GREATEST(h.available_capacity,0)::int AS hostel_available
        FROM hostels h JOIN hostel_owners ho ON ho.hostel_id=h.id WHERE ho.owner_user_id=$1`, [req.user.id]);
      res.json({ hostels: result.rows.map((r) => ({ hostel_id: r.hostel_id, free_beds: Math.min(r.free_beds, r.hostel_available) })) });
    } catch (error) { res.status(500).json({ error: "Failed to load free beds" }); }
  });

  // ---- Student removes a booking from My Bookings ----
  app.delete("/api/student/bookings/:id", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const bookingId = Number(req.params.id);
    if (!isValidInt(bookingId)) return res.status(400).json({ error: "Invalid booking id" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const found = await client.query("SELECT b.*,h.name AS hostel_name FROM bookings b JOIN hostels h ON h.id=b.hostel_id WHERE b.id=$1 AND b.user_id=$2 FOR UPDATE OF b", [bookingId, req.user.id]);
      if (!found.rowCount) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Booking not found" }); }
      const b = found.rows[0];
      if (b.status === "confirmed" && b.room_id) { await client.query("ROLLBACK"); return res.status(409).json({ error: "You live in this hostel. Use 'Request to leave hostel' in your resident portal instead." }); }
      const wasOpen = ["pending", "confirmed"].includes(b.status);
      if (wasOpen) {
        if (b.status === "confirmed") await releaseHostelCapacity(client, b.hostel_id);
        await client.query("UPDATE bookings SET status='cancelled',updated_at=NOW() WHERE id=$1", [bookingId]);
        await client.query("INSERT INTO booking_status_history (booking_id,previous_status,next_status,actor_user_id,reason) VALUES ($1,$2,'cancelled',$3,'student removed the booking')", [bookingId, b.status, req.user.id]);
        await client.query("UPDATE hostel_access_credentials SET activated_at=NULL WHERE booking_id=$1", [bookingId]).catch(() => {});
      }
      await client.query("UPDATE bookings SET student_hidden_at=NOW() WHERE id=$1", [bookingId]);
      await client.query("COMMIT");
      if (wasOpen) await notifyHostelStaff(b.hostel_id, "booking_cancelled", "Resident cancelled a booking",
        `${req.user.name || "A student"} cancelled booking #${bookingId} at ${b.hostel_name}.`, { booking_id: bookingId, hostel_id: b.hostel_id });
      res.json({ success: true });
    } catch (error) { await client.query("ROLLBACK"); res.status(500).json({ error: "Failed to remove booking" }); }
    finally { client.release(); }
  });

  // ---- 10.17: a student deletes their own account (before or after booking) ----
  // The account is anonymised rather than hard-deleted so paid rent history and
  // hostel records stay intact; the login stops working and any bed is freed.
  app.post("/api/student/account/delete", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const password = String(req.body.password || "");
    if (!password) return res.status(400).json({ error: "Enter your password to confirm" });
    const { verifyPassword, hashPassword } = require("./passwords");
    const user = await pool.query("SELECT id,name,password_hash FROM users WHERE id=$1 AND role='student'", [req.user.id]);
    if (!user.rowCount || !await verifyPassword(password, user.rows[0].password_hash)) return res.status(401).json({ error: "Password is not correct" });
    const living = await pool.query("SELECT b.id,b.hostel_id,b.room_id,h.name AS hostel_name FROM bookings b JOIN hostels h ON h.id=b.hostel_id WHERE b.user_id=$1 AND b.status IN ('pending','confirmed')", [req.user.id]);
    for (const b of living.rows) {
      if (!b.room_id) continue;
      const dues = await duesFor(req.user.id, b.hostel_id);
      if (!dues.clear) return res.status(409).json({ error: `Please clear your pending dues at ${b.hostel_name} first (${dues.unpaid_rent_count} unpaid rent invoice(s), ${dues.unpaid_penalty_count} unpaid penalty(ies)).`, dues });
    }
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const open = await client.query("SELECT b.*,h.name AS hostel_name FROM bookings b JOIN hostels h ON h.id=b.hostel_id WHERE b.user_id=$1 AND b.status IN ('pending','confirmed') FOR UPDATE OF b", [req.user.id]);
      for (const b of open.rows) {
        const next = b.status === "confirmed" && b.room_id ? "completed" : "cancelled";
        if (b.status === "confirmed") await releaseHostelCapacity(client, b.hostel_id);
        if (b.status === "confirmed" && b.room_id) {
          await client.query("UPDATE rooms SET available_capacity=LEAST(available_capacity+1,capacity) WHERE id=$1", [b.room_id]);
          await client.query("UPDATE booking_stays SET checked_out_at=COALESCE(checked_out_at,NOW()) WHERE booking_id=$1", [b.id]).catch(() => {});
        }
        await client.query("UPDATE bookings SET status=$1,updated_at=NOW() WHERE id=$2", [next, b.id]);
        await client.query("INSERT INTO booking_status_history (booking_id,previous_status,next_status,actor_user_id,reason) VALUES ($1,$2,$3,$4,'student deleted their account')", [b.id, b.status, next, req.user.id]);
      }
      await client.query("DELETE FROM hostel_access_credentials WHERE booking_id IN (SELECT id FROM bookings WHERE user_id=$1)", [req.user.id]).catch(() => {});
      await client.query("UPDATE parent_student_links SET status='revoked',revoked_at=NOW() WHERE student_user_id=$1 AND status<>'revoked'", [req.user.id]).catch(() => {});
      await client.query("UPDATE auth_sessions SET revoked_at=NOW() WHERE user_id=$1 AND revoked_at IS NULL", [req.user.id]);
      const scrambled = await hashPassword(require("crypto").randomBytes(24).toString("hex") + "Aa1!");
      await client.query("UPDATE users SET name='Deleted student',email=$1,phone=NULL,password_hash=$2 WHERE id=$3",
        [`deleted-${req.user.id}-${Date.now()}@deleted.staybuddy.local`, scrambled, req.user.id]);
      await client.query("COMMIT");
      for (const b of open.rows) {
        await notifyHostelStaff(b.hostel_id, "student_account_deleted", "A resident deleted their account",
          `${user.rows[0].name} deleted their StayBuddy account. Booking #${b.id} at ${b.hostel_name} was closed${b.room_id ? " and the bed is free again" : ""}.`, { booking_id: b.id, hostel_id: b.hostel_id }).catch(() => {});
        if (b.room_id && b.status === "confirmed") await notifyBedFree(b.hostel_id, b.room_id).catch(() => {});
      }
      res.json({ success: true });
    } catch (error) { await client.query("ROLLBACK"); console.error("Account delete failed:", error.message); res.status(500).json({ error: "Failed to delete account" }); }
    finally { client.release(); }
  });

  // ---- Leave-hostel requests ----
  async function currentStay(studentId) {
    const r = await pool.query(`SELECT b.id,b.hostel_id,b.room_id,h.name AS hostel_name FROM bookings b JOIN hostels h ON h.id=b.hostel_id
      WHERE b.user_id=$1 AND b.status='confirmed' AND b.room_id IS NOT NULL ORDER BY b.updated_at DESC NULLS LAST,b.id DESC LIMIT 1`, [studentId]);
    return r.rows[0] || null;
  }

  app.get("/api/student/leave-requests", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const rows = await pool.query(`SELECT l.*,h.name AS hostel_name FROM hostel_leave_requests l JOIN hostels h ON h.id=l.hostel_id
      WHERE l.student_user_id=$1 ORDER BY l.created_at DESC`, [req.user.id]);
    const stay = await currentStay(req.user.id);
    res.json({ requests: rows.rows, dues: stay ? await duesFor(req.user.id, stay.hostel_id) : null });
  });

  app.post("/api/student/leave-requests", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const reason = String(req.body.reason || "").trim();
    if (reason.length < 3 || reason.length > 1000) return res.status(400).json({ error: "Please give a short reason (3–1000 characters)" });
    // Optional feedback about the hostel; saved as a review that shows on the
    // hostel's reviews.
    const rating = req.body.rating == null || req.body.rating === "" ? null : Number(req.body.rating);
    const feedback = String(req.body.feedback || "").trim();
    if (rating != null && (!Number.isInteger(rating) || rating < 1 || rating > 5)) return res.status(400).json({ error: "Rating must be from 1 to 5 stars" });
    if (feedback.length > 2000) return res.status(400).json({ error: "Feedback can be at most 2000 characters" });
    if (feedback && rating == null) return res.status(400).json({ error: "Choose a star rating for your feedback" });
    const stay = await currentStay(req.user.id);
    if (!stay) return res.status(409).json({ error: "You don't have a room in a hostel yet" });
    try {
      const created = await pool.query("INSERT INTO hostel_leave_requests (booking_id,student_user_id,hostel_id,reason) VALUES ($1,$2,$3,$4) RETURNING *", [stay.id, req.user.id, stay.hostel_id, reason]);
      let reviewSaved = false;
      if (rating != null) {
        await pool.query("INSERT INTO reviews (user_id, hostel_id, overall_rating, cleanliness, facilities, management, text_review) VALUES ($1,$2,$3,$3,$3,$3,$4)",
          [req.user.id, stay.hostel_id, rating, feedback || null]).then(() => { reviewSaved = true; }).catch((e) => console.error("Leave feedback not saved:", e.message));
      }
      await notifyHostelStaff(stay.hostel_id, "leave_request", "Request to leave hostel",
        `${req.user.name || "A student"} asked to leave ${stay.hostel_name}. Check their dues and approve or reject.`, { leave_request_id: created.rows[0].id, booking_id: stay.id });
      res.status(201).json({ request: created.rows[0], review_saved: reviewSaved });
    } catch (error) {
      if (error.code === "23505") return res.status(409).json({ error: "You already have a pending leave request" });
      res.status(500).json({ error: "Failed to send leave request" });
    }
  });

  async function staffHostelIds(user) {
    const sql = user.role === "warden" ? "SELECT hostel_id FROM warden_assignments WHERE warden_user_id=$1" : "SELECT hostel_id FROM hostel_owners WHERE owner_user_id=$1";
    return (await pool.query(sql, [user.id])).rows.map((r) => r.hostel_id);
  }

  app.get("/api/staff/leave-requests", requireAuth, requireRole("warden", "owner"), async (req, res) => {
    await ready;
    const ids = await staffHostelIds(req.user);
    const rows = await pool.query(`SELECT l.*,u.name AS student_name,h.name AS hostel_name,r.room_number,b.bed_number
      FROM hostel_leave_requests l JOIN users u ON u.id=l.student_user_id JOIN hostels h ON h.id=l.hostel_id
      JOIN bookings b ON b.id=l.booking_id LEFT JOIN rooms r ON r.id=b.room_id
      WHERE l.hostel_id=ANY($1::int[]) ORDER BY (l.status='pending') DESC, l.created_at DESC LIMIT 200`, [ids]);
    const out = [];
    for (const row of rows.rows) out.push({ ...row, dues: row.status === "pending" ? await duesFor(row.student_user_id, row.hostel_id) : null });
    res.json({ requests: out });
  });

  app.post("/api/warden/leave-requests/:id/review", requireAuth, requireRole("warden"), async (req, res) => {
    await ready;
    const id = Number(req.params.id), decision = String(req.body.decision || ""), note = String(req.body.note || "").trim().slice(0, 1000);
    if (!isValidInt(id) || !["approved", "rejected"].includes(decision)) return res.status(400).json({ error: "decision must be approved or rejected" });
    const ids = await staffHostelIds(req.user);
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const found = await client.query(`SELECT l.*,b.room_id,b.status AS booking_status,h.name AS hostel_name FROM hostel_leave_requests l
        JOIN bookings b ON b.id=l.booking_id JOIN hostels h ON h.id=l.hostel_id WHERE l.id=$1 AND l.hostel_id=ANY($2::int[]) FOR UPDATE OF l`, [id, ids]);
      if (!found.rowCount) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Leave request not found" }); }
      const l = found.rows[0];
      if (l.status !== "pending") { await client.query("ROLLBACK"); return res.status(409).json({ error: "This request was already reviewed" }); }
      if (decision === "approved") {
        const dues = await duesFor(l.student_user_id, l.hostel_id);
        if (!dues.clear) { await client.query("ROLLBACK"); return res.status(409).json({ error: `Dues are not clear: ${dues.unpaid_rent_count} unpaid rent invoice(s) and ${dues.unpaid_penalty_count} unpaid penalty(ies).`, dues }); }
        await releaseHostelCapacity(client, l.hostel_id);
        if (l.room_id) await client.query("UPDATE rooms SET available_capacity=LEAST(available_capacity+1,capacity) WHERE id=$1", [l.room_id]);
        await client.query("UPDATE booking_stays SET checked_out_at=COALESCE(checked_out_at,NOW()),checked_out_by_user_id=COALESCE(checked_out_by_user_id,$1) WHERE booking_id=$2", [req.user.id, l.booking_id]).catch(() => {});
        await client.query("UPDATE bookings SET status='completed',updated_at=NOW() WHERE id=$1", [l.booking_id]);
        await client.query("INSERT INTO booking_status_history (booking_id,previous_status,next_status,actor_user_id,reason) VALUES ($1,'confirmed','completed',$2,'leave request approved')", [l.booking_id, req.user.id]);
        await client.query("DELETE FROM hostel_access_credentials WHERE booking_id=$1", [l.booking_id]).catch(() => {});
      }
      await client.query("UPDATE hostel_leave_requests SET status=$1,review_note=$2,reviewed_by_user_id=$3,reviewed_at=NOW() WHERE id=$4", [decision, note || null, req.user.id, id]);
      await client.query("COMMIT");
      if (decision === "approved") {
        await notifyUserSafe(l.student_user_id, "leave_approved", `You have left ${l.hostel_name}`,
          `Your request to leave ${l.hostel_name} was approved. Your dues are clear and your resident portal for this hostel is closed. You can now book another hostel.`, { leave_request_id: id, hostel_id: l.hostel_id });
        await notifyHostelStaff(l.hostel_id, "leave_approved", "Resident left the hostel", `A leave request (#${id}) was approved and the bed is free again.`, { leave_request_id: id });
        await notifyBedFree(l.hostel_id, l.room_id);
      } else {
        await notifyUserSafe(l.student_user_id, "leave_rejected", "Leave request not approved",
          `Your request to leave ${l.hostel_name} was not approved.${note ? " Reason: " + note : ""}`, { leave_request_id: id });
      }
      res.json({ success: true });
    } catch (error) { await client.query("ROLLBACK"); console.error("Leave review failed:", error.message); res.status(500).json({ error: "Failed to review leave request" }); }
    finally { client.release(); }
  });
}

module.exports = { registerRound9Routes };
