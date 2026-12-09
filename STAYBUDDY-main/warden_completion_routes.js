// Warden use-case completion (W-1 complaints, W-2 attendance, empty beds):
// complaint metrics, mark invalid/duplicate, resolve a related group together,
// curfew compliance and irregular-pattern flags, attendance event listing for
// corrections, and real empty-bed data with notifications.

const EFFECTIVE_EVENTS = `
  SELECT e.id, e.hostel_id, e.student_user_id, e.source, e.entry_point,
         COALESCE(c.corrected_direction, e.direction) AS direction,
         COALESCE(c.corrected_occurred_at, e.occurred_at) AS occurred_at,
         e.direction AS original_direction, e.occurred_at AS original_occurred_at,
         (c.id IS NOT NULL) AS corrected, c.reason AS correction_reason
    FROM attendance_events e
    LEFT JOIN LATERAL (SELECT * FROM attendance_corrections ac WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC, ac.id DESC LIMIT 1) c ON true`;

function registerWardenCompletionRoutes({ app, pool, requireAuth, requireRole, isValidInt, wardenHasHostel, createNotification }) {
  const warden = [requireAuth, requireRole("warden")];

  async function assignedHostel(userId, requested) {
    if (requested != null && requested !== "") {
      const id = Number(requested);
      return isValidInt(id) && (await wardenHasHostel(pool, userId, id)) ? id : null;
    }
    const r = await pool.query("SELECT hostel_id FROM warden_assignments WHERE warden_user_id=$1 ORDER BY hostel_id LIMIT 1", [userId]);
    return r.rows[0]?.hostel_id ?? null;
  }

  async function residents(hostelId) {
    const r = await pool.query(
      `SELECT DISTINCT ON (b.user_id) b.user_id, u.name, u.phone, rm.room_number, b.bed_number
         FROM bookings b JOIN users u ON u.id=b.user_id LEFT JOIN rooms rm ON rm.id=b.room_id
        WHERE b.hostel_id=$1 AND b.status='confirmed'
        ORDER BY b.user_id, b.updated_at DESC NULLS LAST`,
      [hostelId],
    );
    return r.rows;
  }

  async function curfewSettings(hostelId) {
    const r = await pool.query("SELECT curfew_time, timezone, enabled, grace_minutes FROM hostel_attendance_settings WHERE hostel_id=$1", [hostelId]);
    return r.rows[0] || { curfew_time: "22:00:00", timezone: "Asia/Karachi", enabled: false, grace_minutes: 0 };
  }

  // ---- W-1 complaints ------------------------------------------------------
  app.get("/api/warden/complaints/metrics", ...warden, async (req, res) => {
    try {
      const r = await pool.query(
        `SELECT
            COUNT(*) FILTER (WHERE c.status IN ('open','in_progress'))::int AS open_count,
            COUNT(*) FILTER (WHERE c.status='open')::int AS new_count,
            COUNT(*) FILTER (WHERE c.status='in_progress')::int AS in_progress_count,
            COUNT(*) FILTER (WHERE c.status IN ('resolved','closed'))::int AS resolved_count,
            COUNT(*) FILTER (WHERE c.reopen_count > 0)::int AS reopened_count,
            COUNT(*) FILTER (WHERE c.escalated_at IS NOT NULL)::int AS escalated_count,
            COUNT(*) FILTER (WHERE c.sla_due_at < NOW() AND c.status IN ('open','in_progress'))::int AS overdue_count,
            ROUND(AVG(EXTRACT(EPOCH FROM (c.resolved_at - c.created_at))/3600) FILTER (WHERE c.resolved_at IS NOT NULL)::numeric, 1) AS avg_resolution_hours
           FROM complaints c JOIN warden_assignments wa ON wa.hostel_id=c.hostel_id WHERE wa.warden_user_id=$1`,
        [req.user.id],
      );
      const byCategory = await pool.query(
        `SELECT c.category, COUNT(*)::int AS count, COUNT(*) FILTER (WHERE c.status IN ('open','in_progress'))::int AS open
           FROM complaints c JOIN warden_assignments wa ON wa.hostel_id=c.hostel_id WHERE wa.warden_user_id=$1
          GROUP BY c.category ORDER BY count DESC`,
        [req.user.id],
      );
      const groups = await pool.query(
        `SELECT l.primary_complaint_id, COUNT(*)::int AS linked
           FROM complaint_related_links l JOIN complaints p ON p.id=l.primary_complaint_id
           JOIN warden_assignments wa ON wa.hostel_id=p.hostel_id WHERE wa.warden_user_id=$1
          GROUP BY l.primary_complaint_id`,
        [req.user.id],
      );
      res.json({ ...r.rows[0], by_category: byCategory.rows, related_groups: groups.rows });
    } catch (error) {
      res.status(500).json({ error: "Failed to load complaint metrics" });
    }
  });

  async function wardenComplaint(client, userId, id) {
    const r = await client.query(
      "SELECT c.* FROM complaints c JOIN warden_assignments wa ON wa.hostel_id=c.hostel_id WHERE c.id=$1 AND wa.warden_user_id=$2 FOR UPDATE OF c",
      [id, userId],
    );
    return r.rows[0] || null;
  }

  app.post("/api/warden/complaints/:id/mark-invalid", ...warden, async (req, res) => {
    const id = Number(req.params.id);
    const kind = String(req.body?.kind || "invalid");
    const reason = String(req.body?.reason || "").trim();
    const duplicateOf = req.body?.duplicate_of == null ? null : Number(req.body.duplicate_of);
    if (!isValidInt(id) || !["invalid", "duplicate"].includes(kind) || !reason || reason.length > 2000 || (kind === "duplicate" && !isValidInt(duplicateOf))) {
      return res.status(400).json({ error: "kind (invalid/duplicate), reason and duplicate_of for duplicates are required" });
    }
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const c = await wardenComplaint(client, req.user.id, id);
      if (!c) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Complaint not found" }); }
      if (!["open", "in_progress"].includes(c.status)) { await client.query("ROLLBACK"); return res.status(409).json({ error: "Only open complaints can be marked invalid or duplicate" }); }
      if (kind === "duplicate") {
        const original = await wardenComplaint(client, req.user.id, duplicateOf);
        if (!original || original.id === c.id || Number(original.hostel_id) !== Number(c.hostel_id)) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Original complaint not found in this hostel" }); }
        await client.query(
          "INSERT INTO complaint_related_links (source_complaint_id,primary_complaint_id,reason,idempotency_key,linked_by_user_id) VALUES ($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING",
          [c.id, duplicateOf, `Duplicate: ${reason}`, `dup-${c.id}-${duplicateOf}`, req.user.id],
        );
      }
      const updated = await client.query("UPDATE complaints SET status='closed', resolved_at=NOW(), resolution_due_at=NULL, assigned_to=$2 WHERE id=$1 RETURNING *", [c.id, req.user.id]);
      await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id) VALUES ($1,$2,'closed',$3)", [c.id, c.status, req.user.id]);
      await client.query(
        "INSERT INTO complaint_activity_events (complaint_id,event_type,actor_user_id,details) VALUES ($1,$2,$3,$4::jsonb)",
        [c.id, kind === "duplicate" ? "marked_duplicate" : "marked_invalid", req.user.id, JSON.stringify({ reason, duplicate_of: duplicateOf })],
      );
      await createNotification(client, c.user_id, "complaint_status", kind === "duplicate" ? "Complaint merged" : "Complaint closed",
        kind === "duplicate" ? `Your complaint duplicates #${duplicateOf} and will be handled there. ${reason}` : `Your complaint was closed as invalid: ${reason}`,
        { complaint_id: c.id, status: "closed", duplicate_of: duplicateOf }, "complaint_updates");
      await client.query("COMMIT");
      res.json({ complaint: updated.rows[0] });
    } catch (error) {
      await client.query("ROLLBACK");
      res.status(500).json({ error: "Failed to update complaint" });
    } finally {
      client.release();
    }
  });

  app.post("/api/warden/complaints/:id/resolve-group", ...warden, async (req, res) => {
    const id = Number(req.params.id);
    const summary = String(req.body?.safe_resolution_summary || "").trim();
    const actions = String(req.body?.actions_taken || "").trim();
    if (!isValidInt(id) || !summary || !actions || summary.length > 4000 || actions.length > 4000) return res.status(400).json({ error: "safe_resolution_summary and actions_taken are required" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const primary = await wardenComplaint(client, req.user.id, id);
      if (!primary) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Complaint not found" }); }
      const linked = await client.query("SELECT source_complaint_id AS id FROM complaint_related_links WHERE primary_complaint_id=$1", [id]);
      const ids = [id, ...linked.rows.map((r) => Number(r.id))];
      const resolved = [];
      for (const cid of ids) {
        const c = await wardenComplaint(client, req.user.id, cid);
        if (!c || !["open", "in_progress"].includes(c.status)) continue;
        await client.query("UPDATE complaints SET status='resolved', assigned_to=$2, resolved_at=NOW(), resolution_due_at=NOW()+INTERVAL '72 hours' WHERE id=$1", [cid, req.user.id]);
        await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id) VALUES ($1,$2,'resolved',$3)", [cid, c.status, req.user.id]);
        await client.query(
          `INSERT INTO complaint_resolution_records (complaint_id,final_status,safe_resolution_summary,actions_taken,resolver_user_id,resolved_at)
           VALUES ($1,'resolved',$2,$3,$4,NOW())
           ON CONFLICT (complaint_id) DO UPDATE SET safe_resolution_summary=EXCLUDED.safe_resolution_summary, actions_taken=EXCLUDED.actions_taken, resolved_at=NOW()`,
          [cid, summary, actions, req.user.id],
        );
        await client.query("INSERT INTO complaint_activity_events (complaint_id,event_type,actor_user_id,details) VALUES ($1,'group_resolved',$2,$3::jsonb)", [cid, req.user.id, JSON.stringify({ primary_complaint_id: id, group_size: ids.length })]);
        await createNotification(client, c.user_id, "complaint_status", "Complaint resolved", `Your complaint was resolved: ${summary}`.slice(0, 400), { complaint_id: cid, status: "resolved" }, "complaint_updates");
        resolved.push(cid);
      }
      await client.query("COMMIT");
      res.json({ resolved_complaint_ids: resolved });
    } catch (error) {
      await client.query("ROLLBACK");
      console.error("GROUP RESOLVE FAILED:", error.message);
      res.status(500).json({ error: "Failed to resolve complaint group" });
    } finally {
      client.release();
    }
  });

  // ---- W-2 attendance ------------------------------------------------------
  app.get("/api/warden/curfew-compliance", ...warden, async (req, res) => {
    try {
      const hostelId = await assignedHostel(req.user.id, req.query.hostel_id);
      if (!hostelId) return res.status(404).json({ error: "Hostel not found" });
      const settings = await curfewSettings(hostelId);
      const date = /^\d{4}-\d{2}-\d{2}$/.test(String(req.query.date || "")) ? String(req.query.date) : null;
      const curfew = await pool.query(
        `SELECT ((COALESCE($1::date, (NOW() AT TIME ZONE $2)::date) + $3::time) AT TIME ZONE $2) AS curfew_at,
                COALESCE($1::date, (NOW() AT TIME ZONE $2)::date)::text AS policy_date`,
        [date, settings.timezone || "Asia/Karachi", settings.curfew_time || "22:00:00"],
      );
      const curfewAt = new Date(curfew.rows[0].curfew_at);
      const graceMs = (Number(settings.grace_minutes) || 0) * 60000;
      const people = await residents(hostelId);
      const events = await pool.query(
        `SELECT * FROM (${EFFECTIVE_EVENTS} WHERE e.hostel_id=$1) x WHERE x.occurred_at <= $2::timestamptz + INTERVAL '8 hours' AND x.occurred_at >= $2::timestamptz - INTERVAL '2 days' ORDER BY x.occurred_at`,
        [hostelId, curfewAt],
      );
      const byStudent = new Map();
      for (const e of events.rows) {
        if (!byStudent.has(e.student_user_id)) byStudent.set(e.student_user_id, []);
        byStudent.get(e.student_user_id).push(e);
      }
      const now = new Date();
      const rows = people.map((p) => {
        const list = byStudent.get(p.user_id) || [];
        const beforeCurfew = list.filter((e) => new Date(e.occurred_at) <= curfewAt).pop();
        const after = list.filter((e) => new Date(e.occurred_at) > curfewAt);
        const lastNow = list.filter((e) => new Date(e.occurred_at) <= now).pop();
        const returnedLate = beforeCurfew?.direction === "out" ? after.find((e) => e.direction === "in") : null;
        let status;
        if (now < curfewAt) status = lastNow ? (lastNow.direction === "in" ? "in_hostel" : "out") : "no_record";
        else if (!beforeCurfew) status = lastNow ? (lastNow.direction === "in" ? "in_hostel" : "out") : "no_record";
        else if (beforeCurfew.direction === "in") status = "in_hostel";
        else if (returnedLate) status = new Date(returnedLate.occurred_at) - curfewAt <= graceMs ? "in_hostel" : "returned_late";
        else status = "not_returned";
        return {
          student_id: p.user_id,
          name: p.name,
          phone: p.phone,
          room_number: p.room_number,
          bed_number: p.bed_number,
          status,
          last_event: lastNow || null,
          returned_at: returnedLate?.occurred_at || null,
          minutes_late: returnedLate ? Math.round((new Date(returnedLate.occurred_at) - curfewAt) / 60000) : null,
        };
      });
      const exceptions = await pool.query(
        "SELECT x.*, u.name FROM attendance_exceptions x JOIN users u ON u.id=x.student_user_id WHERE x.hostel_id=$1 AND x.policy_date=$2::date ORDER BY x.created_at DESC",
        [hostelId, curfew.rows[0].policy_date],
      );
      res.json({
        hostel_id: hostelId,
        policy_date: curfew.rows[0].policy_date,
        curfew_at: curfewAt,
        curfew_passed: now >= curfewAt,
        curfew_enabled: settings.enabled,
        summary: {
          residents: rows.length,
          in_hostel: rows.filter((r) => r.status === "in_hostel").length,
          not_returned: rows.filter((r) => r.status === "not_returned").length,
          returned_late: rows.filter((r) => r.status === "returned_late").length,
          no_record: rows.filter((r) => r.status === "no_record" || r.status === "out").length,
        },
        residents: rows.sort((a, b) => ["not_returned", "returned_late", "out", "no_record", "in_hostel"].indexOf(a.status) - ["not_returned", "returned_late", "out", "no_record", "in_hostel"].indexOf(b.status)),
        exceptions: exceptions.rows,
      });
    } catch (error) {
      console.error("CURFEW COMPLIANCE FAILED:", error.message);
      res.status(500).json({ error: "Failed to load curfew compliance" });
    }
  });

  app.get("/api/warden/attendance/patterns", ...warden, async (req, res) => {
    try {
      const hostelId = await assignedHostel(req.user.id, req.query.hostel_id);
      if (!hostelId) return res.status(404).json({ error: "Hostel not found" });
      const days = Math.min(Math.max(Number(req.query.days) || 14, 7), 60);
      const settings = await curfewSettings(hostelId);
      const tz = settings.timezone || "Asia/Karachi";
      const curfewHour = Number(String(settings.curfew_time || "22:00").split(":")[0]);
      const people = await residents(hostelId);
      const events = await pool.query(
        `SELECT x.*, (x.occurred_at AT TIME ZONE $3)::date AS local_date, EXTRACT(HOUR FROM x.occurred_at AT TIME ZONE $3)::int AS local_hour
           FROM (${EFFECTIVE_EVENTS} WHERE e.hostel_id=$1) x
          WHERE x.occurred_at >= NOW() - ($2::int * INTERVAL '1 day') ORDER BY x.occurred_at`,
        [hostelId, days, tz],
      );
      const exceptions = await pool.query(
        "SELECT student_user_id, exception_type, COUNT(*)::int AS count FROM attendance_exceptions WHERE hostel_id=$1 AND policy_date >= (NOW() - ($2::int * INTERVAL '1 day'))::date GROUP BY student_user_id, exception_type",
        [hostelId, days],
      );
      const rows = people.map((p) => {
        const mine = events.rows.filter((e) => e.student_user_id === p.user_id);
        const lateIns = mine.filter((e) => e.direction === "in" && (e.local_hour >= curfewHour || e.local_hour < 5));
        const nightOuts = mine.filter((e) => e.direction === "out" && (e.local_hour >= curfewHour || e.local_hour < 5));
        const activeDays = new Set(mine.map((e) => String(e.local_date))).size;
        const ex = exceptions.rows.filter((x) => x.student_user_id === p.user_id);
        const absences = ex.filter((x) => x.exception_type === "absent_at_curfew").reduce((s, x) => s + x.count, 0);
        const flags = [];
        if (lateIns.length >= 3) flags.push(`${lateIns.length} late returns in ${days} days`);
        if (absences >= 2) flags.push(`${absences} nights absent at curfew`);
        if (nightOuts.length >= 2) flags.push(`${nightOuts.length} exits after curfew`);
        if (activeDays === 0) flags.push("No gate activity recorded");
        return { student_id: p.user_id, name: p.name, room_number: p.room_number, late_returns: lateIns.length, night_exits: nightOuts.length, absences, active_days: activeDays, event_count: mine.length, irregular: flags.length > 0 && activeDays > 0 ? true : flags.length > 0, flags };
      });
      res.json({ hostel_id: hostelId, days, curfew_time: settings.curfew_time, students: rows.sort((a, b) => b.flags.length - a.flags.length || b.late_returns - a.late_returns) });
    } catch (error) {
      console.error("ATTENDANCE PATTERNS FAILED:", error.message);
      res.status(500).json({ error: "Failed to load attendance patterns" });
    }
  });

  app.get("/api/warden/attendance/event-log", ...warden, async (req, res) => {
    try {
      const hostelId = await assignedHostel(req.user.id, req.query.hostel_id);
      if (!hostelId) return res.status(404).json({ error: "Hostel not found" });
      const days = Math.min(Math.max(Number(req.query.days) || 3, 1), 30);
      const studentId = req.query.student_id ? Number(req.query.student_id) : null;
      const r = await pool.query(
        `SELECT x.*, u.name AS student_name FROM (${EFFECTIVE_EVENTS} WHERE e.hostel_id=$1) x JOIN users u ON u.id=x.student_user_id
          WHERE x.occurred_at >= NOW() - ($2::int * INTERVAL '1 day') AND ($3::int IS NULL OR x.student_user_id=$3)
          ORDER BY x.occurred_at DESC LIMIT 300`,
        [hostelId, days, studentId],
      );
      res.json({ hostel_id: hostelId, events: r.rows });
    } catch (error) {
      res.status(500).json({ error: "Failed to load attendance events" });
    }
  });

  // ---- P-8 transport (staff view) -------------------------------------------
  app.get("/api/staff/transport-services", requireAuth, requireRole("warden", "owner"), async (req, res) => {
    try {
      const relation = req.user.role === "owner" ? "hostel_owners" : "warden_assignments";
      const column = req.user.role === "owner" ? "owner_user_id" : "warden_user_id";
      const services = await pool.query(
        `SELECT s.*, h.name AS hostel_name,
                COALESCE((SELECT jsonb_agg(to_jsonb(st) ORDER BY st.stop_order) FROM hostel_transport_stops st WHERE st.service_id=s.id), '[]'::jsonb) AS stops,
                COALESCE((SELECT jsonb_agg(jsonb_build_object('id',a.id,'student_user_id',a.student_user_id,'student_name',u.name,'pickup_stop_id',a.pickup_stop_id,'dropoff_stop_id',a.dropoff_stop_id))
                            FROM student_transport_assignments a JOIN users u ON u.id=a.student_user_id WHERE a.service_id=s.id AND a.active=true), '[]'::jsonb) AS assignments
           FROM hostel_transport_services s JOIN ${relation} r ON r.hostel_id=s.hostel_id AND r.${column}=$1 JOIN hostels h ON h.id=s.hostel_id
          WHERE s.active=true ORDER BY s.created_at DESC`,
        [req.user.id],
      );
      const hostels = await pool.query(`SELECT h.id, h.name FROM ${relation} r JOIN hostels h ON h.id=r.hostel_id WHERE r.${column}=$1 ORDER BY h.name`, [req.user.id]);
      const residentsRows = await pool.query(
        `SELECT DISTINCT b.user_id AS id, u.name, b.hostel_id FROM bookings b JOIN users u ON u.id=b.user_id JOIN ${relation} r ON r.hostel_id=b.hostel_id AND r.${column}=$1
          WHERE b.status='confirmed' ORDER BY u.name`,
        [req.user.id],
      );
      res.json({ services: services.rows, hostels: hostels.rows, residents: residentsRows.rows });
    } catch (error) {
      console.error("STAFF TRANSPORT FAILED:", error.message);
      res.status(500).json({ error: "Failed to load transport services" });
    }
  });

  // ---- Empty beds -------------------------------------------------------------
  app.get("/api/warden/empty-beds", ...warden, async (req, res) => {
    try {
      const r = await pool.query(
        `SELECT r.id AS room_id, r.room_number, COALESCE(r.floor_label,'Ground Floor') AS floor_label, r.room_type, r.monthly_rent, r.capacity,
                rb.id AS bed_id, rb.bed_number, h.id AS hostel_id, h.name AS hostel_name
           FROM rooms r
           JOIN warden_assignments wa ON wa.hostel_id=r.hostel_id AND wa.warden_user_id=$1
           JOIN hostels h ON h.id=r.hostel_id
           JOIN room_beds rb ON rb.room_id=r.id
          WHERE COALESCE(rb.status,'available') NOT IN ('maintenance','blocked','inactive','occupied')
            AND NOT EXISTS (SELECT 1 FROM bookings b WHERE b.room_id=r.id AND b.bed_number=rb.bed_number AND b.status IN ('confirmed','pending'))
          ORDER BY r.floor_label, r.room_number, rb.bed_number`,
        [req.user.id],
      );
      // Rooms without bed records: count free capacity instead.
      const loose = await pool.query(
        `SELECT r.id AS room_id, r.room_number, COALESCE(r.floor_label,'Ground Floor') AS floor_label, r.room_type, r.monthly_rent, r.capacity,
                GREATEST(r.capacity - (SELECT COUNT(*) FROM bookings b WHERE b.room_id=r.id AND b.status IN ('confirmed','pending')), 0)::int AS free,
                h.id AS hostel_id, h.name AS hostel_name
           FROM rooms r JOIN warden_assignments wa ON wa.hostel_id=r.hostel_id AND wa.warden_user_id=$1 JOIN hostels h ON h.id=r.hostel_id
          WHERE NOT EXISTS (SELECT 1 FROM room_beds rb WHERE rb.room_id=r.id)`,
        [req.user.id],
      );
      const beds = [...r.rows];
      for (const room of loose.rows) {
        for (let i = 1; i <= room.free; i += 1) beds.push({ ...room, bed_id: null, bed_number: `Free ${i}` });
      }
      res.json(beds);
    } catch (error) {
      console.error("EMPTY BEDS FAILED:", error.message);
      res.status(500).json({ error: "Failed to load empty beds" });
    }
  });

  app.post("/api/warden/empty-beds/notify", ...warden, async (req, res) => {
    const roomId = Number(req.body?.room_id);
    if (!isValidInt(roomId)) return res.status(400).json({ error: "room_id is required" });
    const room = await pool.query(
      "SELECT r.*, h.name AS hostel_name, h.city, h.university FROM rooms r JOIN hostels h ON h.id=r.hostel_id JOIN warden_assignments wa ON wa.hostel_id=r.hostel_id AND wa.warden_user_id=$2 WHERE r.id=$1",
      [roomId, req.user.id],
    );
    if (!room.rowCount) return res.status(404).json({ error: "Room not found" });
    const rm = room.rows[0];
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      // Students who favourited this hostel or have a matching availability alert.
      const recipients = await client.query(
        `SELECT DISTINCT user_id FROM (
           SELECT f.user_id FROM favorites f WHERE f.hostel_id=$1
           UNION SELECT a.student_user_id FROM hostel_availability_alerts a
            WHERE a.active=true AND ((a.city IS NOT NULL AND $2 ILIKE '%'||a.city||'%') OR (a.university IS NOT NULL AND COALESCE($3,'') ILIKE '%'||a.university||'%'))
              AND (a.max_price IS NULL OR a.max_price >= COALESCE($4, 0))
         ) x`,
        [rm.hostel_id, rm.city, rm.university, rm.monthly_rent],
      );
      for (const r of recipients.rows) {
        await createNotification(client, r.user_id, "hostel_availability", "A bed just opened up",
          `${rm.hostel_name}: a ${rm.room_type || ""} bed is free in room ${rm.room_number}${rm.monthly_rent ? ` (PKR ${rm.monthly_rent}/month)` : ""}.`,
          { hostel_id: rm.hostel_id, room_id: rm.id }, "availability_updates");
      }
      await client.query("COMMIT");
      res.json({ notified: recipients.rowCount });
    } catch (error) {
      await client.query("ROLLBACK");
      res.status(500).json({ error: "Failed to notify residents" });
    } finally {
      client.release();
    }
  });
}

module.exports = { registerWardenCompletionRoutes };
