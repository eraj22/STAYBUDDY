// Parent use-case completion (P-1, P-2, P-4, P-6, P-7): the child's hostel
// (amenities, room, staff contacts), weekly/monthly attendance patterns with
// missed-curfew alerts, a fee-due reminder summary and geofence editing.

function registerParentCompletionRoutes({ app, pool, requireAuth, requireRole, isValidInt }) {
  const parent = [requireAuth, requireRole("parent")];

  async function linked(parentId, studentId) {
    if (!isValidInt(studentId)) return false;
    const r = await pool.query("SELECT 1 FROM parent_student_links WHERE parent_user_id=$1 AND student_user_id=$2 AND status='active'", [parentId, studentId]);
    return r.rowCount > 0;
  }

  // P-1 / P-4: hostel, room, amenities and who to call.
  app.get("/api/parent/children/:studentId/hostel", ...parent, async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!(await linked(req.user.id, studentId))) return res.status(404).json({ error: "Linked resident not found" });
    try {
      const booking = await pool.query(
        `SELECT b.id, b.status, b.check_in, b.check_out, b.bed_number, b.hostel_id, rm.room_number, rm.room_type, rm.monthly_rent, rm.amenities AS room_amenities
           FROM bookings b LEFT JOIN rooms rm ON rm.id=b.room_id
          WHERE b.user_id=$1 AND b.status IN ('confirmed','pending')
          ORDER BY CASE b.status WHEN 'confirmed' THEN 0 ELSE 1 END, b.updated_at DESC NULLS LAST, b.id DESC LIMIT 1`,
        [studentId],
      );
      const student = await pool.query("SELECT id, name, email, phone FROM users WHERE id=$1", [studentId]);
      if (!booking.rowCount) return res.json({ student: student.rows[0], booking: null, hostel: null, wardens: [] });
      const b = booking.rows[0];
      const [hostel, wardens, owners] = await Promise.all([
        pool.query(
          `SELECT id, name, address, city, area, hostel_type, university, amenities, facilities, rules, mess_info, media, contact_phone, contact_email,
                  latitude, longitude, curfew_hour, meal_included, food_type, internet_speed_mbps
             FROM hostels WHERE id=$1`,
          [b.hostel_id],
        ),
        pool.query("SELECT u.id, u.name, u.phone FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id WHERE wa.hostel_id=$1 AND u.account_status='active'", [b.hostel_id]),
        pool.query("SELECT u.id, u.name, u.phone FROM hostel_owners ho JOIN users u ON u.id=ho.owner_user_id WHERE ho.hostel_id=$1", [b.hostel_id]),
      ]);
      const settings = await pool.query("SELECT curfew_time FROM hostel_attendance_settings WHERE hostel_id=$1", [b.hostel_id]);
      res.json({
        student: student.rows[0],
        booking: b,
        hostel: { ...hostel.rows[0], curfew_time: settings.rows[0]?.curfew_time || null },
        wardens: wardens.rows,
        owners: owners.rows,
      });
    } catch (error) {
      console.error("GUARDIAN CHILD HOSTEL FAILED:", error.message);
      res.status(500).json({ error: "Failed to load hostel details" });
    }
  });

  // P-2: weekly/monthly attendance pattern + missed-curfew alerts.
  app.get("/api/parent/children/:studentId/attendance-pattern", ...parent, async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!(await linked(req.user.id, studentId))) return res.status(404).json({ error: "Linked resident not found" });
    const period = req.query.period === "month" ? "month" : "week";
    const days = period === "month" ? 30 : 7;
    try {
      const hostel = await pool.query(
        `SELECT b.hostel_id, COALESCE(s.timezone,'Asia/Karachi') AS tz, COALESCE(s.curfew_time,'22:00')::text AS curfew_time
           FROM bookings b LEFT JOIN hostel_attendance_settings s ON s.hostel_id=b.hostel_id
          WHERE b.user_id=$1 AND b.status='confirmed' ORDER BY b.updated_at DESC NULLS LAST LIMIT 1`,
        [studentId],
      );
      const tz = hostel.rows[0]?.tz || "Asia/Karachi";
      const curfew = String(hostel.rows[0]?.curfew_time || "22:00").slice(0, 5);
      const curfewMinutes = Number(curfew.slice(0, 2)) * 60 + Number(curfew.slice(3, 5));
      const events = await pool.query(
        `SELECT COALESCE(c.corrected_direction,e.direction) AS direction, COALESCE(c.corrected_occurred_at,e.occurred_at) AS occurred_at,
                ((COALESCE(c.corrected_occurred_at,e.occurred_at)) AT TIME ZONE $3)::date::text AS local_date,
                (EXTRACT(HOUR FROM COALESCE(c.corrected_occurred_at,e.occurred_at) AT TIME ZONE $3)*60 + EXTRACT(MINUTE FROM COALESCE(c.corrected_occurred_at,e.occurred_at) AT TIME ZONE $3))::int AS local_minutes
           FROM attendance_events e
           LEFT JOIN LATERAL (SELECT * FROM attendance_corrections ac WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC, ac.id DESC LIMIT 1) c ON true
          WHERE e.student_user_id=$1 AND COALESCE(c.corrected_occurred_at,e.occurred_at) >= NOW() - ($2::int * INTERVAL '1 day')
          ORDER BY occurred_at`,
        [studentId, days, tz],
      );
      const exceptions = await pool.query(
        "SELECT x.id, x.policy_date::text AS policy_date, x.exception_type, x.status, x.created_at, h.name AS hostel_name FROM attendance_exceptions x JOIN hostels h ON h.id=x.hostel_id WHERE x.student_user_id=$1 AND x.policy_date >= (NOW() - ($2::int * INTERVAL '1 day'))::date ORDER BY x.policy_date DESC",
        [studentId, days],
      );
      const byDay = new Map();
      for (let i = days - 1; i >= 0; i -= 1) {
        const d = new Date(Date.now() - i * 86400000);
        byDay.set(d.toISOString().slice(0, 10), { date: d.toISOString().slice(0, 10), first_out: null, last_in: null, events: 0, late_return: false, missed_curfew: false });
      }
      for (const e of events.rows) {
        const day = byDay.get(e.local_date);
        if (!day) continue;
        day.events += 1;
        if (e.direction === "out" && !day.first_out) day.first_out = e.occurred_at;
        if (e.direction === "in") {
          day.last_in = e.occurred_at;
          if (e.local_minutes > curfewMinutes || e.local_minutes < 300) day.late_return = true;
        }
      }
      for (const x of exceptions.rows) {
        const day = byDay.get(x.policy_date);
        if (day && x.exception_type === "absent_at_curfew") day.missed_curfew = true;
        if (day && x.exception_type === "late_return") day.late_return = true;
      }
      const list = [...byDay.values()];
      res.json({
        period,
        curfew_time: curfew,
        days: list,
        totals: {
          days_with_activity: list.filter((d) => d.events > 0).length,
          late_returns: list.filter((d) => d.late_return).length,
          missed_curfews: list.filter((d) => d.missed_curfew).length,
          on_time_days: list.filter((d) => d.events > 0 && !d.late_return && !d.missed_curfew).length,
        },
        missed_curfew_alerts: exceptions.rows,
      });
    } catch (error) {
      console.error("ATTENDANCE PATTERN FAILED:", error.message);
      res.status(500).json({ error: "Failed to load attendance pattern" });
    }
  });

  // P-6: next fee due for each linked child.
  app.get("/api/parent/fee-reminders", ...parent, async (req, res) => {
    try {
      const r = await pool.query(
        `SELECT DISTINCT ON (a.student_user_id) a.student_user_id, u.name AS student_name, i.id AS invoice_id, i.amount, i.currency, i.due_date, i.status,
                GREATEST(i.amount - COALESCE((SELECT SUM(fa.amount) FROM fee_receipt_allocations fa WHERE fa.invoice_id=i.id),0), 0) AS remaining_amount,
                (i.due_date - CURRENT_DATE) AS days_until_due, h.name AS hostel_name, s.title
           FROM parent_student_links l
           JOIN student_fee_assignments a ON a.student_user_id=l.student_user_id
           JOIN fee_invoices i ON i.assignment_id=a.id
           JOIN hostel_fee_schedules s ON s.id=a.schedule_id
           JOIN hostels h ON h.id=s.hostel_id
           JOIN users u ON u.id=a.student_user_id
          WHERE l.parent_user_id=$1 AND l.status='active' AND i.status NOT IN ('paid','cancelled','void')
          ORDER BY a.student_user_id, i.due_date ASC`,
        [req.user.id],
      );
      res.json({ reminders: r.rows.filter((x) => Number(x.remaining_amount) > 0) });
    } catch (error) {
      console.error("FEE REMINDERS FAILED:", error.message);
      res.status(500).json({ error: "Failed to load fee reminders" });
    }
  });

  // P-7: edit a safe zone (name / centre / radius).
  app.patch("/api/parent/children/:studentId/geofences/:id", ...parent, async (req, res) => {
    const studentId = Number(req.params.studentId), id = Number(req.params.id);
    if (!(await linked(req.user.id, studentId)) || !isValidInt(id)) return res.status(404).json({ error: "Geofence not found" });
    const name = req.body.name == null ? null : String(req.body.name).trim();
    const lat = req.body.latitude == null ? null : Number(req.body.latitude);
    const lng = req.body.longitude == null ? null : Number(req.body.longitude);
    const radius = req.body.radius_m == null ? null : Number(req.body.radius_m);
    if ((name != null && (!name || name.length > 120)) || (lat != null && (!Number.isFinite(lat) || Math.abs(lat) > 90)) || (lng != null && (!Number.isFinite(lng) || Math.abs(lng) > 180)) || (radius != null && (!Number.isInteger(radius) || radius < 50 || radius > 5000))) {
      return res.status(400).json({ error: "Valid name, coordinates and radius_m (50-5000) are required" });
    }
    const r = await pool.query(
      `UPDATE location_geofences SET name=COALESCE($1,name), latitude=COALESCE($2,latitude), longitude=COALESCE($3,longitude), radius_m=COALESCE($4,radius_m), updated_at=NOW()
        WHERE id=$5 AND parent_user_id=$6 AND student_user_id=$7 AND active=true RETURNING *`,
      [name, lat, lng, radius, id, req.user.id, studentId],
    );
    if (!r.rowCount) return res.status(404).json({ error: "Geofence not found" });
    res.json({ geofence: r.rows[0] });
  });
}

module.exports = { registerParentCompletionRoutes };
