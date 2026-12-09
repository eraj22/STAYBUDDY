function registerEmergencyRoutes({ app, pool, requireAuth, requireRole, isValidInt, ownerHasHostel, wardenHasHostel, createNotification, enqueueOperationalJob, deliveryDedupeKey }) {
  const emergencyTypes = new Set(["medical", "safety", "fire", "accident", "general"]);
  const staffCanManage = async (user, hostelId) => user.role === "owner" ? ownerHasHostel(pool, user.id, hostelId) : wardenHasHostel(pool, user.id, hostelId);

  app.get("/api/emergency-contacts", requireAuth, requireRole("student"), async (req, res) => {
    const result = await pool.query("SELECT * FROM emergency_contacts WHERE student_user_id=$1 AND active=true ORDER BY priority,id", [req.user.id]);
    res.json({ contacts: result.rows });
  });
  app.post("/api/emergency-contacts", requireAuth, requireRole("student"), async (req, res) => {
    const { name, relationship, phone, email, priority } = req.body;
    if (!name || !relationship || (!phone && !email) || (priority != null && (!Number.isInteger(Number(priority)) || Number(priority) < 1))) return res.status(400).json({ error: "name, relationship, a phone or email, and an optional positive priority are required" });
    const result = await pool.query("INSERT INTO emergency_contacts (student_user_id,name,relationship,phone,email,priority) VALUES ($1,$2,$3,$4,$5,$6) RETURNING *", [req.user.id, String(name).trim(), String(relationship).trim(), phone || null, email || null, Number(priority || 1)]);
    res.status(201).json({ contact: result.rows[0] });
  });
  app.delete("/api/emergency-contacts/:id", requireAuth, requireRole("student"), async (req, res) => {
    const result = await pool.query("UPDATE emergency_contacts SET active=false WHERE id=$1 AND student_user_id=$2 AND active=true RETURNING id", [Number(req.params.id), req.user.id]);
    if (!result.rowCount) return res.status(404).json({ error: "Emergency contact not found" }); res.status(204).end();
  });

  app.post("/api/emergencies", requireAuth, requireRole("student"), async (req, res) => {
    const key = String(req.headers["idempotency-key"] || ""); const { alert_type = "general", description, latitude, longitude, location_accuracy_m } = req.body;
    const hasLatitude = latitude != null; const hasLongitude = longitude != null;
    const coordinatesInvalid = hasLatitude !== hasLongitude || (hasLatitude && (!Number.isFinite(Number(latitude)) || Number(latitude) < -90 || Number(latitude) > 90 || !Number.isFinite(Number(longitude)) || Number(longitude) < -180 || Number(longitude) > 180));
    const accuracyInvalid = location_accuracy_m != null && (!Number.isFinite(Number(location_accuracy_m)) || Number(location_accuracy_m) < 0);
    if (!key || !emergencyTypes.has(alert_type) || coordinatesInvalid || accuracyInvalid) return res.status(400).json({ error: "A valid idempotency key, alert type, and complete optional coordinates are required" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const duplicate = await client.query("SELECT * FROM emergency_incidents WHERE idempotency_key=$1", [key]);
      if (duplicate.rowCount) { await client.query("ROLLBACK"); return res.json({ incident: duplicate.rows[0], duplicate: true }); }
      const booking = await client.query("SELECT b.id,b.hostel_id,b.room_id FROM bookings b WHERE b.user_id=$1 AND b.status IN ('pending','confirmed') ORDER BY (b.status='confirmed') DESC, b.created_at DESC LIMIT 1 FOR UPDATE", [req.user.id]);
      if (!booking.rowCount) { await client.query("ROLLBACK"); return res.status(409).json({ error: "An active hostel booking is required for an emergency alert" }); }
      const incident = await client.query(`INSERT INTO emergency_incidents (student_user_id,hostel_id,booking_id,room_id,alert_type,description,latitude,longitude,location_accuracy_m,idempotency_key)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) RETURNING *`, [req.user.id, booking.rows[0].hostel_id, booking.rows[0].id, booking.rows[0].room_id, alert_type, description || null, latitude ?? null, longitude ?? null, location_accuracy_m ?? null, key]);
      const row = incident.rows[0]; await client.query("INSERT INTO emergency_timeline_events (incident_id,event_type,actor_user_id,details) VALUES ($1,'created',$2,$3::jsonb)", [row.id, req.user.id, JSON.stringify({ alert_type })]);
      // Emergency alerts are private to the student's linked parent accounts.
      // Do not fan out to wardens, hostel owners, or other emergency contacts.
      const recipientResult = await client.query(
        "SELECT parent_user_id AS user_id FROM parent_student_links WHERE student_user_id=$1 AND status='active'",
        [req.user.id],
      );
      for (const recipient of recipientResult.rows) {
        await createNotification(client, recipient.user_id, "emergency_alert", "Emergency alert", "Your child sent an emergency alert. Open it to see the reported time and location.", { emergency_incident_id: row.id, hostel_id: row.hostel_id, student_id: req.user.id }, "emergency_alerts");
        await client.query("INSERT INTO emergency_delivery_attempts (incident_id,recipient_user_id,channel,status,attempt_count) VALUES ($1,$2,'in_app','delivered',1)", [row.id, recipient.user_id]);
        const external = await client.query("INSERT INTO emergency_delivery_attempts (incident_id,recipient_user_id,channel,status,next_retry_at) VALUES ($1,$2,'email','queued',NOW()) RETURNING id", [row.id, recipient.user_id]);
        await enqueueOperationalJob(client, "emergency_delivery", deliveryDedupeKey("emergency-email", external.rows[0].id), { delivery_id: external.rows[0].id });
      }
      // UC14: the student's assigned hostel wardens are alerted as well.
      const wardenResult = await client.query("SELECT warden_user_id AS user_id FROM warden_assignments WHERE hostel_id=$1", [row.hostel_id]);
      const studentName = (await client.query("SELECT name FROM users WHERE id=$1", [req.user.id])).rows[0]?.name || "A resident";
      for (const warden of wardenResult.rows) {
        await createNotification(client, warden.user_id, "emergency_alert", `Emergency: ${alert_type}`, `${studentName} sent a ${alert_type} emergency alert. Open Emergencies to respond.`, { emergency_incident_id: row.id, hostel_id: row.hostel_id, student_id: req.user.id }, "emergency_alerts");
        await client.query("INSERT INTO emergency_delivery_attempts (incident_id,recipient_user_id,channel,status,attempt_count) VALUES ($1,$2,'in_app','delivered',1)", [row.id, warden.user_id]);
      }
      await client.query("COMMIT"); res.status(201).json({ incident: row });
    } catch (error) {
      await client.query("ROLLBACK");
      // Two taps sent at the same moment with the same key: return the alert the first one created.
      if (error.code === "23505") {
        const existing = await pool.query("SELECT * FROM emergency_incidents WHERE idempotency_key=$1", [key]);
        if (existing.rowCount) return res.json({ incident: existing.rows[0], duplicate: true });
      }
      res.status(500).json({ error: "Failed to create emergency alert" });
    } finally { client.release(); }
  });

  app.get("/api/emergencies", requireAuth, requireRole("student", "owner", "warden"), async (req, res) => {
    let result;
    if (req.user.role === "student") result = await pool.query("SELECT * FROM emergency_incidents WHERE student_user_id=$1 ORDER BY created_at DESC", [req.user.id]);
    else if (req.user.role === "owner") result = await pool.query("SELECT e.* FROM emergency_incidents e JOIN hostel_owners ho ON ho.hostel_id=e.hostel_id WHERE ho.owner_user_id=$1 ORDER BY e.created_at DESC", [req.user.id]);
    else result = await pool.query("SELECT e.* FROM emergency_incidents e JOIN warden_assignments wa ON wa.hostel_id=e.hostel_id WHERE wa.warden_user_id=$1 ORDER BY e.created_at DESC", [req.user.id]);
    res.json({ incidents: result.rows });
  });

  app.patch("/api/emergencies/:id", requireAuth, requireRole("owner", "warden"), async (req, res) => {
    const incidentId = Number(req.params.id); const status = String(req.body.status || ""); const reason = String(req.body.reason || "").trim();
    if (!isValidInt(incidentId) || !["acknowledged", "escalated", "resolved"].includes(status)) return res.status(400).json({ error: "A valid incident id and staff status are required" });
    const client = await pool.connect(); try { await client.query("BEGIN"); const incident = await client.query("SELECT * FROM emergency_incidents WHERE id=$1 FOR UPDATE", [incidentId]);
      if (!incident.rowCount || !await staffCanManage(req.user, incident.rows[0].hostel_id)) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Emergency incident not found" }); }
      if (["cancelled", "resolved"].includes(incident.rows[0].status)) { await client.query("ROLLBACK"); return res.status(409).json({ error: "Emergency incident is already closed" }); }
      const updated = await client.query(`UPDATE emergency_incidents SET status=$1::varchar, resolved_by_user_id=CASE WHEN $1::varchar='resolved' THEN $2 ELSE resolved_by_user_id END, resolved_at=CASE WHEN $1::varchar='resolved' THEN NOW() ELSE resolved_at END, resolution_reason=CASE WHEN $1::varchar='resolved' THEN $3 ELSE resolution_reason END WHERE id=$4 RETURNING *`, [status, req.user.id, reason || null, incidentId]);
      await client.query("INSERT INTO emergency_timeline_events (incident_id,event_type,actor_user_id,details) VALUES ($1,$2,$3,$4::jsonb)", [incidentId, status, req.user.id, JSON.stringify({ reason: reason || null })]);
      const watchers = await client.query("SELECT $1::int AS user_id UNION SELECT parent_user_id FROM parent_student_links WHERE student_user_id=$1 AND status='active'", [incident.rows[0].student_user_id]);
      for (const watcher of watchers.rows) await createNotification(client, watcher.user_id, "emergency_status", `Emergency ${status}`, `Hostel staff marked the emergency as ${status}.${reason ? " " + reason : ""}`, { emergency_incident_id: incidentId, status }, "emergency_alerts");
      await client.query("COMMIT"); res.json({ incident: updated.rows[0] });
    } catch (error) { await client.query("ROLLBACK"); res.status(500).json({ error: "Failed to update emergency incident", ...(process.env.RUN_DB_TESTS === "1" ? { detail: error.message } : {}) }); } finally { client.release(); }
  });

  app.post("/api/emergencies/:id/cancel", requireAuth, requireRole("student"), async (req, res) => {
    const reason = String(req.body.reason || "").trim(); const incidentId = Number(req.params.id); if (!reason) return res.status(400).json({ error: "Cancellation reason is required" });
    const client = await pool.connect(); try { await client.query("BEGIN"); const incident = await client.query("SELECT * FROM emergency_incidents WHERE id=$1 AND student_user_id=$2 FOR UPDATE", [incidentId, req.user.id]);
      if (!incident.rowCount) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Emergency incident not found" }); } if (!["active", "acknowledged"].includes(incident.rows[0].status)) { await client.query("ROLLBACK"); return res.status(409).json({ error: "Only an open emergency can be cancelled" }); }
      const updated = await client.query("UPDATE emergency_incidents SET status='cancelled',cancelled_by_user_id=$1,cancelled_at=NOW(),cancellation_reason=$2 WHERE id=$3 RETURNING *", [req.user.id, reason, incidentId]); await client.query("INSERT INTO emergency_timeline_events (incident_id,event_type,actor_user_id,details) VALUES ($1,'cancelled',$2,$3::jsonb)", [incidentId, req.user.id, JSON.stringify({ reason })]); await client.query("COMMIT"); res.json({ incident: updated.rows[0] });
    } catch (error) { await client.query("ROLLBACK"); res.status(500).json({ error: "Failed to cancel emergency incident" }); } finally { client.release(); }
  });

  app.get("/api/parent/children/:studentId/emergencies", requireAuth, requireRole("parent"), async (req, res) => {
    const studentId = Number(req.params.studentId);
    const link = await pool.query("SELECT 1 FROM parent_student_links WHERE parent_user_id=$1 AND student_user_id=$2 AND status='active'", [req.user.id, studentId]);
    if (!isValidInt(studentId) || !link.rowCount) return res.status(404).json({ error: "Linked resident not found" });
    const incidents = await pool.query(`
      SELECT e.*, s.name AS student_name, h.name AS hostel_name, r.room_number,
        COALESCE((
          SELECT json_agg(json_build_object(
            'event_type', t.event_type,
            'created_at', t.created_at,
            'actor_name', actor.name,
            'details', t.details
          ) ORDER BY t.created_at ASC)
          FROM emergency_timeline_events t
          LEFT JOIN users actor ON actor.id=t.actor_user_id
          WHERE t.incident_id=e.id
        ), '[]'::json) AS timeline,
        (
          SELECT json_build_object(
            'channel', d.channel,
            'status', d.status,
            'updated_at', d.updated_at
          )
          FROM emergency_delivery_attempts d
          WHERE d.incident_id=e.id AND d.recipient_user_id=$2
          ORDER BY CASE d.channel WHEN 'push' THEN 1 WHEN 'in_app' THEN 2 ELSE 3 END, d.updated_at DESC
          LIMIT 1
        ) AS parent_delivery
      FROM emergency_incidents e
      JOIN users s ON s.id=e.student_user_id
      JOIN hostels h ON h.id=e.hostel_id
      LEFT JOIN rooms r ON r.id=e.room_id
      WHERE e.student_user_id=$1
      ORDER BY e.created_at DESC`, [studentId, req.user.id]);
    res.json({ incidents: incidents.rows });
  });
}

module.exports = { registerEmergencyRoutes };
