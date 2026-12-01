// Admin portal (use case A-1): dashboard metrics, application overview,
// heuristic AI approval score and internal review notes.

const PENDING_STATUSES = ["submitted", "more_information_requested", "inspection_scheduled", "provisional", "conditionally_approved"];

function computeApprovalScore({ hostel, documents, checklist, owner, informationRequests }) {
  const factors = [];
  const add = (label, points, max, detail) => factors.push({ label, points: Math.round(points), max, detail });

  const activeDocs = documents.filter((d) => !d.deleted_at);
  const accepted = activeDocs.filter((d) => d.verification_status === "accepted").length;
  const rejected = activeDocs.filter((d) => d.verification_status === "rejected").length;
  add("Documents uploaded", Math.min(activeDocs.length, 3) / 3 * 20, 20, `${activeDocs.length} document(s) on file`);
  add("Documents accepted", activeDocs.length ? (accepted / activeDocs.length) * 15 - rejected * 5 : 0, 15, `${accepted} accepted, ${rejected} rejected`);

  const required = checklist.filter((c) => c.required);
  const passed = required.filter((c) => c.status === "passed" || c.status === "waived").length;
  const failed = required.filter((c) => c.status === "failed").length;
  add("Compliance checklist", required.length ? (passed / required.length) * 30 - failed * 6 : 0, 30, `${passed}/${required.length} passed or waived, ${failed} failed`);

  let completeness = 0;
  const missing = [];
  const media = Array.isArray(hostel?.media) ? hostel.media : [];
  if (hostel?.latitude != null && hostel?.longitude != null) completeness += 4; else missing.push("map location");
  if (media.length >= 3) completeness += 5; else missing.push("3+ photos");
  if (hostel?.description && String(hostel.description).length > 40) completeness += 3; else missing.push("description");
  if (hostel?.contact_phone || owner?.phone) completeness += 3; else missing.push("contact phone");
  if (Array.isArray(hostel?.amenities) && hostel.amenities.length) completeness += 3; else missing.push("amenities");
  if (Number(hostel?.total_capacity) > 0) completeness += 2; else missing.push("capacity");
  add("Listing completeness", completeness, 20, missing.length ? `Missing: ${missing.join(", ")}` : "All key details present");

  const openRequests = informationRequests.filter((r) => r.status === "open").length;
  add("Responsiveness", openRequests ? 5 - openRequests * 2 : 10, 10, openRequests ? `${openRequests} open information request(s)` : "No outstanding requests");
  add("Owner account", owner?.account_status === "active" ? 5 : 0, 5, owner?.account_status || "unknown");

  const max = factors.reduce((sum, f) => sum + f.max, 0);
  const total = Math.max(0, Math.min(100, Math.round((factors.reduce((sum, f) => sum + Math.max(0, f.points), 0) / max) * 100)));
  const recommendation = total >= 80 ? "approve" : total >= 60 ? "approve_with_conditions" : total >= 40 ? "request_more_information" : "reject_or_inspect";
  return { score: total, recommendation, factors, model: "staybuddy-heuristic-v1" };
}

function registerAdminPortalRoutes({ app, pool, requireAuth, requireRole, isValidInt }) {
  const admin = [requireAuth, requireRole("admin")];

  app.get("/api/admin/dashboard", ...admin, async (_req, res) => {
    try {
      const q = (sql, params = []) => pool.query(sql, params).then((r) => Number(r.rows[0]?.count || 0)).catch(() => 0);
      const [pending, openComplaints, openEmergencies, newUsers, newBookings, activeHostels, escalations, reports, totalUsers] = await Promise.all([
        q("SELECT COUNT(*) FROM hostel_registration_applications WHERE status = ANY($1::varchar[])", [PENDING_STATUSES]),
        q("SELECT COUNT(*) FROM complaints WHERE status IN ('open','in_progress')"),
        q("SELECT COUNT(*) FROM emergency_incidents WHERE status IN ('active','acknowledged','escalated')"),
        q("SELECT COUNT(*) FROM users WHERE created_at >= NOW() - INTERVAL '24 hours'"),
        q("SELECT COUNT(*) FROM bookings WHERE created_at >= NOW() - INTERVAL '24 hours'"),
        q("SELECT COUNT(*) FROM hostels WHERE publication_status='published'"),
        q("SELECT COUNT(*) FROM chatbot_support_escalations WHERE status IN ('open','in_progress')"),
        q("SELECT COUNT(*) FROM conversation_message_reports WHERE status='open'"),
        q("SELECT COUNT(*) FROM users"),
      ]);
      const recent = await pool.query(
        `SELECT a.id, a.status, a.submitted_at, a.created_at, h.name AS hostel_name, h.city, u.name AS owner_name
           FROM hostel_registration_applications a
           JOIN users u ON u.id=a.owner_user_id
           LEFT JOIN hostels h ON h.id=a.hostel_id
          WHERE a.status = ANY($1::varchar[])
          ORDER BY COALESCE(a.submitted_at, a.created_at) ASC LIMIT 5`,
        [PENDING_STATUSES],
      );
      const roles = await pool.query("SELECT role, COUNT(*)::int AS count FROM users GROUP BY role ORDER BY role");
      res.json({
        metrics: {
          pending_registrations: pending,
          open_complaints: openComplaints,
          open_emergencies: openEmergencies,
          new_users_24h: newUsers,
          new_bookings_24h: newBookings,
          active_hostels: activeHostels,
          open_chat_escalations: escalations,
          open_message_reports: reports,
          total_users: totalUsers,
        },
        users_by_role: roles.rows,
        oldest_pending: recent.rows,
      });
    } catch (error) {
      console.error("ADMIN DASHBOARD FAILED:", error.message);
      res.status(500).json({ error: "Failed to load admin dashboard" });
    }
  });

  // List with joined details, used by the pending registrations screen.
  app.get("/api/admin/registrations", ...admin, async (req, res) => {
    try {
      const status = req.query.status ? String(req.query.status) : null;
      const pendingOnly = String(req.query.pending || "") === "true";
      const sort = String(req.query.sort || "oldest");
      const order = sort === "newest" ? "DESC" : "ASC";
      const result = await pool.query(
        `SELECT a.*, u.name AS owner_name, u.email AS owner_email, u.phone AS owner_phone,
                h.name AS hostel_name, h.city, h.area, h.total_capacity, h.media, h.publication_status,
                (SELECT COUNT(*)::int FROM hostel_registration_documents d WHERE d.application_id=a.id AND d.deleted_at IS NULL) AS document_count,
                (SELECT COUNT(*)::int FROM hostel_verification_checklist_items c WHERE c.application_id=a.id AND c.status IN ('passed','waived')) AS checklist_done,
                (SELECT COUNT(*)::int FROM hostel_verification_checklist_items c WHERE c.application_id=a.id) AS checklist_total
           FROM hostel_registration_applications a
           JOIN users u ON u.id=a.owner_user_id
           LEFT JOIN hostels h ON h.id=a.hostel_id
          WHERE ($1::varchar IS NULL OR a.status=$1)
            AND (NOT $2::boolean OR a.status = ANY($3::varchar[]))
          ORDER BY COALESCE(a.submitted_at, a.created_at) ${order}, a.id ${order}`,
        [status, pendingOnly, PENDING_STATUSES],
      );
      res.json({ applications: result.rows });
    } catch (error) {
      res.status(500).json({ error: "Failed to load registrations" });
    }
  });

  async function loadOverview(id) {
    const a = await pool.query("SELECT * FROM hostel_registration_applications WHERE id=$1", [id]);
    if (!a.rowCount) return null;
    const application = a.rows[0];
    const [owner, hostel, rooms, documents, checklist, requests, conditions, inspections, events] = await Promise.all([
      pool.query("SELECT id, name, email, phone, role, account_status, created_at FROM users WHERE id=$1", [application.owner_user_id]),
      application.hostel_id ? pool.query("SELECT * FROM hostels WHERE id=$1", [application.hostel_id]) : Promise.resolve({ rows: [] }),
      application.hostel_id ? pool.query("SELECT COUNT(*)::int AS rooms, COALESCE(SUM(capacity),0)::int AS beds, MIN(monthly_rent) AS min_rent, MAX(monthly_rent) AS max_rent FROM rooms WHERE hostel_id=$1", [application.hostel_id]) : Promise.resolve({ rows: [{}] }),
      pool.query("SELECT id, application_id, document_type, verification_status, review_note, original_filename, content_type, byte_size, created_at, reviewed_at, deleted_at FROM hostel_registration_documents WHERE application_id=$1 AND deleted_at IS NULL ORDER BY created_at", [id]),
      pool.query("SELECT * FROM hostel_verification_checklist_items WHERE application_id=$1 ORDER BY id", [id]),
      pool.query("SELECT * FROM hostel_verification_information_requests WHERE application_id=$1 ORDER BY requested_at DESC", [id]),
      pool.query("SELECT * FROM hostel_approval_conditions WHERE application_id=$1 ORDER BY due_at", [id]),
      pool.query("SELECT * FROM hostel_inspections WHERE application_id=$1 ORDER BY scheduled_for", [id]),
      pool.query("SELECT e.*, u.name AS actor_name FROM hostel_verification_events e LEFT JOIN users u ON u.id=e.actor_user_id WHERE e.application_id=$1 ORDER BY e.created_at DESC, e.id DESC", [id]),
    ]);
    // Rent per room type (e.g. "1 Seater: 25000"), for the admin's review.
    const roomRents = application.hostel_id
      ? (await pool.query("SELECT room_type, MIN(monthly_rent) AS min_rent, MAX(monthly_rent) AS max_rent, COUNT(*)::int AS rooms FROM rooms WHERE hostel_id=$1 GROUP BY room_type ORDER BY MIN(capacity), room_type", [application.hostel_id])).rows
      : [];
    return {
      application,
      owner: owner.rows[0] || null,
      hostel: hostel.rows[0] || null,
      room_summary: { ...(rooms.rows[0] || {}), by_type: roomRents },
      documents: documents.rows,
      checklist: checklist.rows,
      information_requests: requests.rows,
      conditions: conditions.rows,
      inspections: inspections.rows,
      events: events.rows.filter((e) => e.event_type !== "internal_note"),
      notes: events.rows.filter((e) => e.event_type === "internal_note"),
    };
  }

  app.get("/api/admin/registrations/:id", ...admin, async (req, res) => {
    const id = Number(req.params.id);
    if (!isValidInt(id)) return res.status(400).json({ error: "Invalid application id" });
    try {
      const overview = await loadOverview(id);
      if (!overview) return res.status(404).json({ error: "Application not found" });
      overview.ai_score = computeApprovalScore({ ...overview, informationRequests: overview.information_requests });
      res.json(overview);
    } catch (error) {
      console.error("ADMIN REGISTRATION OVERVIEW FAILED:", error.message);
      res.status(500).json({ error: "Failed to load application" });
    }
  });

  app.get("/api/admin/verification-applications/:id/ai-score", ...admin, async (req, res) => {
    const id = Number(req.params.id);
    if (!isValidInt(id)) return res.status(400).json({ error: "Invalid application id" });
    const overview = await loadOverview(id);
    if (!overview) return res.status(404).json({ error: "Application not found" });
    res.json(computeApprovalScore({ ...overview, informationRequests: overview.information_requests }));
  });

  // Owner view of their registrations (A-1, owner side): status, reasons,
  // open information requests, conditions and inspections.
  app.get("/api/owner/verification-overview", requireAuth, requireRole("owner"), async (req, res) => {
    try {
      const apps = await pool.query(
        `SELECT a.*, h.name AS hostel_name, h.city, h.area, h.media, h.publication_status,
                (SELECT e.details->>'reason' FROM hostel_verification_events e WHERE e.application_id=a.id AND e.event_type LIKE 'decision_%' ORDER BY e.created_at DESC LIMIT 1) AS decision_reason,
                (SELECT COUNT(*)::int FROM hostel_verification_information_requests r WHERE r.application_id=a.id AND r.status='open') AS open_requests,
                (SELECT COUNT(*)::int FROM hostel_approval_conditions c WHERE c.application_id=a.id AND c.status IN ('open','overdue')) AS open_conditions,
                (SELECT MIN(i.scheduled_for) FROM hostel_inspections i WHERE i.application_id=a.id AND i.completed_at IS NULL) AS next_inspection,
                (SELECT COUNT(*)::int FROM hostel_registration_documents d WHERE d.application_id=a.id AND d.deleted_at IS NULL) AS document_count
           FROM hostel_registration_applications a LEFT JOIN hostels h ON h.id=a.hostel_id
          WHERE a.owner_user_id=$1 ORDER BY a.created_at DESC`,
        [req.user.id],
      );
      res.json({ applications: apps.rows });
    } catch (error) {
      res.status(500).json({ error: "Failed to load verification status" });
    }
  });

  app.get("/api/owner/verification-applications/:id/overview", requireAuth, requireRole("owner"), async (req, res) => {
    const id = Number(req.params.id);
    if (!isValidInt(id)) return res.status(400).json({ error: "Invalid application id" });
    const own = await pool.query("SELECT 1 FROM hostel_registration_applications WHERE id=$1 AND owner_user_id=$2", [id, req.user.id]);
    if (!own.rowCount) return res.status(404).json({ error: "Application not found" });
    const overview = await loadOverview(id);
    // Owners never see internal admin notes.
    delete overview.notes;
    overview.events = overview.events.map((e) => ({ id: e.id, event_type: e.event_type, created_at: e.created_at, details: e.event_type.startsWith("decision_") ? { reason: e.details?.reason || null } : {} }));
    const evidence = await pool.query(
      "SELECT e.* FROM hostel_approval_condition_evidence e JOIN hostel_approval_conditions c ON c.id=e.condition_id WHERE c.application_id=$1 ORDER BY e.created_at",
      [id],
    );
    overview.condition_evidence = evidence.rows;
    res.json(overview);
  });

  app.post("/api/admin/verification-applications/:id/notes", ...admin, async (req, res) => {
    const id = Number(req.params.id);
    const note = String(req.body?.note || "").trim();
    if (!isValidInt(id) || !note || note.length > 4000) return res.status(400).json({ error: "A note (max 4000 chars) is required" });
    const exists = await pool.query("SELECT 1 FROM hostel_registration_applications WHERE id=$1", [id]);
    if (!exists.rowCount) return res.status(404).json({ error: "Application not found" });
    const r = await pool.query(
      "INSERT INTO hostel_verification_events (application_id,event_type,actor_user_id,details) VALUES ($1,'internal_note',$2,$3::jsonb) RETURNING *",
      [id, req.user.id, JSON.stringify({ note })],
    );
    res.status(201).json({ note: r.rows[0] });
  });
}

module.exports = { registerAdminPortalRoutes, computeApprovalScore };
