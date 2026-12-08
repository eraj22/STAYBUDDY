// Student use-case completion (UC2, UC5, UC9, UC12, UC14):
// profile-based match scores and recommendations, similar hostels, popular
// universities and university-addition requests, a unified complaint thread
// with comments and student escalation, and emergency timelines.

const crypto = require("node:crypto");

const KEY_AMENITIES = ["wifi", "security", "laundry", "generator", "mess", "study room", "cctv", "air conditioning"];

function norm(value) {
  return String(value || "").trim().toLowerCase();
}

function distanceKm(lat1, lng1, lat2, lng2) {
  if ([lat1, lng1, lat2, lng2].some((v) => v == null || !Number.isFinite(Number(v)))) return null;
  const rad = (d) => (Number(d) * Math.PI) / 180;
  const dLat = rad(lat2 - lat1), dLng = rad(lng2 - lng1);
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(dLng / 2) ** 2;
  return 6371 * 2 * Math.atan2(Math.sqrt(h), Math.sqrt(1 - h));
}

function minPrice(h) {
  const prices = [h.single_room_price, h.double_room_price, h.dorm_room_price, h.min_room_rent].map(Number).filter((p) => Number.isFinite(p) && p > 0);
  return prices.length ? Math.min(...prices) : null;
}

// Transparent, deterministic match score (0-100) with a factor breakdown so
// students can see "Why recommended?". Works without the Python ML service.
function scoreHostel(h, profile = {}, origin = {}) {
  const factors = [];
  const add = (key, label, points, max, detail) => factors.push({ key, label, points: Math.max(0, Math.round(points)), max, detail });

  const price = minPrice(h);
  const budget = Number(profile.budget_max) || null;
  if (price == null) add("budget", "Budget fit", 15, 30, "Price not listed");
  else if (!budget) add("budget", "Budget fit", 20, 30, `From PKR ${price.toLocaleString()} (no budget set in profile)`);
  else if (price <= budget) add("budget", "Budget fit", 30, 30, `PKR ${price.toLocaleString()} is within your PKR ${budget.toLocaleString()} budget`);
  else {
    const over = (price - budget) / budget;
    add("budget", "Budget fit", 30 * Math.max(0, 1 - over * 2), 30, `PKR ${Math.round(price - budget).toLocaleString()} over your budget`);
  }

  const uni = norm(profile.university);
  const dist = distanceKm(origin.latitude, origin.longitude, h.latitude, h.longitude);
  const maxDist = Number(profile.max_distance_km) || 8;
  if (dist != null) {
    add("location", "Location", dist <= maxDist ? 20 - (dist / maxDist) * 6 : Math.max(0, 14 - (dist - maxDist) * 2), 20, `${dist.toFixed(1)} km from your search location`);
  } else if (uni && norm(h.university) && (norm(h.university).includes(uni) || uni.includes(norm(h.university)))) {
    add("location", "Location", 20, 20, `Near ${h.university}, your university`);
  } else if (h.distance_from_fast_km != null) {
    const d = Number(h.distance_from_fast_km);
    add("location", "Location", Math.max(4, 20 - d * 2), 20, `${d.toFixed(1)} km from campus`);
  } else {
    add("location", "Location", 10, 20, h.university ? `Serves ${h.university}` : "Distance unknown");
  }

  const rating = h.average_rating == null ? null : Number(h.average_rating);
  const reviews = Number(h.review_count) || 0;
  add("rating", "Ratings & reviews", rating ? (rating / 5) * 20 : 12, 20, rating ? `${rating.toFixed(1)}★ from ${reviews} review(s)` : "No reviews yet");

  const amenities = Array.isArray(h.amenities) ? h.amenities.map(norm) : [];
  const matched = KEY_AMENITIES.filter((a) => amenities.some((x) => x.includes(a) || a.includes(x)));
  add("amenities", "Amenities", Math.min(15, matched.length * 3.75), 15, matched.length ? `Has ${matched.join(", ")}` : "Few listed amenities");

  const food = norm(profile.food_preference);
  if (h.meal_included) add("food", "Meals", 10, 10, `Meals included${h.food_type ? ` (${h.food_type})` : ""}${food ? `; you prefer ${food}` : ""}`);
  else add("food", "Meals", 4, 10, "Meals not included");

  add("availability", "Availability", Number(h.available_capacity) > 0 ? 5 : 0, 5, `${Number(h.available_capacity) || 0} bed(s) available`);

  let total = factors.reduce((s, f) => s + f.points, 0);
  const warnings = [];
  const gender = norm(profile.gender);
  const type = norm(h.hostel_type);
  if ((gender === "female" && type.includes("boys")) || (gender === "male" && type.includes("girls"))) {
    total = Math.round(total * 0.3);
    warnings.push(`This is a ${h.hostel_type} hostel`);
  }
  const top = [...factors].sort((a, b) => b.points / b.max - a.points / a.max).slice(0, 2).map((f) => f.detail);
  return {
    hostel_id: Number(h.id),
    match_percent: Math.max(0, Math.min(100, Math.round(total))),
    factors,
    warnings,
    summary: top.join(" • "),
    model: "staybuddy-profile-match-v1",
  };
}

const HOSTEL_SELECT = `SELECT h.id,h.name,h.address,h.city,h.area,h.university,h.hostel_type,h.latitude,h.longitude,h.verified,
  h.single_room_price,h.double_room_price,h.dorm_room_price,h.meal_included,h.food_type,h.food_rating,h.amenities,h.media,
  h.available_capacity,h.total_capacity,h.distance_from_fast_km,h.description,h.room_types_available,
  (SELECT MIN(r.monthly_rent) FROM rooms r WHERE r.hostel_id=h.id AND r.available_capacity>0) AS min_room_rent,
  (SELECT ROUND(AVG(rv.overall_rating)::numeric,2) FROM reviews rv WHERE rv.hostel_id=h.id) AS average_rating,
  (SELECT COUNT(*)::int FROM reviews rv WHERE rv.hostel_id=h.id) AS review_count
  FROM hostels h`;

function registerStudentCompletionRoutes({ app, pool, requireAuth, requireRole, isValidInt, createNotification }) {
  const ready = pool.query(`
    CREATE TABLE IF NOT EXISTS university_addition_requests (
      id BIGSERIAL PRIMARY KEY,
      student_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
      university_name VARCHAR(200) NOT NULL,
      city VARCHAR(100),
      note TEXT,
      status VARCHAR(20) NOT NULL DEFAULT 'open' CHECK (status IN ('open','added','declined')),
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )`).catch((error) => console.error("university_addition_requests setup failed:", error.message));

  async function profileFor(userId) {
    const r = await pool.query("SELECT university,budget_max,max_distance_km,food_preference,gender FROM student_profiles WHERE user_id=$1", [userId]);
    return r.rows[0] || {};
  }

  function origin(source) {
    const lat = source?.latitude == null ? null : Number(source.latitude);
    const lng = source?.longitude == null ? null : Number(source.longitude);
    return Number.isFinite(lat) && Number.isFinite(lng) ? { latitude: lat, longitude: lng } : {};
  }

  // ---- UC5: match scores & recommendations --------------------------------
  app.post("/api/student/match-scores", requireAuth, requireRole("student"), async (req, res) => {
    try {
      const ids = (Array.isArray(req.body?.hostel_ids) ? req.body.hostel_ids : []).map(Number).filter((id) => isValidInt(id)).slice(0, 100);
      const [profile, rows] = await Promise.all([
        profileFor(req.user.id),
        pool.query(`${HOSTEL_SELECT} WHERE ${ids.length ? "h.id = ANY($1::int[])" : "h.publication_status='published'"}`, ids.length ? [ids] : []),
      ]);
      const o = origin(req.body);
      res.json({ profile_complete: Boolean(profile.budget_max || profile.university), scores: rows.rows.map((h) => scoreHostel(h, profile, o)) });
    } catch (error) {
      console.error("MATCH SCORES FAILED:", error.message);
      res.status(500).json({ error: "Failed to compute match scores" });
    }
  });

  app.get("/api/student/recommendations", requireAuth, requireRole("student"), async (req, res) => {
    try {
      const topK = Math.min(Math.max(Number(req.query.top_k) || 5, 1), 20);
      const [profile, rows] = await Promise.all([
        profileFor(req.user.id),
        pool.query(`${HOSTEL_SELECT} WHERE h.publication_status='published' AND h.available_capacity>0`),
      ]);
      const o = origin(req.query);
      const recommendations = rows.rows
        .map((h) => ({ ...h, match: scoreHostel(h, profile, o) }))
        .sort((a, b) => b.match.match_percent - a.match.match_percent)
        .slice(0, topK)
        .map((h, i) => ({ rank: i + 1, ...h, match_percent: h.match.match_percent }));
      res.json({ model: "staybuddy-profile-match-v1", count: recommendations.length, recommendations });
    } catch (error) {
      res.status(500).json({ error: "Failed to load recommendations" });
    }
  });

  // ---- UC9: similar hostels -------------------------------------------------
  app.get("/api/hostels/:id/similar", requireAuth, async (req, res) => {
    const id = Number(req.params.id);
    if (!isValidInt(id)) return res.status(400).json({ error: "Invalid hostel id" });
    try {
      const base = await pool.query(`${HOSTEL_SELECT} WHERE h.id=$1`, [id]);
      if (!base.rowCount) return res.status(404).json({ error: "Hostel not found" });
      const b = base.rows[0];
      const others = await pool.query(`${HOSTEL_SELECT} WHERE h.id<>$1 AND h.publication_status='published' AND h.city ILIKE $2`, [id, b.city]);
      const bp = minPrice(b);
      const ranked = others.rows
        .map((h) => {
          const p = minPrice(h);
          let s = 0;
          if (norm(h.hostel_type) === norm(b.hostel_type)) s += 3;
          if (norm(h.university) && norm(h.university) === norm(b.university)) s += 2;
          if (bp && p) s += Math.max(0, 3 - (Math.abs(p - bp) / bp) * 6);
          const d = distanceKm(b.latitude, b.longitude, h.latitude, h.longitude);
          if (d != null) s += Math.max(0, 2 - d / 3);
          return { ...h, similarity: Number(s.toFixed(2)), distance_km: d == null ? null : Number(d.toFixed(2)) };
        })
        .sort((x, y) => y.similarity - x.similarity)
        .slice(0, 6);
      res.json({ hostels: ranked });
    } catch (error) {
      res.status(500).json({ error: "Failed to load similar hostels" });
    }
  });

  // ---- UC2: popular universities and requests --------------------------------
  app.get("/api/universities/popular", async (_req, res) => {
    try {
      const r = await pool.query(`SELECT h.university, MIN(h.city) AS city, COUNT(*)::int AS hostel_count,
          AVG(h.latitude)::float AS latitude, AVG(h.longitude)::float AS longitude
        FROM hostels h WHERE h.verified=true AND h.publication_status='published' AND COALESCE(h.university,'')<>''
        GROUP BY h.university ORDER BY COUNT(*) DESC, h.university LIMIT 12`);
      res.json({ universities: r.rows });
    } catch (error) {
      res.status(500).json({ error: "Failed to load universities" });
    }
  });

  app.post("/api/student/university-requests", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const name = String(req.body?.university_name || "").trim();
    const city = String(req.body?.city || "").trim() || null;
    const note = String(req.body?.note || "").trim() || null;
    if (!name || name.length > 200 || (note && note.length > 1000)) return res.status(400).json({ error: "university_name (max 200 chars) is required" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const r = await client.query("INSERT INTO university_addition_requests (student_user_id,university_name,city,note) VALUES ($1,$2,$3,$4) RETURNING *", [req.user.id, name, city, note]);
      await client.query("COMMIT");
      res.status(201).json({ request: r.rows[0] });
    } catch (error) {
      await client.query("ROLLBACK");
      res.status(500).json({ error: "Failed to submit request" });
    } finally {
      client.release();
    }
  });

  app.get("/api/student/university-requests", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const r = await pool.query("SELECT * FROM university_addition_requests WHERE student_user_id=$1 ORDER BY created_at DESC", [req.user.id]);
    res.json({ requests: r.rows });
  });

  // ---- UC12 / W-1: complaint thread ------------------------------------------
  async function complaintAccess(user, id) {
    if (!isValidInt(id)) return null;
    const r = await pool.query(
      `SELECT c.*, h.name AS hostel_name, s.name AS student_name, rm.room_number
         FROM complaints c JOIN hostels h ON h.id=c.hostel_id JOIN users s ON s.id=c.user_id LEFT JOIN rooms rm ON rm.id=c.room_id
        WHERE c.id=$1 AND (
          c.user_id=$2
          OR ($3='warden' AND EXISTS (SELECT 1 FROM warden_assignments wa WHERE wa.hostel_id=c.hostel_id AND wa.warden_user_id=$2))
          OR ($3='owner' AND EXISTS (SELECT 1 FROM hostel_owners ho WHERE ho.hostel_id=c.hostel_id AND ho.owner_user_id=$2))
          OR ($3='parent' AND EXISTS (SELECT 1 FROM parent_student_links pl WHERE pl.parent_user_id=$2 AND pl.student_user_id=c.user_id AND pl.status='active')))`,
      [id, user.id, user.role],
    );
    return r.rows[0] || null;
  }

  app.get("/api/complaints/:id/thread", requireAuth, async (req, res) => {
    try {
      const complaint = await complaintAccess(req.user, Number(req.params.id));
      if (!complaint) return res.status(404).json({ error: "Complaint not found" });
      const id = complaint.id;
      const [history, comments, activity, resolution, evidence, feedback, related, investigations, escalation] = await Promise.all([
        pool.query("SELECT h.*, u.name AS actor_name, u.role AS actor_role FROM complaint_status_history h LEFT JOIN users u ON u.id=h.changed_by_user_id WHERE h.complaint_id=$1", [id]),
        pool.query("SELECT c.*, u.name AS actor_name, u.role AS actor_role FROM chatbot_complaint_comments c JOIN users u ON u.id=c.user_id WHERE c.complaint_id=$1", [id]),
        pool.query("SELECT e.*, u.name AS actor_name, u.role AS actor_role FROM complaint_activity_events e LEFT JOIN users u ON u.id=e.actor_user_id WHERE e.complaint_id=$1", [id]),
        pool.query("SELECT r.*, u.name AS actor_name FROM complaint_resolution_records r LEFT JOIN users u ON u.id=r.resolver_user_id WHERE r.complaint_id=$1", [id]),
        pool.query("SELECT id,original_filename,content_type,byte_size,uploaded_by_user_id,created_at FROM complaint_evidence WHERE complaint_id=$1 AND deleted_at IS NULL ORDER BY created_at", [id]),
        pool.query("SELECT * FROM complaint_resolution_feedback WHERE complaint_id=$1", [id]),
        pool.query(`SELECT l.*, s.description AS source_description, s.status AS source_status, p.description AS primary_description, p.status AS primary_status
                      FROM complaint_related_links l JOIN complaints s ON s.id=l.source_complaint_id JOIN complaints p ON p.id=l.primary_complaint_id
                     WHERE l.source_complaint_id=$1 OR l.primary_complaint_id=$1`, [id]),
        pool.query("SELECT i.*, u.name AS actor_name FROM complaint_investigations i LEFT JOIN users u ON u.id=i.created_by_user_id WHERE i.complaint_id=$1", [id]),
        pool.query("SELECT * FROM complaint_owner_escalations WHERE complaint_id=$1", [id]),
      ]);
      const staffView = req.user.role !== "student" && req.user.role !== "parent";
      const anonymous = complaint.is_anonymous && staffView;
      const actor = (row) => (anonymous && Number(row.changed_by_user_id ?? row.user_id ?? row.actor_user_id) === Number(complaint.user_id) ? "Anonymous resident" : row.actor_name);
      const timeline = [
        { type: "created", at: complaint.created_at, actor_name: anonymous ? "Anonymous resident" : complaint.student_name, actor_role: "student", text: complaint.description, details: { category: complaint.category, severity: complaint.severity } },
        ...history.rows.map((h) => ({ type: "status", at: h.changed_at, actor_name: actor(h), actor_role: h.actor_role, text: `Status changed ${h.previous_status ? `from ${h.previous_status} ` : ""}to ${h.next_status}`, details: { previous: h.previous_status, next: h.next_status } })),
        ...comments.rows.map((c) => ({ type: "comment", id: c.id, at: c.created_at, actor_name: actor(c), actor_role: c.actor_role, text: c.content })),
        ...activity.rows
          .filter((e) => !["evidence_uploaded"].includes(e.event_type))
          .map((e) => ({ type: e.event_type, at: e.created_at, actor_name: actor(e), actor_role: e.actor_role, text: e.details?.message || e.details?.reason || null, details: e.details })),
        ...resolution.rows.map((r) => ({ type: "resolution", at: r.created_at, actor_name: r.actor_name, actor_role: "warden", text: r.safe_resolution_summary, details: { actions_taken: r.actions_taken, prevention: r.prevention_follow_up_notes } })),
        ...investigations.rows.map((i) => ({ type: "investigation", at: i.created_at, actor_name: i.actor_name, actor_role: "warden", text: i.findings, details: { root_cause: i.root_cause, immediate_actions: i.immediate_actions, preventive_measures: i.preventive_measures } })),
      ].sort((a, b) => new Date(a.at) - new Date(b.at));
      const due = complaint.resolution_due_at ? new Date(complaint.resolution_due_at) : null;
      res.json({
        complaint: { ...complaint, student_name: anonymous ? "Anonymous resident" : complaint.student_name },
        timeline,
        evidence: evidence.rows,
        feedback: feedback.rows[0] || null,
        related_links: related.rows,
        escalation: escalation.rows[0] || null,
        can_reopen: complaint.status === "resolved" && Number(complaint.reopen_count) < 1 && due != null && due > new Date(),
        reopen_deadline: due,
      });
    } catch (error) {
      console.error("COMPLAINT THREAD FAILED:", error.message);
      res.status(500).json({ error: "Failed to load complaint thread" });
    }
  });

  app.post("/api/complaints/:id/comments", requireAuth, requireRole("student", "warden", "owner"), async (req, res) => {
    const message = String(req.body?.message || "").trim();
    const kind = String(req.body?.kind || "comment");
    if (!message || message.length > 2000 || !["comment", "clarification_request"].includes(kind)) return res.status(400).json({ error: "A message up to 2000 characters is required" });
    if (kind === "clarification_request" && req.user.role === "student") return res.status(403).json({ error: "Only staff can request clarification" });
    const complaint = await complaintAccess(req.user, Number(req.params.id));
    if (!complaint || (req.user.role === "student" && Number(complaint.user_id) !== Number(req.user.id))) return res.status(404).json({ error: "Complaint not found" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const comment = await client.query("INSERT INTO chatbot_complaint_comments (complaint_id,user_id,content) VALUES ($1,$2,$3) RETURNING *", [complaint.id, req.user.id, message]);
      if (kind === "clarification_request") {
        await client.query("INSERT INTO complaint_activity_events (complaint_id,event_type,actor_user_id,details) VALUES ($1,'clarification_requested',$2,$3::jsonb)", [complaint.id, req.user.id, JSON.stringify({ message, comment_id: comment.rows[0].id })]);
      }
      if (req.user.role === "student") {
        const staff = await client.query("SELECT warden_user_id AS user_id FROM warden_assignments WHERE hostel_id=$1", [complaint.hostel_id]);
        for (const s of staff.rows) await createNotification(client, s.user_id, "complaint_comment", "New complaint update", `A resident added an update to complaint #${complaint.id}.`, { complaint_id: complaint.id }, "complaint_updates");
      } else {
        await createNotification(client, complaint.user_id, kind === "clarification_request" ? "complaint_clarification" : "complaint_reply",
          kind === "clarification_request" ? "Clarification requested" : "Reply on your complaint", message.slice(0, 180), { complaint_id: complaint.id }, "complaint_updates");
      }
      await client.query("COMMIT");
      res.status(201).json({ comment: comment.rows[0] });
    } catch (error) {
      await client.query("ROLLBACK");
      res.status(500).json({ error: "Failed to add comment" });
    } finally {
      client.release();
    }
  });

  app.post("/api/complaints/:id/escalate", requireAuth, requireRole("student"), async (req, res) => {
    const reason = String(req.body?.reason || "").trim();
    if (!reason || reason.length > 2000) return res.status(400).json({ error: "A reason is required" });
    const complaint = await complaintAccess(req.user, Number(req.params.id));
    if (!complaint || Number(complaint.user_id) !== Number(req.user.id)) return res.status(404).json({ error: "Complaint not found" });
    if (["closed"].includes(complaint.status)) return res.status(409).json({ error: "Closed complaints cannot be escalated" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const existing = await client.query("SELECT * FROM complaint_owner_escalations WHERE complaint_id=$1", [complaint.id]);
      if (existing.rowCount) {
        await client.query("ROLLBACK");
        return res.status(409).json({ error: "This complaint has already been escalated to the hostel owner" });
      }
      const created = await client.query("INSERT INTO complaint_owner_escalations (complaint_id,reason,urgency,idempotency_key,escalated_by_user_id) VALUES ($1,$2,'high',$3,$4) RETURNING *", [complaint.id, reason, `student-${crypto.randomUUID()}`, req.user.id]);
      await client.query("UPDATE complaints SET escalated_at=NOW(), priority=CASE WHEN priority='urgent' THEN priority ELSE 'high' END WHERE id=$1", [complaint.id]);
      await client.query("INSERT INTO complaint_activity_events (complaint_id,event_type,actor_user_id,details) VALUES ($1,'student_escalated',$2,$3::jsonb)", [complaint.id, req.user.id, JSON.stringify({ reason })]);
      const recipients = await client.query("SELECT owner_user_id AS user_id FROM hostel_owners WHERE hostel_id=$1 UNION SELECT warden_user_id FROM warden_assignments WHERE hostel_id=$1", [complaint.hostel_id]);
      for (const r of recipients.rows) await createNotification(client, r.user_id, "complaint_owner_escalated", "Complaint escalated by resident", reason.slice(0, 180), { complaint_id: complaint.id }, "complaint_updates");
      await client.query("COMMIT");
      res.status(201).json({ escalation: created.rows[0] });
    } catch (error) {
      await client.query("ROLLBACK");
      res.status(500).json({ error: "Failed to escalate complaint" });
    } finally {
      client.release();
    }
  });

  // ---- UC14 / P-11: emergency timeline ----------------------------------------
  app.get("/api/emergencies/:id/timeline", requireAuth, async (req, res) => {
    const id = Number(req.params.id);
    if (!isValidInt(id)) return res.status(400).json({ error: "Invalid emergency id" });
    const incident = await pool.query(
      `SELECT e.*, s.name AS student_name, s.phone AS student_phone, s.email AS student_email, h.name AS hostel_name,
              COALESCE(rm.room_number, brm.room_number) AS room_number, COALESCE(rm.floor_label, brm.floor_label) AS floor_label, bk.bed_number
         FROM emergency_incidents e JOIN users s ON s.id=e.student_user_id JOIN hostels h ON h.id=e.hostel_id LEFT JOIN rooms rm ON rm.id=e.room_id
         LEFT JOIN LATERAL (SELECT b.room_id, b.bed_number FROM bookings b WHERE (b.id=e.booking_id) OR (e.booking_id IS NULL AND b.user_id=e.student_user_id AND b.hostel_id=e.hostel_id AND b.status='confirmed') ORDER BY (b.id=e.booking_id) DESC, b.id DESC LIMIT 1) bk ON true
         LEFT JOIN rooms brm ON brm.id=bk.room_id
        WHERE e.id=$1 AND (e.student_user_id=$2
          OR ($3='warden' AND EXISTS (SELECT 1 FROM warden_assignments wa WHERE wa.hostel_id=e.hostel_id AND wa.warden_user_id=$2))
          OR ($3='owner' AND EXISTS (SELECT 1 FROM hostel_owners ho WHERE ho.hostel_id=e.hostel_id AND ho.owner_user_id=$2))
          OR ($3='parent' AND EXISTS (SELECT 1 FROM parent_student_links pl WHERE pl.parent_user_id=$2 AND pl.student_user_id=e.student_user_id AND pl.status='active')))`,
      [id, req.user.id, req.user.role],
    );
    if (!incident.rowCount) return res.status(404).json({ error: "Emergency not found" });
    const [events, wardens] = await Promise.all([
      pool.query("SELECT t.*, u.name AS actor_name, u.role AS actor_role FROM emergency_timeline_events t LEFT JOIN users u ON u.id=t.actor_user_id WHERE t.incident_id=$1 ORDER BY t.created_at, t.id", [id]),
      pool.query("SELECT u.id, u.name, u.phone FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id WHERE wa.hostel_id=$1", [incident.rows[0].hostel_id]),
    ]);
    // 10.16: the student can also call their guardians from the SOS screen.
    let guardians = [];
    try {
      const sid = incident.rows[0].student_user_id;
      const [linked, forms] = await Promise.all([
        pool.query("SELECT u.name, u.phone, 'Parent' AS relation FROM parent_student_links pl JOIN users u ON u.id=pl.parent_user_id WHERE pl.student_user_id=$1 AND pl.status='active'", [sid]),
        pool.query(`SELECT a.parent_name,a.parent_phone,a.parent_relation,a.secondary_guardian_name,a.secondary_guardian_phone,a.secondary_guardian_relation,a.extra_guardians
                      FROM booking_applications a JOIN bookings b ON b.id=a.booking_id WHERE b.user_id=$1 ORDER BY b.id DESC LIMIT 1`, [sid]).catch(() => ({ rows: [] })),
      ]);
      const list = linked.rows.map((g) => ({ name: g.name, phone: g.phone, relation: g.relation }));
      const f = forms.rows[0];
      if (f) {
        list.push({ name: f.parent_name, phone: f.parent_phone, relation: f.parent_relation });
        list.push({ name: f.secondary_guardian_name, phone: f.secondary_guardian_phone, relation: f.secondary_guardian_relation });
        for (const g of Array.isArray(f.extra_guardians) ? f.extra_guardians : []) list.push({ name: g.name, phone: g.phone, relation: g.relation });
      }
      const seen = new Set();
      guardians = list.filter((g) => {
        if (!g.name || !g.phone) return false;
        const key = String(g.phone).replace(/\D/g, "");
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
    } catch (_) { guardians = []; }
    res.json({ incident: incident.rows[0], timeline: events.rows, wardens: wardens.rows, guardians });
  });

  app.post("/api/emergencies/:id/notes", requireAuth, requireRole("warden", "owner"), async (req, res) => {
    const id = Number(req.params.id), note = String(req.body?.note || "").trim();
    if (!isValidInt(id) || !note || note.length > 1000) return res.status(400).json({ error: "A note up to 1000 characters is required" });
    const allowed = await pool.query(
      `SELECT e.* FROM emergency_incidents e WHERE e.id=$1 AND (
         ($3='warden' AND EXISTS (SELECT 1 FROM warden_assignments wa WHERE wa.hostel_id=e.hostel_id AND wa.warden_user_id=$2))
         OR ($3='owner' AND EXISTS (SELECT 1 FROM hostel_owners ho WHERE ho.hostel_id=e.hostel_id AND ho.owner_user_id=$2)))`,
      [id, req.user.id, req.user.role],
    );
    if (!allowed.rowCount) return res.status(404).json({ error: "Emergency not found" });
    const r = await pool.query("INSERT INTO emergency_timeline_events (incident_id,event_type,actor_user_id,details) VALUES ($1,'note',$2,$3::jsonb) RETURNING *", [id, req.user.id, JSON.stringify({ note })]);
    const client = await pool.connect();
    try {
      const watchers = await client.query("SELECT $1::int AS user_id UNION SELECT parent_user_id FROM parent_student_links WHERE student_user_id=$1 AND status='active'", [allowed.rows[0].student_user_id]);
      for (const w of watchers.rows) await createNotification(client, w.user_id, "emergency_status", "Emergency update", note.slice(0, 180), { emergency_incident_id: id }, "emergency_alerts");
    } finally {
      client.release();
    }
    res.status(201).json({ event: r.rows[0] });
  });
}

module.exports = { registerStudentCompletionRoutes, scoreHostel };
