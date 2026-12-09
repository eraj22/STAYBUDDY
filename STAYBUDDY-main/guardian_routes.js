// Guardians: a student can have several guardians (father, mother, other)
// and one guardian account can be linked to several students, in the same
// or different hostels. Guardians are matched by their personal email so a
// parent with two children keeps a single login.

const crypto = require("node:crypto");

const RELATIONS = ["father", "mother", "guardian", "brother", "sister", "uncle", "aunt", "grandparent", "other"];

function registerGuardianRoutes({ app, pool, requireAuth, requireRole, isValidInt, hashPassword, createNotification }) {
  const ready = (async () => {
    await pool.query("ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS relation VARCHAR(40)");
    await pool.query("ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT false");
  })().catch((error) => console.error("guardian columns setup failed:", error.message));

  const cleanEmail = (v) => String(v || "").trim().toLowerCase();
  const validEmail = (v) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v);

  async function staffCanManageStudent(user, studentId) {
    const relation = user.role === "owner" ? "hostel_owners" : "warden_assignments";
    const column = user.role === "owner" ? "owner_user_id" : "warden_user_id";
    const r = await pool.query(
      `SELECT 1 FROM bookings b JOIN ${relation} x ON x.hostel_id=b.hostel_id AND x.${column}=$1
        WHERE b.user_id=$2 AND b.status IN ('confirmed','pending','completed') LIMIT 1`,
      [user.id, studentId],
    );
    return r.rowCount > 0;
  }

  async function guardiansOf(studentId) {
    const r = await pool.query(
      `SELECT l.id AS link_id, l.parent_user_id, l.status,
              -- A generic "guardian" link shows the relation given on the student's
              -- records (guardian list or booking form) when there is one.
              COALESCE(NULLIF(CASE WHEN LOWER(l.relation)='guardian' THEN NULL ELSE l.relation END,''),
                (SELECT sg.relation FROM student_guardians sg WHERE sg.student_user_id=l.student_user_id
                   AND (LOWER(sg.email)=LOWER(COALESCE(pp.personal_email,u.email)) OR regexp_replace(sg.phone,'\\D','','g')=regexp_replace(COALESCE(pp.phone,u.phone,''),'\\D','','g')) LIMIT 1),
                (SELECT ba.parent_relation FROM booking_applications ba JOIN bookings b ON b.id=ba.booking_id
                   WHERE b.user_id=l.student_user_id AND LOWER(ba.parent_name)=LOWER(u.name) ORDER BY b.id DESC LIMIT 1),
                l.relation) AS relation,
              l.is_primary, l.accepted_at, l.created_at,
              u.name, u.email AS login_email, COALESCE(pp.phone, u.phone) AS phone, pp.personal_email, pp.cnic,
              (SELECT COUNT(*)::int FROM parent_student_links o WHERE o.parent_user_id=l.parent_user_id AND o.status='active') AS linked_students
         FROM parent_student_links l JOIN users u ON u.id=l.parent_user_id LEFT JOIN parent_profiles pp ON pp.parent_user_id=u.id
        WHERE l.student_user_id=$1 AND l.status IN ('pending','active')
        ORDER BY l.is_primary DESC, l.created_at`,
      [studentId],
    );
    return r.rows;
  }

  // Find a guardian account by personal email (or login email), or create one.
  async function findOrCreateGuardian(client, { name, email, phone, cnic, relation }) {
    const existing = await client.query(
      `SELECT u.id, u.role FROM users u LEFT JOIN parent_profiles pp ON pp.parent_user_id=u.id
        WHERE LOWER(u.email)=$1 OR LOWER(pp.personal_email)=$1 ORDER BY (u.role='parent') DESC LIMIT 1`,
      [email],
    );
    if (existing.rowCount) {
      if (existing.rows[0].role !== "parent") throw Object.assign(new Error("That email belongs to a non-guardian account"), { status: 409 });
      return { id: existing.rows[0].id, login: null, password: null, created: false };
    }
    const password = `SBP-${crypto.randomBytes(5).toString("hex").toUpperCase()}`;
    const user = await client.query(
      "INSERT INTO users (name,email,password_hash,role,phone,account_status) VALUES ($1,$2,$3,'parent',$4,'active') RETURNING id,email",
      [name, email, await hashPassword(password), phone || null],
    );
    await client.query(
      `INSERT INTO parent_profiles (parent_user_id,personal_email,phone,relation,cnic,updated_at) VALUES ($1,$2,$3,$4,$5,NOW())
       ON CONFLICT (parent_user_id) DO UPDATE SET personal_email=EXCLUDED.personal_email, phone=COALESCE(EXCLUDED.phone,parent_profiles.phone)`,
      [user.rows[0].id, email, phone || null, relation, cnic || null],
    );
    await client.query("INSERT INTO notification_preferences (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING", [user.rows[0].id]);
    return { id: user.rows[0].id, login: user.rows[0].email, password, created: true };
  }

  async function linkGuardian(client, guardianId, studentId, relation, isPrimary) {
    const r = await client.query(
      `INSERT INTO parent_student_links (parent_user_id,student_user_id,invited_by_student_id,invitation_token_hash,status,expires_at,accepted_at,relation,is_primary)
       VALUES ($1,$2,$2,$3,'active',NOW()+INTERVAL '365 days',NOW(),$4,$5)
       ON CONFLICT (parent_user_id,student_user_id) WHERE status IN ('pending','active')
       DO UPDATE SET status='active', accepted_at=COALESCE(parent_student_links.accepted_at,NOW()), revoked_at=NULL, relation=EXCLUDED.relation
       RETURNING id`,
      [guardianId, studentId, crypto.createHash("sha256").update(crypto.randomBytes(32)).digest("hex"), relation, Boolean(isPrimary)],
    );
    return r.rows[0].id;
  }

  async function addGuardian(req, res, studentId) {
    await ready;
    const name = String(req.body?.name || "").trim();
    const email = cleanEmail(req.body?.email);
    const phone = String(req.body?.phone || "").trim() || null;
    const cnic = String(req.body?.cnic || "").replace(/\D/g, "") || null;
    // Round 18: "Other" relations are typed in; letters and spaces only.
    const typed = String(req.body?.relation || "").trim().toLowerCase().replace(/\s+/g, " ");
    const relation = RELATIONS.includes(typed) && typed !== "other" ? typed : /^[a-z][a-z ]{1,39}$/.test(typed) && typed !== "other" ? typed : null;
    if (!name || name.length > 120 || !validEmail(email)) return res.status(400).json({ error: "Guardian name and a valid email are required" });
    if (!relation) return res.status(400).json({ error: "Enter the relation with the student using letters only" });
    if (!cnic || !/^\d{13}$/.test(cnic)) return res.status(400).json({ error: "Guardian CNIC must be exactly 13 digits" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const guardian = await findOrCreateGuardian(client, { name, email, phone, cnic, relation });
      const hasPrimary = await client.query("SELECT 1 FROM parent_student_links WHERE student_user_id=$1 AND status='active' AND is_primary", [studentId]);
      await linkGuardian(client, guardian.id, studentId, relation, !hasPrimary.rowCount);
      const student = await client.query("SELECT name FROM users WHERE id=$1", [studentId]);
      if (createNotification) {
        await createNotification(client, guardian.id, "guardian_linked", "Linked to a student", `You are now a ${relation} guardian of ${student.rows[0]?.name || "a student"} on StayBuddy.`, { student_id: studentId }, "communication_updates");
      }
      await client.query("COMMIT");
      res.status(201).json({
        guardian_user_id: guardian.id,
        existing_account: !guardian.created,
        login_email: guardian.login,
        temporary_password: guardian.password,
        message: guardian.created
          ? "Guardian account created. Share the login email and temporary password with them."
          : "Existing guardian account linked. They can sign in with their current password.",
      });
    } catch (error) {
      await client.query("ROLLBACK");
      if (error.status) return res.status(error.status).json({ error: error.message });
      console.error("ADD GUARDIAN FAILED:", error.message);
      res.status(500).json({ error: "Failed to add guardian" });
    } finally {
      client.release();
    }
  }

  async function removeGuardian(req, res, studentId) {
    await ready;
    const parentId = Number(req.params.parentId);
    if (!isValidInt(parentId)) return res.status(400).json({ error: "Invalid guardian" });
    const r = await pool.query(
      "UPDATE parent_student_links SET status='revoked', revoked_at=NOW() WHERE parent_user_id=$1 AND student_user_id=$2 AND status IN ('pending','active') RETURNING id",
      [parentId, studentId],
    );
    if (!r.rowCount) return res.status(404).json({ error: "Guardian link not found" });
    res.json({ removed: true });
  }

  // ---- Student manages their own guardians ---------------------------------
  app.get("/api/student/guardians", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    res.json({ guardians: await guardiansOf(req.user.id), relations: RELATIONS });
  });
  app.post("/api/student/guardians", requireAuth, requireRole("student"), (req, res) => addGuardian(req, res, req.user.id));
  app.delete("/api/student/guardians/:parentId", requireAuth, requireRole("student"), (req, res) => removeGuardian(req, res, req.user.id));
  app.patch("/api/student/guardians/:parentId", requireAuth, requireRole("student"), async (req, res) => {
    await ready;
    const parentId = Number(req.params.parentId);
    const relation = String(req.body?.relation || "").toLowerCase();
    const makePrimary = req.body?.is_primary === true;
    if (!isValidInt(parentId) || (relation && !RELATIONS.includes(relation))) return res.status(400).json({ error: "Invalid guardian update" });
    if (makePrimary) await pool.query("UPDATE parent_student_links SET is_primary=false WHERE student_user_id=$1", [req.user.id]);
    const r = await pool.query(
      "UPDATE parent_student_links SET relation=COALESCE(NULLIF($1,''),relation), is_primary=CASE WHEN $2 THEN true ELSE is_primary END WHERE parent_user_id=$3 AND student_user_id=$4 AND status='active' RETURNING id",
      [relation, makePrimary, parentId, req.user.id],
    );
    if (!r.rowCount) return res.status(404).json({ error: "Guardian link not found" });
    res.json({ updated: true });
  });

  // ---- Wardens / owners manage guardians of their residents ----------------------
  const staff = [requireAuth, requireRole("warden", "owner")];
  app.get("/api/staff/students/:studentId/guardians", ...staff, async (req, res) => {
    await ready;
    const studentId = Number(req.params.studentId);
    if (!isValidInt(studentId) || !(await staffCanManageStudent(req.user, studentId))) return res.status(404).json({ error: "Student not found" });
    res.json({ guardians: await guardiansOf(studentId), relations: RELATIONS });
  });
  app.post("/api/staff/students/:studentId/guardians", ...staff, async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!isValidInt(studentId) || !(await staffCanManageStudent(req.user, studentId))) return res.status(404).json({ error: "Student not found" });
    return addGuardian(req, res, studentId);
  });
  app.delete("/api/staff/students/:studentId/guardians/:parentId", ...staff, async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!isValidInt(studentId) || !(await staffCanManageStudent(req.user, studentId))) return res.status(404).json({ error: "Student not found" });
    return removeGuardian(req, res, studentId);
  });

  // Residents (with guardian counts) for the staff guardian screen.
  app.get("/api/staff/residents", ...staff, async (req, res) => {
    await ready;
    const relation = req.user.role === "owner" ? "hostel_owners" : "warden_assignments";
    const column = req.user.role === "owner" ? "owner_user_id" : "warden_user_id";
    const r = await pool.query(
      `SELECT DISTINCT ON (u.id) u.id, u.name, u.email, u.phone, h.name AS hostel_name, rm.room_number, rm.floor_label, b.bed_number,
              (SELECT COUNT(*)::int FROM parent_student_links l WHERE l.student_user_id=u.id AND l.status='active') AS guardian_count
         FROM bookings b JOIN ${relation} x ON x.hostel_id=b.hostel_id AND x.${column}=$1
         JOIN users u ON u.id=b.user_id JOIN hostels h ON h.id=b.hostel_id LEFT JOIN rooms rm ON rm.id=b.room_id
        WHERE b.status='confirmed' ORDER BY u.id, b.updated_at DESC NULLS LAST`,
      [req.user.id],
    );
    res.json({ residents: r.rows.sort((a, b) => a.name.localeCompare(b.name)) });
  });

  // ---- Parent: all linked children with relation and hostel ----------------------
  app.get("/api/parent/linked-children", requireAuth, requireRole("parent"), async (req, res) => {
    await ready;
    const r = await pool.query(
      `SELECT u.id, u.name, u.phone, sp.university, sp.department, l.relation, l.is_primary, l.accepted_at,
              b.hostel_name, b.room_number, b.floor_label, b.bed_number,
              (SELECT COUNT(*)::int FROM parent_student_links o WHERE o.student_user_id=u.id AND o.status='active') AS guardian_count
         FROM parent_student_links l JOIN users u ON u.id=l.student_user_id LEFT JOIN student_profiles sp ON sp.user_id=u.id
         LEFT JOIN LATERAL (
           SELECT h.name AS hostel_name, rm.room_number, rm.floor_label, bk.bed_number FROM bookings bk JOIN hostels h ON h.id=bk.hostel_id LEFT JOIN rooms rm ON rm.id=bk.room_id
            WHERE bk.user_id=u.id AND bk.status IN ('confirmed','pending') ORDER BY (bk.status='confirmed') DESC, bk.updated_at DESC NULLS LAST LIMIT 1
         ) b ON true
        WHERE l.parent_user_id=$1 AND l.status='active' ORDER BY u.name`,
      [req.user.id],
    );
    res.json({ children: r.rows });
  });
}

module.exports = { registerGuardianRoutes, RELATIONS };
