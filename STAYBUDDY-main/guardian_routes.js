// Guardians: a student can have several guardians (father, mother, other)
// and one guardian account can be linked to several students, in the same
// or different hostels. Guardians are matched by their personal email so a
// parent with two children keeps a single login.

const crypto = require("node:crypto");

const RELATIONS = ["father", "mother", "guardian", "brother", "sister", "uncle", "aunt", "grandparent", "other"];

function registerGuardianRoutes({ app, pool, requireAuth, requireRole, isValidInt, hashPassword, createNotification, tablesReady }) {
  const ready = (async () => {
    await tablesReady; // parent_profiles is created at start-up on a new database
    await pool.query("ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS relation VARCHAR(40)");
    await pool.query("ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT false");
    await pool.query("ALTER TABLE parent_profiles ADD COLUMN IF NOT EXISTS city VARCHAR(80)");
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


  // Round 19: every guardian of a student with their full details. Linked
  // guardian logins come first; details missing on the account (CNIC, city,
  // relation, phone) are filled from the booking form, the warden's record or
  // the owner's add-student form when the name, email or phone match.
  const digits = (v) => String(v || "").replace(/\D/g, "");
  const blankLocal = (v) => (v && !/@staybuddy\.local$/i.test(String(v)) ? v : null);
  async function guardianDetails(studentId) {
    await ready;
    const safe = (q, params) => pool.query(q, params).catch(() => ({ rows: [] }));
    const [linked, forms, warden, owner] = await Promise.all([
      safe(`SELECT l.parent_user_id, l.is_primary, u.name, u.email AS login_email,
                   NULLIF(CASE WHEN LOWER(l.relation)='guardian' THEN NULL ELSE l.relation END,'') AS relation,
                   COALESCE(NULLIF(pp.phone,''),NULLIF(u.phone,'')) AS phone, pp.personal_email, pp.cnic, pp.city
              FROM parent_student_links l JOIN users u ON u.id=l.parent_user_id LEFT JOIN parent_profiles pp ON pp.parent_user_id=u.id
             WHERE l.student_user_id=$1 AND l.status='active' ORDER BY l.accepted_at NULLS LAST, l.id`, [studentId]),
      safe(`SELECT a.* FROM bookings b JOIN booking_applications a ON a.booking_id=b.id
             WHERE b.user_id=$1 ORDER BY b.updated_at DESC NULLS LAST, b.id DESC LIMIT 1`, [studentId]),
      safe(`SELECT guardian_name, guardian_relationship, guardian_phone, guardian_email, guardian_cnic, guardian_city
              FROM warden_student_records WHERE student_user_id=$1 ORDER BY updated_at DESC NULLS LAST LIMIT 1`, [studentId]),
      safe(`SELECT name, relation, phone, email, cnic, city FROM student_guardians WHERE student_user_id=$1 ORDER BY is_primary DESC, id`, [studentId]),
    ]);
    const known = [];
    const f = forms.rows[0];
    if (f) {
      known.push({ name: f.parent_name, relation: f.parent_relation, phone: f.parent_phone, email: f.parent_email, cnic: f.parent_cnic, city: f.parent_city });
      known.push({ name: f.secondary_guardian_name, relation: f.secondary_guardian_relation, phone: f.secondary_guardian_phone, email: f.secondary_guardian_email, cnic: f.secondary_guardian_cnic, city: f.secondary_guardian_city });
      for (const g of Array.isArray(f.extra_guardians) ? f.extra_guardians : []) known.push(g || {});
    }
    const w = warden.rows[0];
    if (w) known.push({ name: w.guardian_name, relation: w.guardian_relationship, phone: w.guardian_phone, email: w.guardian_email, cnic: w.guardian_cnic, city: w.guardian_city });
    known.push(...owner.rows);
    const same = (a, b) => {
      const an = String(a.name || "").trim().toLowerCase(), bn = String(b.name || "").trim().toLowerCase();
      if (an && an === bn) return true;
      const ae = String(a.email || "").trim().toLowerCase(), be = String(b.email || "").trim().toLowerCase();
      if (ae && ae === be) return true;
      return digits(a.phone).length >= 7 && digits(a.phone) === digits(b.phone);
    };
    const pick = (...values) => values.find((v) => v != null && String(v).trim() !== "") ?? null;
    const out = linked.rows.map((g) => {
      const base = { name: g.name, email: blankLocal(g.personal_email) || blankLocal(g.login_email), phone: g.phone };
      const extra = known.filter((k) => same(base, k));
      return {
        parent_user_id: g.parent_user_id, is_primary: g.is_primary, has_login: true, login_email: g.login_email,
        name: g.name,
        relation: pick(g.relation, ...extra.map((k) => k.relation)) || "guardian",
        phone: pick(g.phone, ...extra.map((k) => k.phone)),
        email: pick(base.email, ...extra.map((k) => k.email)),
        cnic: pick(g.cnic, ...extra.map((k) => digits(k.cnic) || null)),
        city: pick(g.city, ...extra.map((k) => k.city)),
      };
    });
    for (const k of known) {
      if (!String(k.name || "").trim()) continue;
      const match = out.find((g) => same(g, k));
      if (match) {
        match.relation = match.relation === "guardian" && k.relation ? k.relation : match.relation;
        for (const field of ["phone", "email", "cnic", "city"]) if (!match[field] && k[field]) match[field] = field === "cnic" ? digits(k[field]) : k[field];
        continue;
      }
      out.push({ has_login: false, name: k.name, relation: k.relation || "guardian", phone: k.phone || null, email: k.email || null, cnic: digits(k.cnic) || null, city: k.city || null });
    }
    return out;
  }
  app.locals.guardianDetails = guardianDetails;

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
              u.name, u.email AS login_email, COALESCE(pp.phone, u.phone) AS phone, pp.personal_email, pp.cnic, pp.city,
              (SELECT COUNT(*)::int FROM parent_student_links o WHERE o.parent_user_id=l.parent_user_id AND o.status='active') AS linked_students
         FROM parent_student_links l JOIN users u ON u.id=l.parent_user_id LEFT JOIN parent_profiles pp ON pp.parent_user_id=u.id
        WHERE l.student_user_id=$1 AND l.status IN ('pending','active')
        ORDER BY l.is_primary DESC, l.created_at`,
      [studentId],
    );
    const details = await guardianDetails(studentId).catch(() => []);
    return r.rows.map((g) => {
      const d = details.find((x) => x.parent_user_id === g.parent_user_id) || {};
      return { ...g, cnic: g.cnic || d.cnic || null, city: g.city || d.city || null, phone: g.phone || d.phone || null,
        personal_email: g.personal_email || d.email || null };
    });
  }

  // Find a guardian account by personal email (or login email), or create one.
  async function findOrCreateGuardian(client, { name, email, phone, cnic, city, relation }) {
    const existing = await client.query(
      `SELECT u.id, u.role FROM users u LEFT JOIN parent_profiles pp ON pp.parent_user_id=u.id
        WHERE LOWER(u.email)=$1 OR LOWER(pp.personal_email)=$1 ORDER BY (u.role='parent') DESC LIMIT 1`,
      [email],
    );
    if (existing.rowCount) {
      if (existing.rows[0].role !== "parent") throw Object.assign(new Error("That email belongs to a non-guardian account"), { status: 409 });
      await client.query(
        `INSERT INTO parent_profiles (parent_user_id,personal_email,phone,relation,cnic,city,updated_at) VALUES ($1,$2,$3,$4,$5,$6,NOW())
         ON CONFLICT (parent_user_id) DO UPDATE SET cnic=COALESCE(parent_profiles.cnic,EXCLUDED.cnic), city=COALESCE(parent_profiles.city,EXCLUDED.city),
           phone=COALESCE(parent_profiles.phone,EXCLUDED.phone), updated_at=NOW()`,
        [existing.rows[0].id, email, phone || null, relation, cnic || null, city || null],
      );
      return { id: existing.rows[0].id, login: null, password: null, created: false };
    }
    const password = `SBP-${crypto.randomBytes(5).toString("hex").toUpperCase()}`;
    const user = await client.query(
      "INSERT INTO users (name,email,password_hash,role,phone,account_status) VALUES ($1,$2,$3,'parent',$4,'active') RETURNING id,email",
      [name, email, await hashPassword(password), phone || null],
    );
    await client.query(
      `INSERT INTO parent_profiles (parent_user_id,personal_email,phone,relation,cnic,city,updated_at) VALUES ($1,$2,$3,$4,$5,$6,NOW())
       ON CONFLICT (parent_user_id) DO UPDATE SET personal_email=EXCLUDED.personal_email, phone=COALESCE(EXCLUDED.phone,parent_profiles.phone)`,
      [user.rows[0].id, email, phone || null, relation, cnic || null, city || null],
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
    const city = String(req.body?.city || "").trim().replace(/\s+/g, " ");
    // Round 18: "Other" relations are typed in; letters and spaces only.
    const typed = String(req.body?.relation || "").trim().toLowerCase().replace(/\s+/g, " ");
    const relation = RELATIONS.includes(typed) && typed !== "other" ? typed : /^[a-z][a-z ]{1,39}$/.test(typed) && typed !== "other" ? typed : null;
    if (!name || name.length > 120 || !validEmail(email)) return res.status(400).json({ error: "Guardian name and a valid email are required" });
    if (!relation) return res.status(400).json({ error: "Enter the relation with the resident using letters only" });
    if (!cnic || !/^\d{13}$/.test(cnic)) return res.status(400).json({ error: "Guardian CNIC must be exactly 13 digits" });
    if (!/^[A-Za-z][A-Za-z .-]{1,79}$/.test(city)) return res.status(400).json({ error: "Enter the guardian's city (letters only)" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const guardian = await findOrCreateGuardian(client, { name, email, phone, cnic, city, relation });
      const hasPrimary = await client.query("SELECT 1 FROM parent_student_links WHERE student_user_id=$1 AND status='active' AND is_primary", [studentId]);
      await linkGuardian(client, guardian.id, studentId, relation, !hasPrimary.rowCount);
      const student = await client.query("SELECT name FROM users WHERE id=$1", [studentId]);
      if (createNotification) {
        await createNotification(client, guardian.id, "guardian_linked", "Linked to a resident", `You are now a ${relation} guardian of ${student.rows[0]?.name || "a student"} on StayBuddy.`, { student_id: studentId }, "communication_updates");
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
    if (!isValidInt(studentId) || !(await staffCanManageStudent(req.user, studentId))) return res.status(404).json({ error: "Resident not found" });
    res.json({ guardians: await guardiansOf(studentId), relations: RELATIONS });
  });
  app.post("/api/staff/students/:studentId/guardians", ...staff, async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!isValidInt(studentId) || !(await staffCanManageStudent(req.user, studentId))) return res.status(404).json({ error: "Resident not found" });
    return addGuardian(req, res, studentId);
  });
  app.delete("/api/staff/students/:studentId/guardians/:parentId", ...staff, async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!isValidInt(studentId) || !(await staffCanManageStudent(req.user, studentId))) return res.status(404).json({ error: "Resident not found" });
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
