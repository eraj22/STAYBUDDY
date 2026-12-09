const crypto = require("node:crypto");

// 16.x: students and parents each upload a picture of their own CNIC from
// their portal (one per account; a new upload replaces the old one). The
// hostel's owner and wardens can view the student's and the linked parents'.
const MAX_BYTES = 5 * 1024 * 1024;
const CONTENT_TYPES = new Set(["image/jpeg", "image/png"]);
function validBase64(value) { return typeof value === "string" && value.length > 0 && value.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(value); }
function validSignature(bytes, type) {
  if (type === "image/jpeg") return bytes.length >= 3 && bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  if (type === "image/png") return bytes.length >= 8 && bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
  return false;
}
function meta(row) { return row ? { uploaded: true, uploaded_at: row.uploaded_at, content_type: row.content_type, original_filename: row.original_filename, byte_size: row.byte_size } : { uploaded: false }; }

function registerCnicDocumentRoutes({ app, pool, requireAuth, requireRole, isValidInt, documentStorage }) {
  const ready = pool.query(`CREATE TABLE IF NOT EXISTS user_cnic_documents (
      user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
      storage_provider VARCHAR(20) NOT NULL,
      storage_key TEXT NOT NULL,
      original_filename VARCHAR(255),
      content_type VARCHAR(60) NOT NULL,
      byte_size INTEGER NOT NULL,
      checksum CHAR(64),
      uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW())`).catch((error) => console.error("user_cnic_documents setup failed:", error.message));

  // The assistant's help text used to say a booking needs an uploaded,
  // accepted document. Keep it in step with how CNICs work now.
  const CNIC_HELP = "A booking request does not ask for any document upload: the resident only enters their CNIC / B-Form number. After joining a hostel, the resident uploads a picture of their CNIC from Personal Records > Edit my resident details > Upload Your CNIC, and each guardian uploads theirs from the guardian portal's Profile > Your CNIC. The hostel's owner and wardens can view both pictures.";
  const knowledge = [
    ["booking-documents", 0, CNIC_HELP],
    ["booking-process", 0, "To book a hostel, search published hostels, review rooms and availability, and send the booking request with your details, including your CNIC / B-Form number (no document upload is needed). Then wait for the hostel owner to confirm it. A pending booking holds inventory for a limited time."],
    ["manual-kb010", 0, CNIC_HELP],
    ["manual-kb010", 1, "CNIC pictures must be JPG or PNG, up to 5 MB. Uploading a new picture replaces the old one. The owner does not need a CNIC picture to confirm a booking."],
    ["manual-kb010", 2, "The assistant cannot see CNIC pictures. When asked, tell a resident to use Personal Records > Edit my resident details > Upload Your CNIC, and a guardian to use Profile > Your CNIC."],
    ["manual-kb010", 3, "CNIC pictures are private: only the person who uploaded it and the hostel's owner and wardens can view it. They are never made public."],
    ["manual-kb035", 5, "A booking request only needs the resident's details, including the CNIC / B-Form number. No documents are uploaded when booking, so never tell a user to upload documents to book."],
  ];
  ready.then(async () => {
    try {
      for (const [slug, index, content] of knowledge) {
        await pool.query(`UPDATE chatbot_knowledge_chunks c SET content=$3 FROM chatbot_knowledge_documents d
          WHERE d.id=c.document_id AND d.slug=$1 AND c.chunk_index=$2 AND c.content<>$3`, [slug, index, content]);
      }
      await pool.query(`UPDATE chatbot_knowledge_chunks c SET content=REPLACE(c.content,' and provide every document required by that hostel','')
        FROM chatbot_knowledge_documents d WHERE d.id=c.document_id AND d.slug='manual-kb009' AND c.chunk_index=0 AND c.content LIKE '%provide every document required%'`);
    } catch (_) { /* knowledge tables may not exist on a fresh database */ }
  });

  async function documentFor(userId) {
    await ready;
    const result = await pool.query("SELECT * FROM user_cnic_documents WHERE user_id=$1", [userId]);
    return result.rows[0] || null;
  }

  function sendFile(res, row) {
    res.type(row.content_type);
    res.set("Cache-Control", "private, no-store");
    const stream = documentStorage.createReadStream(row.storage_key);
    stream.on("error", () => res.destroy());
    stream.pipe(res);
  }

  // A student belongs to an owner/warden if they have a live booking in, or a
  // warden record for, one of that staff member's hostels.
  async function staffManagesStudent(user, studentId) {
    const staffHostels = user.role === "owner"
      ? "SELECT hostel_id FROM hostel_owners WHERE owner_user_id=$1"
      : "SELECT hostel_id FROM warden_assignments WHERE warden_user_id=$1";
    const result = await pool.query(`SELECT 1 FROM users u WHERE u.id=$2 AND u.role='student' AND (
        EXISTS (SELECT 1 FROM bookings b WHERE b.user_id=u.id AND b.status IN ('pending','confirmed') AND b.hostel_id IN (${staffHostels}))
        OR EXISTS (SELECT 1 FROM warden_student_records d WHERE d.student_user_id=u.id AND d.hostel_id IN (${staffHostels})))`,
      [user.id, studentId]).catch(() => ({ rowCount: 0 }));
    return result.rowCount > 0;
  }

  async function linkedParents(studentId) {
    const result = await pool.query(`SELECT DISTINCT ON (p.id) p.id,p.name,l.relation,l.is_primary
        FROM parent_student_links l JOIN users p ON p.id=l.parent_user_id
       WHERE l.student_user_id=$1 AND l.status='active'
       ORDER BY p.id`, [studentId]).catch(() => ({ rows: [] }));
    return result.rows;
  }

  app.get("/api/me/cnic-document", requireAuth, requireRole("student", "parent"), async (req, res) => {
    try { res.json({ document: meta(await documentFor(req.user.id)) }); }
    catch (_) { res.status(500).json({ error: "Could not load your CNIC" }); }
  });

  app.get("/api/me/cnic-document/file", requireAuth, requireRole("student", "parent"), async (req, res) => {
    const row = await documentFor(req.user.id).catch(() => null);
    if (!row || !await documentStorage.exists(row.storage_key)) return res.status(404).json({ error: "No CNIC uploaded yet" });
    sendFile(res, row);
  });

  app.put("/api/me/cnic-document", requireAuth, requireRole("student", "parent"), async (req, res) => {
    const filename = String(req.body.filename || "cnic").trim().slice(0, 255), type = req.body.content_type, base64 = req.body.content_base64;
    if (!CONTENT_TYPES.has(type) || !validBase64(base64)) return res.status(400).json({ error: "Upload a JPG or PNG picture of your CNIC." });
    const bytes = Buffer.from(base64, "base64");
    if (!bytes.length || bytes.length > MAX_BYTES) return res.status(413).json({ error: "The picture must be smaller than 5 MB." });
    if (!validSignature(bytes, type)) return res.status(400).json({ error: "That file is not a valid JPG or PNG picture." });
    const key = documentStorage.createKey("cnic_document", req.user.id);
    try {
      await ready;
      await documentStorage.save(key, bytes);
      const previous = await documentFor(req.user.id);
      const result = await pool.query(`INSERT INTO user_cnic_documents (user_id,storage_provider,storage_key,original_filename,content_type,byte_size,checksum)
          VALUES ($1,$2,$3,$4,$5,$6,$7)
          ON CONFLICT (user_id) DO UPDATE SET storage_provider=EXCLUDED.storage_provider,storage_key=EXCLUDED.storage_key,
            original_filename=EXCLUDED.original_filename,content_type=EXCLUDED.content_type,byte_size=EXCLUDED.byte_size,
            checksum=EXCLUDED.checksum,uploaded_at=NOW()
          RETURNING *`,
        [req.user.id, documentStorage.provider, key, filename, type, bytes.length, crypto.createHash("sha256").update(bytes).digest("hex")]);
      if (previous && previous.storage_key !== key) await documentStorage.remove(previous.storage_key).catch(() => {});
      res.json({ document: meta(result.rows[0]) });
    } catch (error) {
      await documentStorage.remove(key).catch(() => {});
      console.error("CNIC upload failed:", error.message);
      res.status(500).json({ error: "Could not save your CNIC. Please try again." });
    }
  });

  app.get("/api/staff/students/:studentId/cnic-documents", requireAuth, requireRole("owner", "warden"), async (req, res) => {
    const studentId = Number(req.params.studentId);
    if (!isValidInt(studentId) || !await staffManagesStudent(req.user, studentId)) return res.status(404).json({ error: "Resident not found" });
    try {
      const student = await pool.query("SELECT id,name FROM users WHERE id=$1", [studentId]);
      const parents = await linkedParents(studentId);
      res.json({
        student: { user_id: studentId, name: student.rows[0]?.name || "Student", ...meta(await documentFor(studentId)) },
        parents: await Promise.all(parents.map(async (p) => ({ user_id: Number(p.id), name: p.name, relation: p.relation, ...meta(await documentFor(p.id)) }))),
      });
    } catch (_) { res.status(500).json({ error: "Could not load CNIC documents" }); }
  });

  app.get("/api/staff/students/:studentId/cnic-documents/:userId/file", requireAuth, requireRole("owner", "warden"), async (req, res) => {
    const studentId = Number(req.params.studentId), userId = Number(req.params.userId);
    if (!isValidInt(studentId) || !isValidInt(userId) || !await staffManagesStudent(req.user, studentId)) return res.status(404).json({ error: "Not found" });
    if (userId !== studentId && !(await linkedParents(studentId)).some((p) => Number(p.id) === userId)) return res.status(404).json({ error: "Not found" });
    const row = await documentFor(userId).catch(() => null);
    if (!row || !await documentStorage.exists(row.storage_key)) return res.status(404).json({ error: "No CNIC uploaded yet" });
    sendFile(res, row);
  });
}

module.exports = { registerCnicDocumentRoutes };
