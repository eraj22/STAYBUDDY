const crypto = require("node:crypto");

const MESSAGE_ATTACHMENT_TYPES = new Set([
  "application/pdf", "application/msword",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "application/vnd.ms-excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  "application/vnd.ms-powerpoint", "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  "text/plain", "image/jpeg", "image/png", "image/gif", "image/webp",
  "video/mp4", "video/quicktime", "video/webm", "audio/mpeg", "audio/mp4", "audio/aac", "audio/ogg", "audio/wav", "audio/webm",
]);
const MAX_MESSAGE_ATTACHMENT_BYTES = 10 * 1024 * 1024;
const MAX_VOICE_MESSAGE_BASE64_LENGTH = 8 * 1024 * 1024;
const VOICE_MESSAGE_TYPES = new Set(["audio/webm", "audio/mp4", "audio/aac"]);

function validBase64(value) {
  return typeof value === "string" && value.length > 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(value) && value.length % 4 === 0;
}

function voicePayload(body) {
  const audioData = typeof body?.audio_data === "string" ? body.audio_data : null;
  const audioMime = String(body?.audio_mime || "");
  const valid = audioData === null || (
    audioData.length <= MAX_VOICE_MESSAGE_BASE64_LENGTH &&
    validBase64(audioData) && VOICE_MESSAGE_TYPES.has(audioMime)
  );
  return { audioData, audioMime, valid };
}

function matchesDeclaredAttachmentType(bytes, contentType) {
  if (contentType === "application/pdf") return bytes.subarray(0, 5).equals(Buffer.from("%PDF-"));
  if (contentType === "image/jpeg") return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  if (contentType === "image/png") return bytes.length >= 8 && bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  if (contentType === "image/gif") return ["GIF87a", "GIF89a"].includes(bytes.subarray(0, 6).toString("ascii"));
  if (contentType === "image/webp") return bytes.length >= 12 && bytes.subarray(0, 4).toString("ascii") === "RIFF" && bytes.subarray(8, 12).toString("ascii") === "WEBP";
  if (["video/mp4", "video/quicktime", "audio/mp4"].includes(contentType)) return bytes.length >= 12 && bytes.subarray(4, 8).toString("ascii") === "ftyp";
  if (["video/webm", "audio/webm"].includes(contentType)) return bytes.length >= 4 && bytes.subarray(0, 4).equals(Buffer.from([0x1a, 0x45, 0xdf, 0xa3]));
  if (contentType === "audio/mpeg") return bytes.subarray(0, 3).toString("ascii") === "ID3" || (bytes.length > 1 && bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0);
  if (contentType === "audio/aac") return bytes.length > 1 && bytes[0] === 0xff && (bytes[1] & 0xf6) === 0xf0;
  if (contentType === "audio/ogg") return bytes.subarray(0, 4).toString("ascii") === "OggS";
  if (contentType === "audio/wav") return bytes.length >= 12 && bytes.subarray(0, 4).toString("ascii") === "RIFF" && bytes.subarray(8, 12).toString("ascii") === "WAVE";
  if (["application/msword", "application/vnd.ms-excel", "application/vnd.ms-powerpoint"].includes(contentType)) return bytes.subarray(0, 8).equals(Buffer.from([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1]));
  if (["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/vnd.openxmlformats-officedocument.presentationml.presentation"].includes(contentType)) return bytes.length >= 4 && bytes.subarray(0, 4).toString("ascii") === "PK\x03\x04";
  if (contentType === "text/plain") return !bytes.includes(0);
  return false;
}

function safeDownloadName(value) {
  return String(value || "attachment").replace(/[\\/\r\n]/g, "_");
}

function attachmentResponse(row) {
  return {
    id: row.id, message_id: row.message_id, uploaded_by_user_id: row.uploaded_by_user_id,
    original_filename: row.original_filename, content_type: row.content_type,
    byte_size: Number(row.byte_size), scan_status: row.scan_status, created_at: row.created_at,
  };
}

function registerMessagingRoutes({ app, pool, requireAuth, requireRole, isValidInt, ownerHasHostel, wardenHasHostel, documentStorage }) {
  const realtimeClients = new Map();
  function publishRealtime(userIds, event, payload) {
    const frame = `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;
    for (const userId of new Set(userIds.filter((userId) => Number.isInteger(Number(userId)) && Number(userId) > 0).map(Number))) {
      for (const response of realtimeClients.get(userId) || []) response.write(frame);
    }
  }
  async function activeLink(parentId, studentId) {
    const r = await pool.query("SELECT 1 FROM parent_student_links WHERE parent_user_id=$1 AND student_user_id=$2 AND status='active'", [parentId, studentId]);
    return r.rowCount > 0;
  }
  async function participant(conversationId, user) {
    const r = await pool.query("SELECT * FROM conversations WHERE id=$1", [conversationId]);
    if (!r.rowCount) return null;
    const c = r.rows[0];
    const ids = c.conversation_type === 'parent_student'
      ? [c.parent_user_id, c.student_user_id]
      : c.conversation_type === 'warden_parent' || c.conversation_type === 'parent_staff'
        ? [c.parent_user_id, c.staff_user_id]
        : [c.student_user_id, c.staff_user_id];
    return ids.map(Number).includes(Number(user.id)) ? c : null;
  }
  async function messageForParticipant(messageId, user) {
    const r = await pool.query("SELECT m.*,c.conversation_type,c.parent_user_id,c.student_user_id,c.staff_user_id FROM conversation_messages m JOIN conversations c ON c.id=m.conversation_id WHERE m.id=$1", [messageId]);
    if (!r.rowCount) return null;
    const row = r.rows[0];
    const ids = row.conversation_type === 'parent_student'
      ? [row.parent_user_id, row.student_user_id]
      : row.conversation_type === 'warden_parent' || row.conversation_type === 'parent_staff'
        ? [row.parent_user_id, row.staff_user_id]
        : [row.student_user_id, row.staff_user_id];
    return ids.map(Number).includes(Number(user.id)) ? row : null;
  }

  app.get("/api/student/hostels/:hostelId/chat-contacts", requireAuth, requireRole("student"), async (req, res) => {
    const hostelId = Number(req.params.hostelId);
    if (!isValidInt(hostelId)) return res.status(400).json({ error: "Invalid hostel id" });
    const booking = await pool.query(
      "SELECT 1 FROM bookings WHERE user_id=$1 AND hostel_id=$2 AND status IN ('pending','confirmed') LIMIT 1",
      [req.user.id, hostelId],
    );
    if (!booking.rowCount) return res.status(404).json({ error: "Student hostel assignment not found" });
    const [parents, wardens] = await Promise.all([
      pool.query(
        `SELECT u.id,u.name,u.email,u.phone,profile.relation AS relationship
           FROM parent_student_links l JOIN users u ON u.id=l.parent_user_id
           LEFT JOIN parent_profiles profile ON profile.parent_user_id=u.id
          WHERE l.student_user_id=$1 AND l.status='active'
          ORDER BY u.name,u.id`,
        [req.user.id],
      ),
      pool.query(
        `SELECT u.id,u.name,u.email,u.phone,wp.shift
           FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id
           LEFT JOIN warden_profiles wp ON wp.warden_user_id=u.id
          WHERE wa.hostel_id=$1 AND COALESCE(lower(wp.account_status),'active')='active'
          ORDER BY u.name,u.id`,
        [hostelId],
      ),
    ]);
    res.json({ parents: parents.rows, wardens: wardens.rows });
  });

  app.post("/api/student/conversations", requireAuth, requireRole("student"), async (req, res) => {
    const hostelId = Number(req.body.hostel_id);
    const recipientId = Number(req.body.recipient_user_id);
    const recipientType = String(req.body.recipient_type || "");
    if (!isValidInt(hostelId) || !isValidInt(recipientId) || !["parent", "warden"].includes(recipientType)) {
      return res.status(400).json({ error: "A valid hostel and chat recipient are required" });
    }
    const booking = await pool.query(
      "SELECT 1 FROM bookings WHERE user_id=$1 AND hostel_id=$2 AND status IN ('pending','confirmed') LIMIT 1",
      [req.user.id, hostelId],
    );
    if (!booking.rowCount) return res.status(404).json({ error: "Student hostel assignment not found" });

    let type = "parent_student";
    let parentId = recipientId;
    let staffId = null;
    let conversationHostelId = null;
    if (recipientType === "parent") {
      const linked = await pool.query(
        "SELECT 1 FROM parent_student_links WHERE parent_user_id=$1 AND student_user_id=$2 AND status='active'",
        [recipientId, req.user.id],
      );
      if (!linked.rowCount) return res.status(404).json({ error: "Registered parent not found" });
    } else {
      const assigned = await pool.query(
        `SELECT 1 FROM warden_assignments wa
           LEFT JOIN warden_profiles wp ON wp.warden_user_id=wa.warden_user_id
          WHERE wa.warden_user_id=$1 AND wa.hostel_id=$2
            AND COALESCE(lower(wp.account_status),'active')='active'`,
        [recipientId, hostelId],
      );
      if (!assigned.rowCount) return res.status(404).json({ error: "Registered hostel warden not found" });
      type = "warden_student";
      parentId = req.user.id;
      staffId = recipientId;
      conversationHostelId = hostelId;
    }

    const existing = await pool.query(
      `SELECT * FROM conversations
        WHERE conversation_type=$1 AND parent_user_id=$2 AND student_user_id=$3
          AND COALESCE(hostel_id,0)=COALESCE($4,0)
          AND COALESCE(staff_user_id,0)=COALESCE($5,0)
        LIMIT 1`,
      [type, parentId, req.user.id, conversationHostelId, staffId],
    );
    if (existing.rowCount) return res.json({ conversation: existing.rows[0], existing: true });
    const created = await pool.query(
      `INSERT INTO conversations (conversation_type,parent_user_id,student_user_id,hostel_id,staff_user_id)
       VALUES ($1,$2,$3,$4,$5) RETURNING *`,
      [type, parentId, req.user.id, conversationHostelId, staffId],
    );
    res.status(201).json({ conversation: created.rows[0], existing: false });
  });

  app.post("/api/parent/conversations", requireAuth, requireRole("parent"), async (req, res) => {
    const studentId = Number(req.body.student_id), type = String(req.body.type || "parent_student");
    let staffId = Number(req.body.staff_user_id);
    if (!isValidInt(studentId) || !await activeLink(req.user.id, studentId)) return res.status(404).json({ error: "Linked student not found" });
    if (!["parent_student", "parent_staff", "warden_parent"].includes(type)) return res.status(400).json({ error: "Invalid conversation type" });
    let hostelId = null;
    if (type === "parent_staff" || type === "warden_parent") {
      const b = await pool.query("SELECT hostel_id FROM bookings WHERE user_id=$1 AND status IN ('pending','confirmed') ORDER BY (status='confirmed') DESC, created_at DESC LIMIT 1", [studentId]);
      if (!b.rowCount) return res.status(409).json({ error: "Student has no active hostel booking" });
      hostelId = b.rows[0].hostel_id;
      if (!isValidInt(staffId)) {
        const assigned = await pool.query("SELECT warden_user_id FROM warden_assignments WHERE hostel_id=$1 ORDER BY assigned_at ASC, warden_user_id ASC LIMIT 1", [hostelId]);
        if (!assigned.rowCount) return res.status(404).json({ error: "No warden is assigned to this hostel" });
        staffId = Number(assigned.rows[0].warden_user_id);
      }
      const staff = await pool.query("SELECT role FROM users WHERE id=$1", [staffId]);
      const allowed = staff.rowCount && (staff.rows[0].role === "owner" ? await ownerHasHostel(pool, staffId, hostelId) : staff.rows[0].role === "warden" ? await wardenHasHostel(pool, staffId, hostelId) : false);
      if (!allowed) return res.status(404).json({ error: "Eligible hostel staff member not found" });
    }
    const existing = await pool.query("SELECT * FROM conversations WHERE conversation_type=$1 AND parent_user_id=$2 AND student_user_id=$3 AND COALESCE(hostel_id,0)=COALESCE($4,0) AND COALESCE(staff_user_id,0)=COALESCE($5,0)", [type, req.user.id, studentId, hostelId, Number.isFinite(staffId) ? staffId : null]);
    if (existing.rowCount) return res.json({ conversation: existing.rows[0], existing: true });
    const r = await pool.query("INSERT INTO conversations (conversation_type,parent_user_id,student_user_id,hostel_id,staff_user_id) VALUES ($1,$2,$3,$4,$5) RETURNING *", [type, req.user.id, studentId, hostelId, type === "parent_student" ? null : staffId]);
    res.status(201).json({ conversation: r.rows[0] });
  });

  // A warden can start one private conversation with each student who has an
  // active booking in one of the warden's assigned hostels.  These rows reuse
  // the existing staff conversation/message tables, so delivery, read state,
  // realtime events, and the student's conversation history stay in one place.
  app.post("/api/warden/conversations", requireAuth, requireRole("warden"), async (req, res) => {
    const studentId = Number(req.body.student_id);
    const recipientType = String(req.body.recipient_type || 'student');
    const parentId = Number(req.body.parent_user_id);
    if (!isValidInt(studentId)) return res.status(400).json({ error: "student_id is required" });
    if (!['student', 'parent'].includes(recipientType)) return res.status(400).json({ error: 'recipient_type must be student or parent' });

    const booking = await pool.query(
      `SELECT b.hostel_id
         FROM bookings b
         JOIN warden_assignments wa ON wa.hostel_id=b.hostel_id
        WHERE b.user_id=$1
          AND wa.warden_user_id=$2
          AND b.status IN ('pending','confirmed')
        ORDER BY b.id DESC
        LIMIT 1`,
      [studentId, req.user.id],
    );
    if (!booking.rowCount) return res.status(404).json({ error: "Student is not in your assigned hostel" });

    const hostelId = booking.rows[0].hostel_id;
    let recipientId = studentId;
    if (recipientType === 'parent') {
      if (!isValidInt(parentId) || !await activeLink(parentId, studentId)) return res.status(404).json({ error: 'Linked parent not found' });
      recipientId = parentId;
    }
    const type = recipientType === 'parent' ? 'warden_parent' : 'warden_student';
    const existing = await pool.query(
      `SELECT * FROM conversations
        WHERE conversation_type=$1
          AND staff_user_id=$2
          AND student_user_id=$3 AND parent_user_id=$4 AND hostel_id=$5
        LIMIT 1`,
      [type, req.user.id, studentId, recipientType === 'parent' ? recipientId : studentId, hostelId],
    );
    if (existing.rowCount) return res.json({ conversation: existing.rows[0], existing: true });

    // The legacy parent column is deliberately set to the student for this
    // staff-only thread. The access checks below use student_user_id and
    // staff_user_id; no parent account receives access to this conversation.
    const created = await pool.query(
      `INSERT INTO conversations
        (conversation_type,parent_user_id,student_user_id,hostel_id,staff_user_id)
       VALUES ($1,$2,$3,$4,$5)
       RETURNING *`,
      [type, recipientType === 'parent' ? recipientId : studentId, studentId, hostelId, req.user.id],
    );
    res.status(201).json({ conversation: created.rows[0] });
  });

  app.get("/api/warden/conversations", requireAuth, requireRole("warden"), async (req, res) => {
    const r = await pool.query(
      `SELECT c.*, student.name AS student_name, parent.name AS parent_name,
              CASE WHEN c.conversation_type='warden_parent' THEN parent.name ELSE student.name END AS recipient_name,
              CASE WHEN c.conversation_type='warden_parent' THEN 'Parent' ELSE 'Student' END AS recipient_type,
              latest.body AS last_message, latest.created_at AS last_message_at
         FROM conversations c
         JOIN users student ON student.id=c.student_user_id
         LEFT JOIN users parent ON parent.id=c.parent_user_id
         LEFT JOIN LATERAL (
           SELECT body, created_at FROM conversation_messages
            WHERE conversation_id=c.id
            ORDER BY created_at DESC LIMIT 1
         ) latest ON TRUE
        WHERE c.conversation_type IN ('warden_student','warden_parent','parent_staff') AND c.staff_user_id=$1
        ORDER BY COALESCE(latest.created_at,c.updated_at) DESC`,
      [req.user.id],
    );
    res.json(r.rows);
  });

  app.get("/api/warden/chat-contacts", requireAuth, requireRole("warden"), async (req, res) => {
    const r = await pool.query(
      `WITH residents AS (
         SELECT b.user_id AS student_id,student.name AS student_name,r.floor_label,r.room_number,b.bed_number
           FROM bookings b JOIN warden_assignments wa ON wa.hostel_id=b.hostel_id
           JOIN users student ON student.id=b.user_id LEFT JOIN rooms r ON r.id=b.room_id
          WHERE wa.warden_user_id=$1 AND b.status IN ('pending','confirmed')
       )
       SELECT student_id,student_name AS name,student_name,'student' AS recipient_type,student_id AS recipient_id,floor_label,room_number,bed_number FROM residents
       UNION ALL
       SELECT r.student_id,parent.name,r.student_name,'parent',parent.id,r.floor_label,r.room_number,r.bed_number
         FROM residents r JOIN parent_student_links link ON link.student_user_id=r.student_id AND link.status='active'
         JOIN users parent ON parent.id=link.parent_user_id
       ORDER BY recipient_type,name`,
      [req.user.id],
    );
    res.json(r.rows);
  });

  async function wardenConversation(conversationId, wardenId) {
    const r = await pool.query(
      `SELECT * FROM conversations
        WHERE id=$1 AND conversation_type IN ('warden_student','warden_parent','parent_staff') AND staff_user_id=$2`,
      [conversationId, wardenId],
    );
    return r.rowCount ? r.rows[0] : null;
  }

  app.get("/api/warden/conversations/:id/messages", requireAuth, requireRole("warden"), async (req, res) => {
    const c = await wardenConversation(Number(req.params.id), req.user.id);
    if (!c) return res.status(404).json({ error: "Conversation not found" });
    const r = await pool.query(
      `SELECT m.*, sender_user_id=$2 AS is_mine, m.deleted_for_everyone_at IS NOT NULL AS deleted_for_everyone,
              COALESCE((SELECT json_agg(json_build_object('id',a.id,'original_filename',a.original_filename,'content_type',a.content_type,'byte_size',a.byte_size,'created_at',a.created_at) ORDER BY a.created_at)
                          FROM conversation_message_attachments a WHERE a.message_id=m.id),'[]'::json) AS attachments
         FROM conversation_messages m
        WHERE conversation_id=$1 AND NOT EXISTS (SELECT 1 FROM conversation_message_user_deletions d WHERE d.message_id=m.id AND d.user_id=$2)
        ORDER BY created_at`,
      [c.id, req.user.id],
    );
    res.json(r.rows);
  });

  app.post("/api/warden/conversations/:id/messages", requireAuth, requireRole("warden"), async (req, res) => {
    const c = await wardenConversation(Number(req.params.id), req.user.id);
    const voice = voicePayload(req.body);
    const body = String(req.body.message || (voice.audioData ? "Voice message" : "")).trim();
    if (!c) return res.status(404).json({ error: "Conversation not found" });
    if (!voice.valid || !body || body.length > 4000) return res.status(400).json({ error: "Message must be 1 to 4000 characters or a supported voice recording" });
    const r = await pool.query(
      `INSERT INTO conversation_messages (conversation_id,sender_user_id,body,audio_data,audio_mime)
       VALUES ($1,$2,$3,$4,$5) RETURNING *`,
      [c.id, req.user.id, body, voice.audioData, voice.audioData ? voice.audioMime : null],
    );
    await pool.query("UPDATE conversations SET updated_at=NOW() WHERE id=$1", [c.id]);
    publishRealtime(c.conversation_type === 'warden_parent'
      ? [c.parent_user_id, c.staff_user_id]
      : [c.student_user_id, c.staff_user_id], "message.created", { message: r.rows[0] });
    res.status(201).json({ message: { ...r.rows[0], is_mine: true } });
  });

  app.get("/api/conversations", requireAuth, requireRole("parent", "student", "owner", "warden"), async (req, res) => {
    const r = await pool.query(
      `SELECT c.* FROM conversations c
        WHERE c.parent_user_id=$1 OR c.staff_user_id=$1
           OR (c.student_user_id=$1 AND c.conversation_type IN ('parent_student','warden_student'))
        ORDER BY c.updated_at DESC`,
      [req.user.id],
    );
    res.json({ conversations: r.rows });
  });
  app.get("/api/messaging/stream", requireAuth, requireRole("parent", "student", "owner", "warden"), (req, res) => {
    res.status(200).set({
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    });
    res.flushHeaders();
    const userId = Number(req.user.id);
    const clients = realtimeClients.get(userId) || new Set();
    clients.add(res); realtimeClients.set(userId, clients);
    res.write("event: ready\ndata: {}\n\n");
    const heartbeat = setInterval(() => res.write(": keepalive\n\n"), 25000);
    req.on("close", () => {
      clearInterval(heartbeat); clients.delete(res);
      if (!clients.size) realtimeClients.delete(userId);
    });
  });
  app.get("/api/conversations/:id/messages", requireAuth, async (req, res) => {
    const c = await participant(Number(req.params.id), req.user);
    if (!c) return res.status(404).json({ error: "Conversation not found" });
    const r = await pool.query("SELECT m.*,u.name AS sender_name,m.sender_user_id=$2 AS is_mine,m.deleted_for_everyone_at IS NOT NULL AS deleted_for_everyone,COALESCE((SELECT json_agg(json_build_object('id',a.id,'original_filename',a.original_filename,'content_type',a.content_type,'byte_size',a.byte_size,'created_at',a.created_at) ORDER BY a.created_at) FROM conversation_message_attachments a WHERE a.message_id=m.id),'[]'::json) AS attachments FROM conversation_messages m JOIN users u ON u.id=m.sender_user_id WHERE m.conversation_id=$1 AND NOT EXISTS (SELECT 1 FROM conversation_message_user_deletions d WHERE d.message_id=m.id AND d.user_id=$2) ORDER BY m.created_at", [c.id, req.user.id]);
    res.json({ messages: r.rows });
  });

  app.post("/api/conversations/:id/handover", requireAuth, requireRole("owner", "warden"), async (req, res) => {
    const id = Number(req.params.id), nextStaffId = Number(req.body.next_staff_user_id), reason = String(req.body.reason || "").trim();
    if (!isValidInt(id) || !isValidInt(nextStaffId) || !reason || reason.length > 2000) return res.status(400).json({ error: "next_staff_user_id and a reason up to 2000 characters are required" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const current = await client.query("SELECT * FROM conversations WHERE id=$1 AND conversation_type='parent_staff' FOR UPDATE", [id]);
      if (!current.rowCount || Number(current.rows[0].staff_user_id) !== Number(req.user.id)) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Staff conversation not found" }); }
      if (Number(current.rows[0].staff_user_id) === nextStaffId) { await client.query("ROLLBACK"); return res.status(409).json({ error: "Conversation is already assigned to this staff member" }); }
      const staff = await client.query("SELECT role FROM users WHERE id=$1", [nextStaffId]);
      const eligible = staff.rowCount && (staff.rows[0].role === "owner" ? await ownerHasHostel(client, nextStaffId, current.rows[0].hostel_id) : staff.rows[0].role === "warden" ? await wardenHasHostel(client, nextStaffId, current.rows[0].hostel_id) : false);
      if (!eligible) { await client.query("ROLLBACK"); return res.status(404).json({ error: "Eligible hostel staff member not found" }); }
      const updated = await client.query("UPDATE conversations SET staff_user_id=$1,updated_at=NOW() WHERE id=$2 RETURNING *", [nextStaffId, id]);
      await client.query("INSERT INTO conversation_staff_handovers (conversation_id,previous_staff_user_id,next_staff_user_id,handed_over_by_user_id,reason) VALUES ($1,$2,$3,$4,$5)", [id, req.user.id, nextStaffId, req.user.id, reason]);
      await client.query("COMMIT"); res.json({ conversation: updated.rows[0] });
    } catch (error) { await client.query("ROLLBACK"); if (error.code === "23505") return res.status(409).json({ error: "Target staff member already has this conversation" }); res.status(500).json({ error: "Failed to hand over conversation" }); }
    finally { client.release(); }
  });
  app.post("/api/conversations/:id/messages", requireAuth, async (req, res) => {
    const c = await participant(Number(req.params.id), req.user);
    const voice = voicePayload(req.body);
    const body = String(req.body.body || (voice.audioData ? "Voice message" : "")).trim();
    if (!c) return res.status(404).json({ error: "Conversation not found" });
    if (!voice.valid || !body || body.length > 4000) return res.status(400).json({ error: "Message must be 1 to 4000 characters or a supported voice recording" });
    const r = await pool.query("INSERT INTO conversation_messages (conversation_id,sender_user_id,body,audio_data,audio_mime) VALUES ($1,$2,$3,$4,$5) RETURNING *", [c.id, req.user.id, body, voice.audioData, voice.audioData ? voice.audioMime : null]);
    await pool.query("UPDATE conversations SET updated_at=NOW() WHERE id=$1", [c.id]);
    publishRealtime(
      c.conversation_type === 'warden_parent' || c.conversation_type === 'parent_staff'
        ? [c.parent_user_id, c.staff_user_id]
        : c.conversation_type === 'warden_student'
          ? [c.student_user_id, c.staff_user_id]
          : [c.parent_user_id, c.student_user_id, c.staff_user_id],
      "message.created",
      { message: r.rows[0] },
    );
    res.status(201).json({ message: r.rows[0] });
  });

  app.delete("/api/conversation-messages/:id", requireAuth, async (req, res) => {
    const messageId = Number(req.params.id);
    const scope = String(req.query.scope || req.body?.scope || 'me');
    if (!isValidInt(messageId) || !['me', 'everyone'].includes(scope)) return res.status(400).json({ error: "scope must be me or everyone" });
    const message = await messageForParticipant(messageId, req.user);
    if (!message) return res.status(404).json({ error: "Message not found" });
    if (scope === 'everyone') {
      if (Number(message.sender_user_id) !== Number(req.user.id)) return res.status(403).json({ error: "Only the sender can delete a message for everyone" });
      const updated = await pool.query("UPDATE conversation_messages SET deleted_for_everyone_at=COALESCE(deleted_for_everyone_at,NOW()),deleted_for_everyone_by=COALESCE(deleted_for_everyone_by,$2) WHERE id=$1 RETURNING *", [messageId, req.user.id]);
      const c = await pool.query("SELECT * FROM conversations WHERE id=$1", [message.conversation_id]);
      if (c.rowCount) {
        const conversation = c.rows[0];
        const recipients = conversation.conversation_type === 'parent_student' ? [conversation.parent_user_id, conversation.student_user_id] : conversation.conversation_type === 'warden_student' ? [conversation.student_user_id, conversation.staff_user_id] : [conversation.parent_user_id, conversation.staff_user_id];
        publishRealtime(recipients, 'message.deleted', { message_id: messageId, scope: 'everyone' });
      }
      return res.json({ message: updated.rows[0], scope: 'everyone' });
    }
    await pool.query("INSERT INTO conversation_message_user_deletions(message_id,user_id) VALUES($1,$2) ON CONFLICT DO NOTHING", [messageId, req.user.id]);
    res.json({ message_id: messageId, scope: 'me' });
  });

  async function storeMessageAttachment({ messageId, userId, filename, contentType, base64, hostelChat = false }) {
    const fail = (status, message) => Object.assign(new Error(message), { status });
    if (!isValidInt(messageId) || !filename || filename.length > 255 || /[\r\n]/.test(filename) || !MESSAGE_ATTACHMENT_TYPES.has(contentType) || !validBase64(base64)) {
      throw fail(400, "Choose a supported document, photo, video, or audio file.");
    }
    const bytes = Buffer.from(base64, "base64");
    if (!bytes.length || bytes.length > MAX_MESSAGE_ATTACHMENT_BYTES) throw fail(413, "Each attachment must be 10 MiB or smaller.");
    if (!matchesDeclaredAttachmentType(bytes, contentType)) throw fail(400, "This file does not match its file type.");
    const key = documentStorage.createKey("message_attachment", messageId);
    const checksum = crypto.createHash("sha256").update(bytes).digest("hex");
    const attachmentsTable = hostelChat ? "student_hostel_chat_message_attachments" : "conversation_message_attachments";
    const auditTable = hostelChat ? "student_hostel_chat_message_attachment_audit_events" : "conversation_message_attachment_audit_events";
    try {
      await documentStorage.save(key, bytes);
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        const saved = await client.query(`INSERT INTO ${attachmentsTable} (message_id,uploaded_by_user_id,storage_provider,storage_key,checksum,original_filename,content_type,byte_size) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) RETURNING *`, [messageId, userId, documentStorage.provider, key, checksum, filename, contentType, bytes.length]);
        await client.query(`INSERT INTO ${auditTable} (attachment_id,event_type,actor_user_id) VALUES ($1,'uploaded',$2)`, [saved.rows[0].id, userId]);
        await client.query("COMMIT");
        return attachmentResponse(saved.rows[0]);
      } catch (error) { await client.query("ROLLBACK"); throw error; } finally { client.release(); }
    } catch (error) {
      await documentStorage.remove(key);
      if (error.status) throw error;
      throw fail(500, "Failed to store message attachment.");
    }
  }

  app.post("/api/conversation-messages/:id/attachments", requireAuth, async (req, res) => {
    const messageId = Number(req.params.id);
    const message = await messageForParticipant(messageId, req.user);
    if (!message || Number(message.sender_user_id) !== Number(req.user.id)) return res.status(404).json({ error: "Message not found" });
    try {
      const attachment = await storeMessageAttachment({ messageId, userId: req.user.id, filename: String(req.body.filename || ""), contentType: req.body.content_type, base64: req.body.content_base64 });
      res.status(201).json({ attachment });
    } catch (error) { res.status(error.status || 500).json({ error: error.message || "Failed to store message attachment." }); }
  });

  app.post("/api/student/hostel-chat-messages/:id/attachments", requireAuth, requireRole("student"), async (req, res) => {
    const messageId = Number(req.params.id);
    const message = await pool.query("SELECT * FROM student_hostel_chat_messages WHERE id=$1 AND channel='roommates' AND sender_user_id=$2", [messageId, req.user.id]);
    if (!message.rowCount) return res.status(404).json({ error: "Message not found" });
    const membership = await pool.query("SELECT 1 FROM bookings WHERE user_id=$1 AND hostel_id=$2 AND status='confirmed' LIMIT 1", [req.user.id, message.rows[0].hostel_id]);
    if (!membership.rowCount) return res.status(403).json({ error: "Confirmed hostel membership is required" });
    try {
      const attachment = await storeMessageAttachment({ messageId, userId: req.user.id, filename: String(req.body.filename || ""), contentType: req.body.content_type, base64: req.body.content_base64, hostelChat: true });
      res.status(201).json({ attachment });
    } catch (error) { res.status(error.status || 500).json({ error: error.message || "Failed to store message attachment." }); }
  });
  app.get("/api/conversation-messages/:id/attachments", requireAuth, async (req, res) => {
    const message = await messageForParticipant(Number(req.params.id), req.user);
    if (!message) return res.status(404).json({ error: "Message not found" });
    const r = await pool.query("SELECT * FROM conversation_message_attachments WHERE message_id=$1 ORDER BY created_at", [message.id]);
    res.json({ attachments: r.rows.map(attachmentResponse) });
  });
  app.get("/api/student/hostel-chat-messages/:id/attachments", requireAuth, requireRole("student"), async (req, res) => {
    const message = await pool.query("SELECT * FROM student_hostel_chat_messages WHERE id=$1 AND channel='roommates'", [Number(req.params.id)]);
    if (!message.rowCount) return res.status(404).json({ error: "Message not found" });
    const membership = await pool.query("SELECT 1 FROM bookings WHERE user_id=$1 AND hostel_id=$2 AND status='confirmed' LIMIT 1", [req.user.id, message.rows[0].hostel_id]);
    if (!membership.rowCount) return res.status(404).json({ error: "Message not found" });
    const r = await pool.query("SELECT * FROM student_hostel_chat_message_attachments WHERE message_id=$1 ORDER BY created_at", [message.rows[0].id]);
    res.json({ attachments: r.rows.map(attachmentResponse) });
  });
  app.get("/api/message-attachments/:id/download", requireAuth, async (req, res) => {
    const id = Number(req.params.id);
    const r = await pool.query("SELECT a.*,c.parent_user_id,c.student_user_id,c.staff_user_id FROM conversation_message_attachments a JOIN conversation_messages m ON m.id=a.message_id JOIN conversations c ON c.id=m.conversation_id WHERE a.id=$1", [id]);
    if (!r.rowCount) return res.status(404).json({ error: "Attachment not found" });
    const attachment = r.rows[0];
    if (![attachment.parent_user_id, attachment.student_user_id, attachment.staff_user_id].map(Number).includes(Number(req.user.id)) || !await documentStorage.exists(attachment.storage_key)) return res.status(404).json({ error: "Attachment not found" });
    await pool.query("INSERT INTO conversation_message_attachment_audit_events (attachment_id,event_type,actor_user_id) VALUES ($1,'downloaded',$2)", [id, req.user.id]);
    res.type(attachment.content_type); res.attachment(safeDownloadName(attachment.original_filename));
    documentStorage.createReadStream(attachment.storage_key).on("error", () => res.destroy()).pipe(res);
  });
  app.get("/api/hostel-message-attachments/:id/download", requireAuth, requireRole("student"), async (req, res) => {
    const id = Number(req.params.id);
    const r = await pool.query("SELECT a.*,m.hostel_id FROM student_hostel_chat_message_attachments a JOIN student_hostel_chat_messages m ON m.id=a.message_id WHERE a.id=$1 AND m.channel='roommates'", [id]);
    if (!r.rowCount) return res.status(404).json({ error: "Attachment not found" });
    const attachment = r.rows[0];
    const membership = await pool.query("SELECT 1 FROM bookings WHERE user_id=$1 AND hostel_id=$2 AND status='confirmed' LIMIT 1", [req.user.id, attachment.hostel_id]);
    if (!membership.rowCount || !await documentStorage.exists(attachment.storage_key)) return res.status(404).json({ error: "Attachment not found" });
    await pool.query("INSERT INTO student_hostel_chat_message_attachment_audit_events (attachment_id,event_type,actor_user_id) VALUES ($1,'downloaded',$2)", [id, req.user.id]);
    res.type(attachment.content_type); res.attachment(safeDownloadName(attachment.original_filename));
    documentStorage.createReadStream(attachment.storage_key).on("error", () => res.destroy()).pipe(res);
  });

  app.post("/api/conversation-messages/:id/read", requireAuth, async (req, res) => {
    const m = await messageForParticipant(Number(req.params.id), req.user);
    if (!m) return res.status(404).json({ error: "Message not found" });
    if (Number(m.sender_user_id) === Number(req.user.id)) return res.status(409).json({ error: "Sender cannot mark their own message read" });
    const r = await pool.query("UPDATE conversation_messages SET read_at=COALESCE(read_at,NOW()) WHERE id=$1 RETURNING *", [m.id]); res.json({ message: r.rows[0] });
  });
  app.post("/api/conversation-messages/:id/reports", requireAuth, async (req, res) => {
    const id = Number(req.params.id), reason = String(req.body.reason || ""), details = String(req.body.details || "").trim();
    if (!isValidInt(id) || !["harassment", "spam", "safety", "other"].includes(reason) || details.length > 2000) return res.status(400).json({ error: "Valid reason and details up to 2000 characters are required" });
    const message = await messageForParticipant(id, req.user);
    if (!message) return res.status(404).json({ error: "Message not found" });
    if (Number(message.sender_user_id) === Number(req.user.id)) return res.status(409).json({ error: "Senders cannot report their own messages" });
    try { const r = await pool.query("INSERT INTO conversation_message_reports (message_id,reporter_user_id,reason,details) VALUES ($1,$2,$3,$4) RETURNING *", [id, req.user.id, reason, details || null]); res.status(201).json({ report: r.rows[0] }); }
    catch (error) { if (error.code === "23505") return res.status(409).json({ error: "You have already reported this message" }); res.status(500).json({ error: "Failed to report message" }); }
  });
  app.get("/api/admin/message-reports", requireAuth, requireRole("admin"), async (req, res) => {
    const status = req.query.status || null;
    if (status && !["open", "reviewed", "dismissed"].includes(status)) return res.status(400).json({ error: "Invalid report status" });
    const r = await pool.query("SELECT r.*,m.body,m.conversation_id,m.sender_user_id FROM conversation_message_reports r JOIN conversation_messages m ON m.id=r.message_id WHERE ($1::varchar IS NULL OR r.status=$1) ORDER BY r.created_at DESC", [status]); res.json({ reports: r.rows });
  });
  app.patch("/api/admin/message-reports/:id", requireAuth, requireRole("admin"), async (req, res) => {
    const id = Number(req.params.id), status = String(req.body.status || ""), note = String(req.body.review_note || "").trim();
    if (!isValidInt(id) || !["reviewed", "dismissed"].includes(status) || !note || note.length > 2000) return res.status(400).json({ error: "Valid status and review_note are required" });
    const r = await pool.query("UPDATE conversation_message_reports SET status=$1,review_note=$2,reviewed_by_user_id=$3,reviewed_at=NOW() WHERE id=$4 AND status='open' RETURNING *", [status, note, req.user.id, id]);
    if (!r.rowCount) return res.status(404).json({ error: "Open report not found" }); res.json({ report: r.rows[0] });
  });
}
module.exports = { registerMessagingRoutes };
