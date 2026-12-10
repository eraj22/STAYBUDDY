const crypto = require("node:crypto");
const path = require("node:path");
const reasoning = require("./chat_reasoning");
const { registerChatSupportRoutes } = require("./chat_support_routes");
const roleAssistant = require("./role_assistant");
const scope = require("./chat_scope");
const agent = require("./assistant_agent");
const routeCatalog = require("./route_catalog");
const appGuide = require("./app_guide");
const nameCheck = require("./name_check");

function cleanText(value, maximum = 4000) {
  return String(value || "").trim().slice(0, maximum);
}

const detectLanguage = reasoning.languageFor;
const detectIntent = reasoning.intentFor;
const validSessionId = id => /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id);

function actionSuggestions(intent, role) {
  if (role === "warden") {
    const staffActions = {
      booking: [{ type: "navigate", target: "warden_bookings", label: "Review hostel bookings" }],
      fees: [{ type: "navigate", target: "warden_fee_receipts", label: "Review fee receipts" }],
      complaint_status: [{ type: "navigate", target: "warden_complaints", label: "Review complaints" }],
      attendance: [{ type: "navigate", target: "warden_attendance", label: "Open hostel attendance" }],
    };
    return staffActions[intent] || [];
  }
  if (role === "owner") {
    const ownerActions = {
      booking: [{ type: "navigate", target: "owner_bookings", label: "Review hostel bookings" }],
      fees: [{ type: "navigate", target: "owner_fees", label: "Review fee operations" }],
      complaint_status: [{ type: "navigate", target: "owner_complaints", label: "Review complaints" }],
      attendance: [{ type: "navigate", target: "owner_attendance", label: "Open attendance settings" }],
    };
    return ownerActions[intent] || [];
  }
  const actions = {
    booking: [{ type: "navigate", target: "hostel_search", label: "Search hostels" }, { type: "navigate", target: "my_bookings", label: "View my bookings" }],
    hostel_search: [{ type: "navigate", target: "hostel_search", label: "Open hostel search" }],
    fees: [{ type: "navigate", target: role === "parent" ? "parent_fees" : "my_fees", label: "View fee records" }],
    complaint_status: [{ type: "navigate", target: "complaints", label: "View complaints" }],
    attendance: [{ type: "navigate", target: role === "parent" ? "parent_attendance" : "attendance_qr", label: "Open attendance" }],
    cancellation: [{ type: "navigate", target: "my_bookings", label: "Review booking" }],
  };
  let result = actions[intent] || [];
  if (role === "parent") result = result.filter(a => !["my_bookings","complaints","attendance_qr"].includes(a.target));
  if (role === "guest") result = result.map(a => ["my_bookings","my_fees","complaints","attendance_qr"].includes(a.target) ? {type:"navigate",target:"login",label:"Sign in to view your records"} : a);
  return result;
}

async function retrieveKnowledge(pool, query, role, limit = 6, intent = "general_support") {
  if (intent === "general_knowledge") return [];
  const tokens = reasoning.retrievalTokens(query);
  const categories = reasoning.CATEGORIES[intent] || [];
  if (!tokens.length && !categories.length) return [];
  const result = await pool.query(
    `WITH matches AS (
       SELECT c.id AS chunk_id,c.content,d.id AS document_id,d.slug,d.title,d.category,d.source_kind,d.source_reference,d.version,d.reviewed_at,
         (SELECT COUNT(*)::float FROM unnest($2::text[]) term
          WHERE to_tsvector('english',d.title) @@ plainto_tsquery('english',term)
             OR position(term in lower(d.title))>0) AS title_hits,
         (SELECT COUNT(*)::float FROM unnest($2::text[]) term
          WHERE to_tsvector('english',c.content) @@ plainto_tsquery('english',term)
             OR position(term in lower(c.content))>0) AS content_hits
       FROM chatbot_knowledge_chunks c JOIN chatbot_knowledge_documents d ON d.id=c.document_id
       WHERE d.active AND ('all'=ANY(d.audience) OR $1=ANY(d.audience))
     ), scored AS (
       SELECT *, title_hits+content_hits AS hits,
         (title_hits*4+content_hits+CASE WHEN category=ANY($3::text[]) THEN 0.5 ELSE 0 END)::float AS score
       FROM matches
     ), candidates AS (
       SELECT *, ROW_NUMBER() OVER (PARTITION BY document_id ORDER BY score DESC,chunk_id) AS document_rank
       FROM scored
       WHERE hits>0 OR (category=ANY($3::text[]) AND NOT EXISTS (SELECT 1 FROM scored WHERE hits>0))
     ) SELECT chunk_id,content,document_id,slug,title,category,source_kind,source_reference,version,reviewed_at,hits,score
       FROM candidates WHERE document_rank<=2
       ORDER BY score DESC,reviewed_at DESC,chunk_id LIMIT $4`,
    [role,tokens,categories,limit]);
  return result.rows;
}

async function buildStudentContext(pool, userId, intent, message = "") {
  const context = [];
  // A compact summary of the student's own stay so personal questions such as
  // "what is my room?" or "do I owe rent?" can be answered for any intent.
  const stay = await pool.query(
    `SELECT h.id AS hostel_id,h.name AS hostel_name,h.city,r.floor_label,r.room_number,b.bed_number,b.status AS booking_status,b.check_in,b.check_out,
            (SELECT COALESCE(SUM((CASE WHEN i.status='paid' THEN 0 ELSE GREATEST(i.amount-COALESCE((SELECT SUM(amount) FROM fee_receipt_allocations WHERE invoice_id=i.id),0)-COALESCE((SELECT SUM(amount) FROM warden_cash_fee_payments WHERE invoice_id=i.id AND voided_at IS NULL),0),0) END)),0)
               FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id
              WHERE a.student_user_id=b.user_id AND i.status NOT IN ('paid','cancelled','void')) AS outstanding_rent_pkr,
            (SELECT COUNT(*)::int FROM complaints c WHERE c.user_id=b.user_id AND c.status NOT IN ('resolved','closed')) AS open_complaints
       FROM bookings b JOIN hostels h ON h.id=b.hostel_id LEFT JOIN rooms r ON r.id=b.room_id
      WHERE b.user_id=$1 AND b.status IN ('confirmed','pending')
      ORDER BY (b.status='confirmed') DESC,b.created_at DESC LIMIT 3`, [userId]);
  context.push({ type: "my_stay", records: stay.rows });
  if (["booking", "cancellation"].includes(intent)) {
    const bookings = await pool.query(
      `SELECT b.id,b.status,b.check_in,b.check_out,b.expires_at,b.price_snapshot,b.currency,h.id AS hostel_id,h.name AS hostel_name
       FROM bookings b JOIN hostels h ON h.id=b.hostel_id WHERE b.user_id=$1 ORDER BY b.created_at DESC LIMIT 5`,
      [userId]
    );
    context.push({ type: "bookings", records: bookings.rows });
  }
  if (intent === "fees") {
    const fees = await pool.query(
      `SELECT i.id,i.amount,i.currency,to_char(i.due_date,'DD Mon YYYY') AS due_date,i.status,COALESCE(p.paid_amount,0) AS paid_amount,(i.amount-COALESCE(p.paid_amount,0)) AS balance,h.name AS hostel_name
       FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id
       JOIN hostel_fee_schedules s ON s.id=a.schedule_id JOIN hostels h ON h.id=s.hostel_id
       LEFT JOIN LATERAL (SELECT SUM(amount) AS paid_amount FROM fee_receipt_allocations WHERE invoice_id=i.id) p ON true
       WHERE a.student_user_id=$1 ORDER BY i.due_date DESC LIMIT 10`, [userId]
    );
    context.push({ type: "fees", records: fees.rows });
  }
  if (intent === "complaint_status") {
    const complaints = await pool.query(`SELECT c.id,c.category,c.severity,c.status,c.created_at,c.resolved_at,
      COALESCE((SELECT jsonb_agg(jsonb_build_object('status',sh.next_status,'at',sh.changed_at) ORDER BY sh.changed_at,sh.id)
        FROM complaint_status_history sh WHERE sh.complaint_id=c.id),'[]'::jsonb) AS timeline,
      (SELECT safe_resolution_summary FROM complaint_resolution_records WHERE complaint_id=c.id) AS resolution,
      COALESCE((SELECT jsonb_agg(jsonb_build_object('content',cm.content,'at',cm.created_at) ORDER BY cm.created_at)
        FROM chatbot_complaint_comments cm WHERE cm.complaint_id=c.id),'[]'::jsonb) AS comments
      FROM complaints c WHERE c.user_id=$1 ORDER BY c.created_at DESC LIMIT 10`, [userId]);
    context.push({ type: "complaints", records: complaints.rows });
  }
  // Also load attendance when a mixed question mentions it ("room, rent and attendance").
  if (intent === "attendance" || /\b(attendance|gate|scans?)\b/i.test(message)) {
    const attendance = await pool.query(
      `SELECT e.id,CASE COALESCE(c.corrected_direction,e.direction) WHEN 'in' THEN 'entered the hostel' WHEN 'out' THEN 'left the hostel' ELSE COALESCE(c.corrected_direction,e.direction) END AS event,to_char(COALESCE(c.corrected_occurred_at,e.occurred_at) AT TIME ZONE 'Asia/Karachi','Dy DD Mon YYYY, HH12:MI AM') AS time_pakistan,e.source,e.entry_point,h.name AS hostel_name
       FROM attendance_events e JOIN hostels h ON h.id=e.hostel_id
       LEFT JOIN LATERAL (SELECT * FROM attendance_corrections ac WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC,ac.id DESC LIMIT 1)c ON true
       WHERE e.student_user_id=$1 ORDER BY COALESCE(c.corrected_occurred_at,e.occurred_at) DESC,e.id DESC LIMIT 10`, [userId]
    );
    context.push({ type: "attendance", records: attendance.rows });
  }
  context.push(...await roleAssistant.studentExtraContext(pool, userId, message, intent));
  return context;
}

async function buildParentContext(pool, userId, intent) {
  const children = await pool.query("SELECT u.id,u.name FROM parent_student_links l JOIN users u ON u.id=l.student_user_id WHERE l.parent_user_id=$1 AND l.status='active' ORDER BY u.name", [userId]);
  const childIds = children.rows.map((row) => row.id);
  const context = [{ type: "linked_children", records: children.rows }];
  if (!childIds.length) return context;
  if (["booking", "cancellation"].includes(intent)) {
    const bookings = await pool.query("SELECT b.id,b.user_id AS student_id,u.name AS student_name,b.status,b.check_in,b.check_out,h.name AS hostel_name FROM bookings b JOIN users u ON u.id=b.user_id JOIN hostels h ON h.id=b.hostel_id WHERE b.user_id=ANY($1::int[]) ORDER BY b.created_at DESC LIMIT 10", [childIds]);
    context.push({ type: "child_bookings", records: bookings.rows });
  }
  if (intent === "fees") {
    const fees = await pool.query(`SELECT a.student_user_id AS student_id,u.name AS student_name,i.id,i.amount,i.currency,to_char(i.due_date,'DD Mon YYYY') AS due_date,i.status,COALESCE(p.paid_amount,0) AS paid_amount,(i.amount-COALESCE(p.paid_amount,0)) AS balance,h.name AS hostel_name FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id JOIN hostel_fee_schedules s ON s.id=a.schedule_id JOIN hostels h ON h.id=s.hostel_id JOIN users u ON u.id=a.student_user_id LEFT JOIN LATERAL (SELECT SUM(amount) AS paid_amount FROM fee_receipt_allocations WHERE invoice_id=i.id) p ON true WHERE a.student_user_id=ANY($1::int[]) ORDER BY i.due_date DESC LIMIT 20`, [childIds]);
    context.push({ type: "child_fees", records: fees.rows });
  }
  if (intent === "attendance") {
    const attendance = await pool.query(`SELECT DISTINCT ON(e.student_user_id) e.student_user_id AS student_id,u.name AS student_name,CASE COALESCE(c.corrected_direction,e.direction) WHEN 'in' THEN 'entered the hostel' WHEN 'out' THEN 'left the hostel' ELSE COALESCE(c.corrected_direction,e.direction) END AS event,to_char(COALESCE(c.corrected_occurred_at,e.occurred_at) AT TIME ZONE 'Asia/Karachi','Dy DD Mon YYYY, HH12:MI AM') AS time_pakistan,e.source,h.name AS hostel_name FROM attendance_events e JOIN users u ON u.id=e.student_user_id JOIN hostels h ON h.id=e.hostel_id LEFT JOIN LATERAL(SELECT * FROM attendance_corrections ac WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC,ac.id DESC LIMIT 1)c ON true WHERE e.student_user_id=ANY($1::int[]) ORDER BY e.student_user_id,COALESCE(c.corrected_occurred_at,e.occurred_at) DESC,e.id DESC`, [childIds]);
    context.push({ type: "child_attendance", records: attendance.rows });
  }
  return context;
}

async function buildWardenContext(pool, userId, intent, message = "") {
  const assigned = await pool.query(`SELECT h.id,h.name,h.city,h.rules,s.earliest_exit_time,s.curfew_time,
      s.grace_minutes,s.escalation_minutes,s.enabled AS attendance_policy_enabled
    FROM warden_assignments wa JOIN hostels h ON h.id=wa.hostel_id
    LEFT JOIN hostel_attendance_settings s ON s.hostel_id=h.id
    WHERE wa.warden_user_id=$1`, [userId]);
  const context = [{ type: "warden_hostel", records: assigned.rows }];
  if (!assigned.rowCount) return context;
  const hostelId = assigned.rows[0].id;
  // 10.39: the warden assistant always knows the hostel's current numbers.
  const safe = (promise, fallback) => promise.then(r => r.rows).catch(() => fallback);
  const [overview] = await safe(pool.query(`SELECT
      (SELECT COUNT(*)::int FROM bookings WHERE hostel_id=$1 AND status='confirmed') AS residents,
      (SELECT COUNT(*)::int FROM bookings WHERE hostel_id=$1 AND status='pending') AS pending_bookings,
      (SELECT COUNT(*)::int FROM complaints WHERE hostel_id=$1 AND status NOT IN ('resolved','closed')) AS open_complaints,
      (SELECT COALESCE(SUM(GREATEST(available_capacity,0)),0)::int FROM rooms WHERE hostel_id=$1) AS free_beds,
      (SELECT COALESCE(SUM(capacity),0)::int FROM rooms WHERE hostel_id=$1) AS total_beds,
      (SELECT COUNT(*)::int FROM hostel_leave_requests WHERE hostel_id=$1 AND status='pending') AS pending_leave_requests,
      (SELECT COUNT(*)::int FROM student_room_change_requests WHERE hostel_id=$1 AND status='pending') AS pending_room_change_requests,
      (SELECT COUNT(*)::int FROM emergency_incidents WHERE hostel_id=$1 AND status IN ('active','acknowledged')) AS open_emergencies`, [hostelId]), [{}]);
  context.push({ type: "warden_hostel_overview", records: [overview || {}], note: "Live counts for the warden's own hostel." });
  const text = String(message || "");
  if (/\b(student|students|resident|residents|who lives|occupan\w*)\b/i.test(text)) {
    context.push({ type: "warden_residents", records: await safe(pool.query(`SELECT u.name AS student_name,r.room_number,b.bed_number
      FROM bookings b JOIN users u ON u.id=b.user_id LEFT JOIN rooms r ON r.id=b.room_id
      WHERE b.hostel_id=$1 AND b.status='confirmed' ORDER BY r.room_number NULLS LAST,u.name LIMIT 40`, [hostelId]), []) });
  }
  if (/\b(leave|leaving|move out)\b/i.test(text)) {
    context.push({ type: "warden_leave_requests", records: await safe(pool.query(`SELECT l.id,l.status,l.reason,l.created_at,u.name AS student_name
      FROM hostel_leave_requests l JOIN users u ON u.id=l.student_user_id WHERE l.hostel_id=$1 ORDER BY l.created_at DESC LIMIT 10`, [hostelId]), []) });
  }
  if (/\b(room change|bed change|change (?:of )?(?:room|bed)|move (?:room|bed))\b/i.test(text)) {
    context.push({ type: "warden_room_change_requests", records: await safe(pool.query(`SELECT q.id,q.status,q.reason,q.created_at,u.name AS student_name
      FROM student_room_change_requests q JOIN users u ON u.id=q.student_user_id WHERE q.hostel_id=$1 ORDER BY q.created_at DESC LIMIT 10`, [hostelId]), []) });
  }
  if (intent !== "complaint_status" && /\b(complain\w*|issue|problem)\b/i.test(text)) intent = "complaint_status";
  if (["booking", "cancellation"].includes(intent)) {
    const rows = await pool.query(`SELECT b.id,b.status,b.check_in,b.check_out,u.name AS student_name,
        r.room_number FROM bookings b JOIN users u ON u.id=b.user_id
        LEFT JOIN rooms r ON r.id=b.room_id WHERE b.hostel_id=$1 ORDER BY b.created_at DESC LIMIT 10`, [hostelId]);
    context.push({ type: "warden_bookings", records: rows.rows });
  }
  if (intent === "complaint_status") {
    const rows = await pool.query(`SELECT c.id,c.category,c.severity,c.priority,c.status,c.created_at,
        u.name AS student_name FROM complaints c JOIN users u ON u.id=c.user_id
        WHERE c.hostel_id=$1 ORDER BY (c.id=$2) DESC,c.created_at DESC LIMIT 10`,
      [hostelId, Number((text.match(/complaint\s*#?\s*(\d+)/i) || [])[1]) || 0]);
    context.push({ type: "warden_complaints", records: rows.rows, note: "A complaint the warden names by number is listed first." });
  }
  if (intent === "fees") {
    const rows = await pool.query(`SELECT r.id,r.amount,r.status,r.created_at,u.name AS student_name,
        to_char(i.due_date,'DD Mon YYYY') AS due_date FROM fee_receipt_submissions r JOIN users u ON u.id=r.student_user_id
        JOIN fee_invoices i ON i.id=r.invoice_id WHERE r.hostel_id=$1
        ORDER BY r.created_at DESC LIMIT 10`, [hostelId]);
    context.push({ type: "warden_fee_receipts", records: rows.rows });
  }
  if (intent === "attendance") {
    const summary = await pool.query(`WITH residents AS (
        SELECT b.user_id,MAX(s.checked_in_at) AS checked_in_at FROM bookings b JOIN booking_stays s ON s.booking_id=b.id
        WHERE b.hostel_id=$1 AND b.status='confirmed' AND s.checked_in_at IS NOT NULL AND s.checked_out_at IS NULL
        GROUP BY b.user_id
      ), latest AS (
        SELECT r.user_id,(SELECT COALESCE(c.corrected_direction,e.direction) FROM attendance_events e
          LEFT JOIN LATERAL (SELECT corrected_direction FROM attendance_corrections ac
            WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC,ac.id DESC LIMIT 1) c ON true
          WHERE e.hostel_id=$1 AND e.student_user_id=r.user_id AND e.occurred_at>=r.checked_in_at
          ORDER BY e.occurred_at DESC,e.id DESC LIMIT 1) AS direction
        FROM residents r
      ) SELECT COUNT(*)::int AS active_residents,
        COUNT(*) FILTER(WHERE direction='in')::int AS inside,
        COUNT(*) FILTER(WHERE direction='out')::int AS outside,
        COUNT(*) FILTER(WHERE direction IS NULL)::int AS unknown,
        (SELECT COUNT(*)::int FROM attendance_discipline_appeals WHERE hostel_id=$1 AND status='pending') AS pending_discipline_appeals
      FROM latest`, [hostelId]);
    context.push({ type: "warden_attendance_summary", records: summary.rows });
    const pending = await pool.query(`SELECT p.id,p.action_id,p.requested_at,a.action_type,u.name AS student_name
      FROM attendance_discipline_appeals p JOIN attendance_disciplinary_actions a ON a.id=p.action_id
      JOIN users u ON u.id=p.student_user_id WHERE p.hostel_id=$1 AND p.status='pending'
      ORDER BY p.requested_at DESC LIMIT 10`, [hostelId]);
    context.push({ type: "warden_pending_discipline_appeals", records: pending.rows });
    const events = await pool.query(`SELECT e.id,u.name AS student_name,
        CASE COALESCE(c.corrected_direction,e.direction) WHEN 'in' THEN 'entered the hostel' WHEN 'out' THEN 'left the hostel' ELSE COALESCE(c.corrected_direction,e.direction) END AS event,
        to_char(COALESCE(c.corrected_occurred_at,e.occurred_at) AT TIME ZONE 'Asia/Karachi','Dy DD Mon YYYY, HH12:MI AM') AS time_pakistan
      FROM attendance_events e JOIN users u ON u.id=e.student_user_id
      LEFT JOIN LATERAL (SELECT corrected_direction,corrected_occurred_at FROM attendance_corrections ac
        WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC,ac.id DESC LIMIT 1) c ON true
      WHERE e.hostel_id=$1 ORDER BY e.occurred_at DESC,e.id DESC LIMIT 10`, [hostelId]);
    context.push({ type: "warden_attendance_events", records: events.rows });
  }
  return context;
}

async function buildOwnerContext(pool, userId, intent, message = "") {
  const owned = await pool.query(`SELECT h.id,h.name,h.city,h.available_capacity,
      COALESCE(s.enabled,false) AS attendance_policy_enabled,s.earliest_exit_time,s.curfew_time
    FROM hostel_owners ho JOIN hostels h ON h.id=ho.hostel_id
    LEFT JOIN hostel_attendance_settings s ON s.hostel_id=h.id
    WHERE ho.owner_user_id=$1 ORDER BY h.id`, [userId]);
  const context = [{ type: "owner_hostels", records: owned.rows }];
  if (!owned.rowCount) return context;
  const hostelIds = owned.rows.map(row => row.id);
  if (intent === "attendance") {
    const summary = await pool.query(`WITH residents AS (
        SELECT b.hostel_id,b.user_id,MAX(s.checked_in_at) AS checked_in_at
        FROM bookings b JOIN booking_stays s ON s.booking_id=b.id
        WHERE b.hostel_id=ANY($1::int[]) AND b.status='confirmed'
          AND s.checked_in_at IS NOT NULL AND s.checked_out_at IS NULL
        GROUP BY b.hostel_id,b.user_id
      ), latest AS (
        SELECT r.hostel_id,r.user_id,(SELECT COALESCE(c.corrected_direction,e.direction)
          FROM attendance_events e LEFT JOIN LATERAL(
            SELECT corrected_direction FROM attendance_corrections ac WHERE ac.attendance_event_id=e.id
            ORDER BY ac.created_at DESC,ac.id DESC LIMIT 1) c ON true
          WHERE e.hostel_id=r.hostel_id AND e.student_user_id=r.user_id AND e.occurred_at>=r.checked_in_at
          ORDER BY e.occurred_at DESC,e.id DESC LIMIT 1) AS direction FROM residents r
      ) SELECT h.id AS hostel_id,h.name AS hostel_name,COUNT(latest.user_id)::int AS active_residents,
          COUNT(*) FILTER(WHERE latest.direction='in')::int AS inside,
          COUNT(*) FILTER(WHERE latest.direction='out')::int AS outside,
          COUNT(*) FILTER(WHERE latest.direction IS NULL)::int AS unknown
        FROM hostels h LEFT JOIN latest ON latest.hostel_id=h.id WHERE h.id=ANY($1::int[])
        GROUP BY h.id,h.name ORDER BY h.id`, [hostelIds]);
    context.push({ type: "owner_attendance_summary", records: summary.rows });
  }
  if (intent === "fees") {
    const summary = await pool.query(`SELECT h.id AS hostel_id,h.name AS hostel_name,COUNT(i.id)::int AS invoice_count,
        COALESCE(SUM(GREATEST(i.amount-COALESCE(a.paid_amount,0),0)),0) AS outstanding_balance
      FROM hostels h LEFT JOIN hostel_fee_schedules s ON s.hostel_id=h.id
      LEFT JOIN student_fee_assignments fa ON fa.schedule_id=s.id
      LEFT JOIN fee_invoices i ON i.assignment_id=fa.id AND i.status<>'cancelled'
      LEFT JOIN LATERAL(SELECT SUM(amount) AS paid_amount FROM fee_receipt_allocations WHERE invoice_id=i.id) a ON true
      WHERE h.id=ANY($1::int[]) GROUP BY h.id,h.name ORDER BY h.id`, [hostelIds]);
    context.push({ type: "owner_fee_summary", records: summary.rows });
  }
  if (intent === "booking") {
    const summary = await pool.query(`SELECT h.id AS hostel_id,h.name AS hostel_name,b.status,COUNT(*)::int AS count
      FROM hostels h LEFT JOIN bookings b ON b.hostel_id=h.id
      WHERE h.id=ANY($1::int[]) GROUP BY h.id,h.name,b.status ORDER BY h.id,b.status`, [hostelIds]);
    context.push({ type: "owner_booking_summary", records: summary.rows });
  }
  // Owner-only details: hostel live/paused status, pending bookings, rooms/beds,
  // students, wardens, unpaid rent and complaints (only what the message asks about).
  context.push(...await roleAssistant.ownerExtraContext(pool, hostelIds, message, intent));
  return context;
}

async function buildHostelContext(pool, filters) {
  const f=reasoning.safeFilters(filters);
  const result=await pool.query(
    `SELECT h.id,h.name,h.city,h.university,h.hostel_type,h.available_capacity,
       h.facilities,h.amenities,h.rules,'PKR' AS currency,
       (SELECT MIN(monthly_rent) FROM rooms WHERE hostel_id=h.id AND available_capacity>0) AS display_price,
       (SELECT COALESCE(jsonb_object_agg(room_type, monthly_rent), '{}'::jsonb)
          FROM (SELECT lower(room_type) AS room_type, MIN(monthly_rent) AS monthly_rent
                  FROM rooms WHERE hostel_id=h.id AND available_capacity>0 AND monthly_rent IS NOT NULL
                  GROUP BY lower(room_type)) available_room_prices) AS room_prices,
       CASE WHEN h.description LIKE '%Sample room prices for chatbot testing.%'
            THEN 'Example monthly rates for chatbot testing; confirm actual rates with hostel staff.'
            ELSE NULL END AS price_note,
       ROUND(AVG(r.overall_rating)::numeric,2) AS average_rating
     FROM hostels h LEFT JOIN reviews r ON r.hostel_id=h.id
     WHERE h.verified AND h.publication_status='published' AND h.available_capacity>0
       AND EXISTS(SELECT 1 FROM rooms rm WHERE rm.hostel_id=h.id AND rm.available_capacity>0
           AND ($1::numeric IS NULL OR rm.monthly_rent<=$1))
       AND ($2::text IS NULL OR position(lower($2) in lower(concat_ws(' ',h.name,h.city,h.university)))>0)
       AND ($3::text IS NULL OR
         ($3='girls' AND lower(h.hostel_type) IN ('girls','female','girls hostel')) OR
         ($3='boys' AND lower(h.hostel_type) IN ('boys','male','boys hostel')))
       AND NOT EXISTS(SELECT 1 FROM unnest($4::text[]) feature
         WHERE position(lower(feature) in lower(concat_ws(' ',h.amenities::text,h.facilities::text)))=0)
     GROUP BY h.id
     ORDER BY CASE WHEN $5='price' THEN (SELECT MIN(monthly_rent) FROM rooms WHERE hostel_id=h.id AND available_capacity>0) END ASC NULLS LAST,
       average_rating DESC NULLS LAST,display_price ASC NULLS LAST,h.id LIMIT 5`,
    [f.max_price,f.location,f.gender,f.amenities,f.sort]);
  return {type:"hostel_search",filters:f,records:result.rows,notes:"Only published verified listings. Prices PKR/month. Availability is current, not a guarantee for future dates. Wi-Fi speed and exact distance are unknown unless supplied."};
}

async function buildLiveContext(pool,user,plan,message="") {
  const context=[];
  // 10.39: the warden assistant always works from the live hostel records.
  if(user?.role === "warden" && (plan.intent !== "general_knowledge" || /announc|leave|room|bed|student|complain|rent|attendance/i.test(message)))
    context.push(...await buildWardenContext(pool,user.id,plan.intent,message));
  else if(user?.role === "owner" &&
    (!["general_knowledge","general_support"].includes(plan.intent) || roleAssistant.isOwnerOperational(message)))
    context.push(...await buildOwnerContext(pool,user.id,plan.intent,message));
  else if(user?.role === "student" && /\b(complain\w*|report|sos|emergency|unsafe|danger|help me|favou?rites?|save|saved|penalt\w*|fines?|room change|change (my )?(room|bed)|rent|dues?)\b/i.test(message))
    context.push(...await buildStudentContext(pool,user.id,plan.intent,message));
  else if(user && (plan.needs_personal_data || (plan.intent !== "general_knowledge" && /\b(my|mine|me|i|meri|mera|mujhe)\b/i.test(message)))) context.push(...(user.role==="parent"
    ? await buildParentContext(pool,user.id,plan.intent)
    : user.role==="student" ? await buildStudentContext(pool,user.id,plan.intent,message) : []));
  // Owners only ever get information about their own hostels: no public search.
  if(user?.role==="owner") {
    if(!context.some(c=>c.type==="owner_hostels")) context.push(...await buildOwnerContext(pool,user.id,plan.intent,message));
    context.unshift({type:"owner_scope",records:[],note:"This owner may only get information about the hostels in my_dashboard.my_hostels (also listed in owner_hostels). If they ask about any other hostel (by name, area or a search), say you can only share details about their own hostels and do not describe or compare other hostels. If they say \"my hostel\" without naming one and own several, briefly cover each of their hostels by name instead of asking which one; never ask for an ID."});
  }
  // Round 20: public hostel search only for visitors and residents; wardens and
  // guardians only ever see their own hostel ("how many rooms are empty?").
  else if(plan.intent==="hostel_search" && (!user || user.role==="student")) context.push(await buildHostelContext(pool,plan.filters));
  if(!user && plan.needs_personal_data) context.push({type:"access",records:[],note:"Guest: sign in for account information."});
  // Round 18: the assistant always sees the user's whole dashboard (own role only).
  // Round 20: Urdu questions also carry the planner's English keywords, so the same records are found.
  const lookup=plan.language&&plan.language!=='en'&&plan.query?`${message} ${plan.query}`:message;
  const dashboard=await agent.snapshot(pool,user,lookup).catch(()=>null);
  if(dashboard) context.unshift(dashboard);
  return context;
}

// Used only by the fallback reply when the AI is busy: one readable line per
// record, with the name in bold and no database ids or raw field names.
function conciseRecord(record) {
  const nameKey = ["name", "title", "hostel_name", "student_name", "full_name"].find((key) => record[key]);
  const show = (value) => {
    if (value instanceof Date) return value.toISOString().slice(0, 10);
    if (typeof value === "boolean") return value ? "yes" : "no";
    const text = String(value);
    return /^\d{4}-\d{2}-\d{2}T/.test(text) ? text.slice(0, 10) : text.length > 80 ? `${text.slice(0, 77)}...` : text;
  };
  const parts = Object.entries(record)
    .filter(([key, value]) => key !== nameKey && value != null && value !== "" && typeof value !== "object" && key !== "id" && !key.endsWith("_id"))
    .slice(0, 5)
    .map(([key, value]) => `${key.replaceAll("_", " ")}: **${show(value)}**`);
  const label = nameKey ? `**${record[nameKey]}**` : record.id != null ? `**#${record.id}**` : "";
  return [label, parts.join(", ")].filter(Boolean).join(" - ");
}

function actionId(target, id) { return `${target}:${id}`; }

function requestedAppealId(message) {
  const explicit = String(message).match(/(?:appeal|request)\s*(?:id\s*)?#?(\d+)/i) || String(message).match(/#(\d+)\b/);
  return explicit ? Number(explicit[1]) : null;
}

function requestedBookingId(message) {
  const explicit = String(message).match(/booking\s*(?:id\s*)?#?(\d+)/i);
  return explicit ? Number(explicit[1]) : null;
}

function personalActionSuggestions(user, plan, message, liveContext) {
  if (!user) return [];
  const actions = [];
  const text = String(message).toLowerCase();
  if (user.role === "student") {
    const bookings = liveContext.find(item => item.type === "bookings")?.records || [];
    if (plan.intent === "cancellation") for (const booking of bookings) if (["pending", "confirmed"].includes(booking.status)) {
      actions.push({ type: "api", id: actionId("cancel_booking", booking.id), target: "cancel_booking",
        label: `Cancel booking at ${booking.hostel_name}`, method: "POST", path: `/api/bookings/${booking.id}/cancel`,
        body: { reason: "Resident confirmed through the AI assistant" }, requires_confirmation: true });
    }
  }
  if (user.role === "parent") {
    const nav = (target, label) => ({ type: "navigate", target, label });
    if (/\b(location|where is|where's|track|safe zone)\b/i.test(text)) actions.push(nav("parent_location", "Open child location"));
    if (/\b(announc\w*|notice)\b/i.test(text)) actions.push(nav("parent_announcements", "Open announcements"));
    if (/\b(meet|meeting|appointment)\b/i.test(text)) actions.push(nav("parent_meetings", "Request a meeting with hostel staff"));
    if (/\b(emergenc\w*|sos|unsafe)\b/i.test(text)) actions.push(nav("parent_emergency", "Open emergency alerts"));
    // Same screens the old dashboard voice router could open, so a spoken
    // "open X" in the chatbot offers the same button.
    if (/\b(child(?:'s)? (?:details|info|profile)|about my (?:child|son|daughter))\b/i.test(text)) actions.push(nav("parent_child_details", "Open child details"));
    if (/\b(chat|message|talk|text)\b.*\bwarden\b|\bwarden\b.*\b(chat|message)\b/i.test(text)) actions.push(nav("parent_chat_warden", "Chat with the warden"));
    if (/\b(chat|message|talk|text)\b.*\b(child|son|daughter)\b|\b(child|son|daughter)\b.*\b(chat|message)\b/i.test(text)) actions.push(nav("parent_chat_child", "Chat with my child"));
    if (/\bnotifications?\b/i.test(text)) actions.push(nav("parent_notifications", "Open notifications"));
    if (/\bmy profile\b|\bopen (?:the )?profile\b|\bprofile (?:page|settings)\b/i.test(text)) actions.push(nav("parent_profile", "Open my profile"));
    // Round 22: "open / show ..." (also Urdu) always offers the page, so the
    // voice assistant can open it after speaking the answer.
    const openCommand = /\b(open|show|go to|take me|display)\b|kholo|dikhao|کھول|دکھا/i.test(text);
    if (/\b(rent|fees?|dues|payments?)\b|کرای|فیس/i.test(text) && (plan.intent !== "fees" || openCommand)) actions.push(nav("parent_fees", "View rent records"));
    if (/\b(attendance|present|absent|check[- ]?in)\b|حاضری/i.test(text) && (plan.intent !== "attendance" || openCommand)) actions.push(nav("parent_attendance", "Open attendance"));
    if (/اعلان|نوٹس/.test(text) && !actions.some(a => a.target === "parent_announcements")) actions.push(nav("parent_announcements", "Open announcements"));
    if (/لوکیشن|مقام|کہاں ہے/.test(text) && !actions.some(a => a.target === "parent_location")) actions.push(nav("parent_location", "Open child location"));
  }
  if (user.role === "parent" && /\b(notify|alert|watch)\b.*\b(return(?:s|ed|ing)?|back)\b|\b(return(?:s|ed|ing)?|back)\b.*\b(notify|alert|watch)\b/i.test(text)) {
    const children = liveContext.find(item => item.type === "linked_children")?.records || [];
    for (const child of children) actions.push({ type: "api", id: actionId("return_watch", child.id), target: "return_watch",
      label: `Notify me when ${child.name} returns`, method: "POST", path: `/api/parent/children/${child.id}/attendance/notify-when-returned`,
      body: {}, requires_confirmation: true });
  }
  if (user.role === "warden") {
    // 10.39: post an announcement after the warden confirms the wording.
    const hostel = liveContext.find(item => item.type === "warden_hostel")?.records?.[0];
    const announce = String(message).match(/\b(?:post|send|make|create|publish)?\s*(?:an?\s+)?announc\w*\s*(?:that|saying|:|-)?\s*(.{5,})$/i);
    if (hostel && announce && /\bannounc/i.test(message)) {
      const body = announce[1].trim().replace(/^["'“]|["'”]$/g, "");
      const title = body.length > 60 ? body.slice(0, 57).trim() + "…" : body;
      actions.push({ type: "api", id: actionId("post_announcement", hostel.id), target: "post_announcement",
        label: `Post announcement: "${title}"`, method: "POST", path: "/api/announcements",
        body: { hostel_id: hostel.id, title: title.charAt(0).toUpperCase() + title.slice(1), body: body.charAt(0).toUpperCase() + body.slice(1), audience: "residents" },
        requires_confirmation: true });
    }
    const leaveDecision = /\b(reject|decline|deny)\b/i.test(message) ? "rejected" : /\b(approve|accept)\b/i.test(message) ? "approved" : null;
    const leaveId = (String(message).match(/leave\s*(?:request)?\s*#?(\d+)/i) || [])[1];
    const leaves = liveContext.find(item => item.type === "warden_leave_requests")?.records || [];
    if (leaveDecision && leaveId && leaves.some(l => Number(l.id) === Number(leaveId) && l.status === "pending")) {
      actions.push({ type: "api", id: actionId("review_leave", leaveId), target: "review_leave",
        label: `${leaveDecision === "approved" ? "Approve" : "Reject"} leave request #${leaveId}`, method: "POST",
        path: `/api/warden/leave-requests/${leaveId}/review`, body: { decision: leaveDecision, note: "Confirmed through the AI assistant." }, requires_confirmation: true });
    }
    const changeId = (String(message).match(/(?:room|bed)\s*change\s*(?:request)?\s*#?(\d+)/i) || [])[1];
    const changes = liveContext.find(item => item.type === "warden_room_change_requests")?.records || [];
    if (leaveDecision && changeId && changes.some(c => Number(c.id) === Number(changeId) && c.status === "pending")) {
      actions.push({ type: "api", id: actionId("review_room_change", changeId), target: "review_room_change",
        label: `${leaveDecision === "approved" ? "Approve" : "Reject"} room change request #${changeId}`, method: "PATCH",
        path: `/api/warden/room-change-requests/${changeId}`, body: { status: leaveDecision }, requires_confirmation: true });
    }
    const decision = /\b(reject|decline|deny)\b/i.test(message) ? "rejected" : /\b(approve|accept)\b/i.test(message) ? "approved" : null;
    const appealId = requestedAppealId(message);
    const pending = liveContext.find(item => item.type === "warden_pending_discipline_appeals")?.records || [];
    if (decision && appealId && pending.some(appeal => Number(appeal.id) === appealId)) {
      actions.push({ type: "api", id: actionId("review_discipline_appeal", appealId), target: "review_discipline_appeal",
        label: `${decision === "approved" ? "Approve" : "Reject"} attendance appeal #${appealId}`,
        method: "POST", path: `/api/warden/attendance/discipline-appeals/${appealId}/review`,
        body: { decision, reason: `Confirmed through the AI assistant: ${decision}.` }, requires_confirmation: true });
    }
    // Reply to a complaint, or start work on it, in the warden's own hostel.
    const complaintId = Number((String(message).match(/complaint\s*#?\s*(\d+)/i) || [])[1]);
    const complaint = complaintId && (liveContext.find(item => item.type === "warden_complaints")?.records || [])
      .find(c => Number(c.id) === complaintId);
    if (complaint && /\b(reply|respond|answer|comment|message|tell)\b/i.test(message) && complaint.status !== "closed") {
      actions.push({ type: "api", id: actionId("warden_complaint_reply", complaintId), target: "complaint_comment",
        label: `Reply to complaint #${complaintId}`, method: "POST", path: `/api/complaints/${complaintId}/comments`,
        body: { kind: "comment" }, required_fields: ["message"], requires_confirmation: true,
        success_message: `Reply added to complaint #${complaintId}; the resident is notified.` });
    }
    if (complaint && complaint.status === "open" && /\b(start|begin|in progress|working on|take (?:it )?up|pick (?:it )?up)\b/i.test(message)) {
      actions.push({ type: "api", id: actionId("start_complaint", complaintId), target: "start_complaint",
        label: `Mark complaint #${complaintId} as in progress`, method: "PATCH", path: `/api/warden/complaints/${complaintId}`,
        body: { status: "in_progress" }, requires_confirmation: true,
        success_message: `Complaint #${complaintId} is now in progress; the resident is notified.` });
    }
    const nav = (target, label) => ({ type: "navigate", target, label, hostel_name: hostel?.name || "" });
    if (/\bleave\b/i.test(message)) actions.push(nav("warden_leave_requests", "Open leave requests"));
    if (/\bannounc/i.test(message)) actions.push(nav("warden_announcements", "Open announcements"));
    if (/\b(emergenc\w*|sos)\b/i.test(message)) actions.push(nav("warden_emergencies", "Open emergencies"));
    const bookingId = requestedBookingId(message);
    const bookings = liveContext.find(item => item.type === "warden_bookings")?.records || [];
    if (decision && bookingId && bookings.some(booking => Number(booking.id) === bookingId && booking.status === "pending")) {
      const status = decision === "approved" ? "confirmed" : "rejected";
      actions.push({ type: "api", id: actionId("review_booking", bookingId), target: "review_booking",
        label: `${status === "confirmed" ? "Confirm" : "Reject"} booking #${bookingId}`,
        method: "PATCH", path: `/api/warden/bookings/${bookingId}`,
        body: { status, reason: `Confirmed through the AI assistant: ${status}.` }, requires_confirmation: true });
    }
  }
  if (user.role === "owner" && plan.intent === "attendance" && /\b(enable|turn on|activate|disable|turn off|deactivate)\b/i.test(text)) {
    const enable = !/\b(disable|turn off|deactivate)\b/i.test(text);
    const hostels = liveContext.find(item => item.type === "owner_hostels")?.records || [];
    for (const hostel of hostels.slice(0, 5)) actions.push({ type: "api", id: actionId("set_attendance_enabled", hostel.id), target: "set_attendance_enabled",
      label: `${enable ? "Enable" : "Disable"} attendance policy for ${hostel.name}`,
      method: "PUT", path: `/api/staff/hostels/${hostel.id}/attendance-policy`, body: { enabled: enable }, requires_confirmation: true });
  }
  if (user.role === "owner") actions.push(...roleAssistant.ownerActions(message, liveContext));
  if (user.role === "student") actions.push(...roleAssistant.studentActions(message, plan, liveContext));
  return actions;
}

function fallbackAnswer(chunks, liveContext, language) {
  const facts = liveContext.filter((item) => !["assistant_buttons_shown_to_user", "my_dashboard", "app_guide", "scope_check"].includes(item.type)).flatMap((item) => (item.records || []).slice(0, 5).map((record) => conciseRecord(record)));
  if (language === "ur") {
    if (facts.length) return `آپ کے موجودہ اکاؤنٹ سے یہ معلومات ملیں:\n${facts.slice(0, 6).map((fact) => `- ${fact}`).join("\n")}\n\nمزید رہنمائی کے لیے نیچے دیے گئے مستند حوالہ جات دیکھیں۔`;
    if (chunks.length) return `دستیاب مستند معلومات کے مطابق:\n${chunks.slice(0, 2).map((chunk) => `- ${chunk.content}`).join("\n")}`;
    return "مجھے موجودہ معلومات میں اس سوال کا قابل اعتماد جواب نہیں ملا۔ براہ کرم سوال دوسرے انداز سے پوچھیں۔";
  }
  if (facts.length) return `Here is the current information from your authorized account:\n${facts.slice(0, 6).map((fact) => `- ${fact}`).join("\n")}`;
  if (chunks.length) return chunks.slice(0, 2).map((chunk) => chunk.content).join("\n\n");
  return "I could not find a reliable answer to that. Please try asking in a different way.";
}

async function generateAnswer({ query, history, role, language, intent, chunks, liveContext, appContext, modelProvider, signal }) {
  try {
    const result=await reasoning.serviceCall("",{message:query,history,role,language,intent,retrieved_context:chunks,live_context:liveContext,app_context:appContext,provider:modelProvider},
      Number(process.env.AI_CHAT_TIMEOUT_MS||process.env.AI_TIMEOUT_MS||210000),signal);
    const reply=cleanText(result.reply,8000);
    if(!reply) throw new Error("empty_answer");
    const allowed=new Set(chunks.map(c=>String(c.chunk_id)));
    const used=Array.isArray(result.retrieved_chunk_ids)?result.retrieved_chunk_ids.filter(id=>allowed.has(String(id))):[];
    return {reply,provider:cleanText(result.provider,80)||"rag_service",model:cleanText(result.model,120)||null,
      unavailable:false,confidence:null,escalation:result.escalation===true||intent==="human_support",
      grounded:result.grounded===true && (used.length>0||liveContext.length>0),
      answer_kind:result.answer_kind||"grounded",uncertain:result.uncertain===true,used, intent,
      actions:Array.isArray(result.actions)?result.actions:[]};
  } catch(error) {
    if(signal?.aborted) throw error;
    console.warn("Chat generation unavailable:",error.name,error.message);
    const hasReference = chunks.length>0 || liveContext.length>0;
    // Round 19c: one short message when the AI service is busy or down (no data dump).
    return {reply:/^ur/i.test(String(language||"")) ? "چیٹ بوٹ اس وقت مصروف ہے۔ براہ کرم دوبارہ کوشش کریں۔" : "The chatbot is busy at the moment. Please try again.",
      provider:"node_rag_fallback",model:null,unavailable:true,confidence:null,escalation:false,
      grounded:chunks.length>0||liveContext.length>0,answer_kind:"fallback",uncertain:true,
      used:chunks.slice(0,2).map(c=>c.chunk_id),intent};
  }
}

function citation(chunk) {
  return {chunk_id:chunk.chunk_id,document_id:chunk.document_id,title:chunk.title,category:chunk.category,
    source_kind:chunk.source_kind,source_reference:chunk.source_reference,version:chunk.version,reviewed_at:chunk.reviewed_at};
}

async function replyFor(pool,user,message,history,previous,body,signal,auth) {
  const started=Date.now(), appContext=reasoning.safeAppContext(body.app_context);
  const modelProvider=body.provider||'ollama';
  let plan=await reasoning.understand(message,history,previous,appContext,body.language,modelProvider,signal);
  if(signal?.aborted) throw signal.reason;
  // "What is my room?", "do I owe rent?", "meri booking..." are about the user's own
  // records even when the planner labels them as general knowledge.
  if(user && /\b(my|mine|me|i|meri|mera|mere|mujhe|hamara)\b/i.test(message)
    && /(room|bed|rent|fee|booking|hostel|complaint|attendance|warden|payment|invoice|penalt|curfew|mess|bill|due|kamra|kiraya)/i.test(message)) {
    // The planner's result is read-only, so build an adjusted copy.
    plan={...plan,intent:plan.intent==='general_knowledge'?'general_support':plan.intent,needs_personal_data:true};
  }
  // The assistant answers only about StayBuddy, its registered hostels and the
  // user's own records. Anything else gets a fixed reply: no records are read
  // and the language model is not asked.
  // Signed-in users asking about their own hostel records are never off topic,
  // even when the planner mislabels the message (round 18).
  const aboutOwnRecords=user && /(penalt|fine|rent|student|resident|complain|message|warden|child|son|daughter|room|bed|leave|announce|invoice|receipt|booking|hostel|attendance|location|where is|profile|phone|cnic|emergenc|meeting|guardian|parent|payment|dues|notification|floor|seater|password|login|sign ?up|sign ?in|account|credential|present|inside|fee|notice|email|stud(y|ying|ies)|semester|degree|program|university|department|call|ring|contact|number|my kid|my children|roommate|schedule|curfew)/i.test(message);
  // Round 19c: "how do I / how to ..." questions from signed-in users are app how-to questions.
  const howTo=user && /\b(how (?:do|can|should|would|to)|steps? (?:to|for)|where (?:do|can) i|what(?:'s| is) the (?:way|process))\b/i.test(message);
  if(howTo && plan.intent==='general_knowledge' && !scope.isClearlyOffTopic(message)) plan={...plan,intent:'app_help'};
  if(aboutOwnRecords && plan.intent==='general_knowledge') plan={...plan,intent:'general_support',needs_personal_data:true};
  // Round 20: a signed-in user's question is only refused here when it is clearly off topic.
  // Anything else ("what is my father's name", "change Monday breakfast") goes to the model
  // with the user's full dashboard, and the model applies the same StayBuddy-only scope.
  if(user && plan.intent==='general_knowledge' && !scope.isClearlyOffTopic(message)) plan={...plan,intent:'general_support',needs_personal_data:true};
  if(plan.intent==='general_knowledge' || scope.isClearlyOffTopic(message)) {
    const generated={reply:scope.outOfScopeReply(plan.language,user?.role||"guest"),provider:"scope_guard",model:null,
      unavailable:false,confidence:null,escalation:false,grounded:true,answer_kind:"out_of_scope",uncertain:false,used:[],intent:plan.intent};
    const metadata={provider:"scope_guard",llm_model:null,service_unavailable:false,grounded:true,answer_kind:"out_of_scope",
      uncertain:false,confidence:null,intent:"out_of_scope",language:plan.language,citations:[],retrieved_sources:[],
      live_context_types:[],actions:[],escalation_recommended:false,discrepancy_reported:false,search_results:[],
      search_filters:null,planner:plan.provider,duration_ms:Date.now()-started};
    return {generated,metadata,plan:{...plan,intent:"general_support"},chunks:[]};
  }
  // Round 20: a person the user names who is not in their records ("Umair Ali" when only
  // Umair Khan and Ali Ahmed exist) gets a clear "not found" with close matches, never a guess.
  if(user && ["owner","warden","parent"].includes(user.role)) {
    const missing=nameCheck.unknownNames(message,await nameCheck.peopleFor(pool,user));
    if(missing.length) {
      const generated={reply:nameCheck.notFoundReply(missing,plan.language),provider:"name_check",model:null,unavailable:false,confidence:null,
        escalation:false,grounded:true,answer_kind:"grounded",uncertain:false,used:[],intent:plan.intent};
      const metadata={provider:"name_check",llm_model:null,service_unavailable:false,grounded:true,answer_kind:"grounded",uncertain:false,
        confidence:null,intent:plan.intent,language:plan.language,citations:[],retrieved_sources:[],live_context_types:[],actions:[],
        escalation_recommended:false,discrepancy_reported:false,search_results:[],search_filters:null,planner:plan.provider,duration_ms:Date.now()-started};
      return {generated,metadata,plan,chunks:[]};
    }
  }
  let chunks=await retrieveKnowledge(pool,plan.query,user?.role||"all",4,plan.intent);
  if(plan.provider==='faq_router') chunks=chunks.filter(c=>(reasoning.CATEGORIES[plan.intent]||[]).includes(c.category));
  const liveContext=await buildLiveContext(pool,user,plan,message);
  // Round 19c: verified how-to steps for this role, right after the dashboard.
  if(user && (howTo || appGuide.isHowTo(message))) liveContext.splice(liveContext[0]?.type==="my_dashboard"?1:0,0,appGuide.guideFor(user.role,message));
  // Round 19f: anything else on the user's own portal screens that matches the
  // question, read now with their own login (reads need no confirmation).
  if(user && auth && !(howTo || appGuide.isHowTo(message))) {
    const dash=liveContext.find(c=>c.type==="my_dashboard")?.records?.[0];
    const lookup=plan.language&&plan.language!=='en'&&plan.query?`${message} ${plan.query}`:message;
    const extra=await routeCatalog.fetchExtra({role:user.role,message:lookup,dash,auth,port:process.env.PORT||5000,signal}).catch(()=>null);
    if(extra) liveContext.splice(liveContext[0]?.type==="my_dashboard"?1:0,0,extra);
  }
  if(process.env.CHAT_DEBUG==='1') console.log('chat context:',plan.intent,plan.needs_personal_data,liveContext.map(c=>`${c.type}:${(c.records||[]).length}:${JSON.stringify(c).length}`).join(','));
  if(signal?.aborted) throw signal.reason;
  // Work out the confirm-first actions before answering, so the answer can
  // point to them instead of saying "I can't do that".
  const personalActions=personalActionSuggestions(user,plan,message,liveContext);
  const offered=personalActions.filter(a=>a.type==="api").map(a=>a.label);
  const screens=personalActions.filter(a=>a.type==="navigate").map(a=>a.label);
  const answerContext=offered.length||screens.length?[...liveContext,{type:"assistant_buttons_shown_to_user",
    records:[...offered.map(label=>({action_button:label})),...screens.map(label=>({open_screen_button:label}))],
    note:"The app shows these as buttons under your answer. Action buttons run only after the user taps them and confirms. Never say you cannot do these; briefly say the user can tap the button and will be asked to confirm. Do not list manual steps for them."}]:liveContext;
  let generated=await generateAnswer({query:message,history,role:user?.role||"guest",language:plan.language,intent:plan.intent,chunks,liveContext:answerContext,appContext,modelProvider,signal});
  // Round 19c: the model sometimes calls an app question "out of scope". When the
  // message is about the user's records or a how-to, ask once more with that made explicit.
  if(generated.answer_kind==="out_of_scope" && !generated.unavailable && user && (aboutOwnRecords||howTo) && !scope.isClearlyOffTopic(message)) {
    const retried=await generateAnswer({query:message,history,role:user.role,language:plan.language,intent:plan.intent,chunks,
      liveContext:[{type:"scope_check",records:[],note:"This question IS about StayBuddy (the user's own records or how to use the app). Answer it from authorized_live_data and app_guide; do not mark it out of scope."},...answerContext],
      appContext,modelProvider,signal});
    if(!retried.unavailable) generated=retried;
  }
  if(signal?.aborted) throw signal.reason;
  // The model decided the question is outside StayBuddy: same fixed reply, no buttons.
  if(generated.answer_kind==="out_of_scope" && !generated.unavailable) {
    generated.reply=scope.outOfScopeReply(plan.language,user?.role||"guest");
    const metadata={provider:generated.provider,llm_model:generated.model,service_unavailable:false,grounded:true,
      answer_kind:"out_of_scope",uncertain:false,confidence:null,intent:"out_of_scope",language:plan.language,citations:[],
      retrieved_sources:[],live_context_types:[],actions:[],escalation_recommended:false,discrepancy_reported:false,
      search_results:[],search_filters:null,planner:plan.provider,duration_ms:Date.now()-started};
    return {generated:{...generated,used:[]},metadata,plan:{...plan,intent:"general_support"},chunks:[]};
  }
  const hostels=liveContext.find(c=>c.type==="hostel_search");
  const samplePriceNote=hostels?.records.find(h=>h.price_note)?.price_note;
  if(samplePriceNote && /\b(price|rent|cost|monthly)\b/i.test(message)
      && generated.answer_kind==="grounded" && !generated.unavailable && !generated.uncertain
      && !/\b(sample|example|testing|confirm)\b/i.test(generated.reply)) {
    generated.reply += `\n\n${samplePriceNote}`;
  }
  const used=new Set(generated.used.map(String));
  // Actions the model proposed from the role's catalog, checked against the user's own records.
  const dashboardData=liveContext.find(c=>c.type==="my_dashboard")?.records?.[0];
  const proposals=[...(generated.actions||[])];
  // Round 19f: "call my child / the warden" always gets call buttons (the named child, else each child).
  if(user?.role==="parent" && dashboardData?.children?.length && /\b(call|phone|ring|dial|baat)\b/i.test(message)
      && !proposals.some(p=>/^call_/.test(p?.name||""))) {
    const lower=String(message).toLowerCase();
    const named=dashboardData.children.filter(c=>lower.includes(String(c.name||"").toLowerCase().split(" ")[0]));
    const kids=(named.length?named:dashboardData.children).slice(0,3);
    const kind=/\bwarden\b/i.test(message)?"call_warden":"call_child";
    for(const c of kids) proposals.push({name:kind,args_json:JSON.stringify({student_id:c.student_id})});
  }
  const agentActions=agent.buildActions(user,proposals,dashboardData);
  const actions=[...agentActions,...actionSuggestions(plan.intent,user?.role||"guest"),...personalActions].filter((a,i,all)=>a.type==="navigate"?all.findIndex(b=>b.type==="navigate"&&b.target===a.target)===i:(!a.id||all.findIndex(b=>b.id===a.id)===i));
  for(const h of hostels?.records||[]) actions.push({type:"navigate",target:"hostel_details",label:h.name,hostel_id:h.id});
  // Comment buttons only for the complaint the student names, or else their two latest open ones.
  const namedComplaint=(String(message).match(/complaint\s*#?\s*(\d+)/i)||[])[1];
  const commentable=(liveContext.find(s=>s.type==="complaints")?.records||[])
    .filter(c=>namedComplaint?String(c.id)===namedComplaint:!["resolved","closed"].includes(c.status)).slice(0,2);
  // Round 19f: comment buttons only when the student wants to comment on an existing complaint.
  const wantsComment=/\b(comment|reply|update|follow[- ]?up|add to)\b/i.test(message)||Boolean(namedComplaint);
  if(user?.role==="student" && wantsComment) for(const c of commentable) {
    actions.push({type:"api",id:actionId("complaint_comment",c.id),target:"complaint_comment",label:"Add a comment to complaint "+c.id,method:"POST",
      path:"/api/chat/complaints/"+c.id+"/comments",required_fields:["message"],requires_confirmation:true});
  }
  // Tell the user the assistant can act for them, and that nothing happens without a confirmation.
  if(actions.some(a=>a.type==="api") && !generated.unavailable) {
    generated.reply += plan.language==="ur"
      ? "\n\nمیں یہ کام آپ کے لیے کر سکتا ہوں: نیچے بٹن دبائیں، پہلے آپ سے تصدیق لی جائے گی۔"
      : "\n\nI can do this for you: tap a button below and I'll ask you to confirm before anything happens.";
  }
  const metadata={provider:generated.provider,llm_model:generated.model,service_unavailable:generated.unavailable,
    grounded:generated.grounded,answer_kind:generated.answer_kind,uncertain:generated.uncertain,confidence:null,
    intent:plan.intent,language:plan.language,citations:chunks.filter(c=>used.has(String(c.chunk_id))).map(citation),
    retrieved_sources:chunks.map(citation),live_context_types:liveContext.map(c=>c.type),actions,
    escalation_recommended:generated.escalation||plan.discrepancy,discrepancy_reported:plan.discrepancy,
    search_results:hostels?.records||[],search_filters:hostels?.filters||null,
    planner:plan.provider,duration_ms:Date.now()-started};
  return {generated,metadata,plan,chunks};
}

function registerRagChatRoutes({ app, pool, requireAuth, requireRole, isValidInt }) {
  registerChatSupportRoutes({app,pool,requireAuth,requireRole,isValidInt});
  const requireChatRole = requireRole("student", "parent", "warden", "owner");
  app.get("/api/chat/providers", async (_req, res) => {
    try {
      const url = new URL(process.env.AI_CHAT_URL || "http://127.0.0.1:8000/chat");
      url.pathname = "/health";
      const response = await fetch(url, { signal: AbortSignal.timeout(5000) });
      if (!response.ok) throw new Error("chat_service_unavailable");
      const health = await response.json();
      res.json({ default_provider: "ollama", providers: { ollama: true, groq: health.providers?.groq === true } });
    } catch (_error) {
      res.status(503).json({ error: "Chat provider status unavailable" });
    }
  });
  app.get("/chatbot-demo", (_req, res) => {
    res.sendFile(path.join(__dirname, "public", "chatbot-demo.html"));
  });
  app.get("/chatbot-demo.js", (_req, res) => {
    res.sendFile(path.join(__dirname, "public", "chatbot-demo.js"));
  });
  app.post("/api/chat/sessions", requireAuth, requireChatRole, async (req, res) => {
    const id = crypto.randomUUID();
    const title = cleanText(req.body?.title || "Hostel support", 160);
    const result = await pool.query("INSERT INTO chat_sessions (id,user_id,title) VALUES ($1,$2,$3) RETURNING *", [id, req.user.id, title]);
    res.status(201).json({ session: result.rows[0], quick_options: req.user.role === "warden"
      ? ["My assigned hostel", "Attendance and pending appeals", "Booking queue", "Complaint queue", "Fee receipt review", "Human support"]
      : req.user.role === "owner"
        ? ["Pending booking requests", "Free beds in my hostels", "Unpaid rent this month", "Open complaints", "My wardens", "Is my hostel live?"]
      : req.user.role === "student"
        ? ["Find hostels near FAST Islamabad", "My rent and penalties", "Report a problem in my room", "Track my complaints", "My saved hostels", "Request a room change"]
        : ["Find hostels", "Booking help", "Fee information", "Track complaint", "Attendance help", "Human support"] });
  });

  app.get("/api/chat/sessions", requireAuth, requireChatRole, async (req, res) => {
    const query = typeof req.query.q === "string" ? req.query.q.trim() : "";
    const offset = req.query.offset == null ? 0 : Number(req.query.offset);
    if (query.length > 100 || !Number.isSafeInteger(offset) || offset < 0 || offset > 10000)
      return res.status(400).json({ error: "q must be at most 100 characters and offset must be 0–10000" });
    const result = await pool.query(`SELECT s.* FROM chat_sessions s WHERE s.user_id=$1
      AND ($2::text='' OR position(lower($2) in lower(coalesce(s.title,'')))>0
        OR EXISTS (SELECT 1 FROM chat_messages m WHERE m.session_id=s.id AND position(lower($2) in lower(m.content))>0))
      ORDER BY s.updated_at DESC,s.id DESC LIMIT 51 OFFSET $3`, [req.user.id, query, offset]);
    res.json({ sessions: result.rows.slice(0, 50), has_more: result.rows.length > 50,
      next_offset: result.rows.length > 50 ? offset + 50 : null });
  });

  app.patch("/api/chat/sessions/:id", requireAuth, requireChatRole, async (req, res) => {
    if (!validSessionId(req.params.id)) return res.status(404).json({ error: "Chat session not found" });
    const title = typeof req.body?.title === "string" ? req.body.title.trim() : "";
    if (!title || title.length > 160) return res.status(400).json({ error: "A title of up to 160 characters is required" });
    const result = await pool.query("UPDATE chat_sessions SET title=$3,updated_at=NOW() WHERE id=$1 AND user_id=$2 RETURNING *",
      [req.params.id, req.user.id, title]);
    if (!result.rowCount) return res.status(404).json({ error: "Chat session not found" });
    res.json({ session: result.rows[0] });
  });

  app.delete("/api/chat/sessions/:id", requireAuth, requireChatRole, async (req, res) => {
    if (!validSessionId(req.params.id)) return res.status(404).json({ error: "Chat session not found" });
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const lock = await client.query("SELECT pg_try_advisory_xact_lock(hashtextextended($1,0)) AS locked", [req.params.id]);
      if (!lock.rows[0].locked) {
        await client.query("ROLLBACK");
        return res.status(409).json({ error: "A message is being processed; try deleting this chat shortly" });
      }
      const owned = await client.query("SELECT id FROM chat_sessions WHERE id=$1 AND user_id=$2 FOR UPDATE", [req.params.id, req.user.id]);
      if (!owned.rowCount) {
        await client.query("ROLLBACK");
        return res.status(404).json({ error: "Chat session not found" });
      }
      // Retrieval events use ON DELETE SET NULL; remove this chat's query text as well.
      await client.query("DELETE FROM chatbot_retrieval_events WHERE session_id=$1", [req.params.id]);
      await client.query("DELETE FROM chat_sessions WHERE id=$1 AND user_id=$2", [req.params.id, req.user.id]);
      await client.query("COMMIT");
      res.status(204).end();
    } catch (error) {
      await client.query("ROLLBACK");
      throw error;
    } finally { client.release(); }
  });

  app.get("/api/chat/sessions/:id/messages", requireAuth, requireChatRole, async (req, res) => {
    if (!validSessionId(req.params.id)) return res.status(404).json({ error: "Chat session not found" });
    const before = req.query.before_id == null ? null : Number(req.query.before_id);
    if (before !== null && !isValidInt(before)) return res.status(400).json({ error: "Invalid before_id" });
    const owned = await pool.query("SELECT 1 FROM chat_sessions WHERE id=$1 AND user_id=$2", [req.params.id, req.user.id]);
    if (!owned.rowCount) return res.status(404).json({ error: "Chat session not found" });
    const result = await pool.query(`SELECT m.*,f.helpful,f.reason AS feedback_reason FROM chat_messages m JOIN chat_sessions s ON s.id=m.session_id LEFT JOIN chatbot_message_feedback f ON f.assistant_message_id=m.id WHERE s.id=$1 AND s.user_id=$2 AND ($3::bigint IS NULL OR m.id<$3) ORDER BY m.id DESC LIMIT 201`, [req.params.id, req.user.id, before]);
    const page = result.rows.slice(0,200).reverse();
    res.json({ messages: page, next_before_id: result.rows.length>200 ? page[0].id : null });
  });

  app.post("/api/chat/sessions/:id/messages", requireAuth, requireChatRole, async (req, res) => {
    const controller = new AbortController();
    res.on("close", () => { if (!res.writableEnded) controller.abort(); });
    const message=typeof req.body?.message==="string"?req.body.message.trim():"";
    if(!message||message.length>4000) return res.status(400).json({error:"A message of up to 4000 characters is required"});
    if(req.body?.provider != null && !["ollama","groq"].includes(req.body.provider)) return res.status(400).json({error:"provider must be ollama or groq"});
    if(!validSessionId(req.params.id)) return res.status(404).json({error:"Chat session not found"});
    const requestId=req.body.request_id||req.get("Idempotency-Key")||crypto.randomUUID();
    if(typeof requestId!=="string"||!requestId.length||requestId.length>120) return res.status(400).json({error:"request_id must be 1–120 characters"});
    const client=await pool.connect();
    let locked=false;
    let createdUserMessageId=null;
    let completedTurn=false;
    try {
      const session=await client.query("SELECT * FROM chat_sessions WHERE id=$1 AND user_id=$2",[req.params.id,req.user.id]);
      if(!session.rowCount) return res.status(404).json({error:"Chat session not found"});
      locked=(await client.query("SELECT pg_try_advisory_lock(hashtextextended($1,0)) AS locked",[req.params.id])).rows[0].locked;
      if(!locked) return res.status(409).json({error:"A message is already being processed; retry shortly with the same request_id"});
      const prior=await client.query("SELECT * FROM chat_messages WHERE session_id=$1 AND request_id=$2 ORDER BY id",[req.params.id,requestId]);
      const original=prior.rows.find(m=>m.role==="user"), completed=prior.rows.find(m=>m.role==="assistant");
      if(original && original.content!==message) return res.status(409).json({error:"request_id already used for another message"});
      if(completed) return res.status(200).json({user_message:original,assistant_message:completed,...completed.metadata,replayed:true,request_id:requestId});
      const historyResult=await client.query("SELECT role,content,metadata FROM chat_messages WHERE session_id=$1 ORDER BY created_at DESC,id DESC LIMIT 20",[req.params.id]);
      const history=historyResult.rows.reverse();
      const previous=history.filter(h=>h.role==="assistant").at(-1)?.metadata?.conversation_plan||{};
      const userMessage=original||(await client.query("INSERT INTO chat_messages(session_id,role,content,request_id) VALUES($1,'user',$2,$3) RETURNING *",[req.params.id,message,requestId])).rows[0];
      if (!original) createdUserMessageId=userMessage.id;
      const {generated,metadata,plan,chunks}=await replyFor(client,req.user,message,history,previous,req.body,controller.signal,req.headers.authorization);
      if (controller.signal.aborted) throw controller.signal.reason;
      metadata.conversation_plan=plan;
      await client.query("BEGIN");
      const assistant=(await client.query("INSERT INTO chat_messages(session_id,role,content,metadata,request_id) VALUES($1,'assistant',$2,$3::jsonb,$4) RETURNING *",
        [req.params.id,generated.reply,JSON.stringify(metadata),requestId])).rows[0];
      await client.query(`UPDATE chat_sessions SET updated_at=NOW(),
        title=CASE WHEN title='Hostel support' AND updated_at=created_at
          AND (SELECT COUNT(*) FROM chat_messages WHERE session_id=$1 AND role='user')=1
          THEN left($2,160) ELSE title END WHERE id=$1`,[req.params.id,message]);
      await client.query(`INSERT INTO chatbot_retrieval_events(session_id,user_id,query_text,detected_intent,language,retrieved_chunk_ids,live_context_types,provider,grounded,confidence,escalation_recommended)
        VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,NULL,$10)`,[req.params.id,req.user.id,message,plan.intent,plan.language,chunks.map(c=>c.chunk_id),metadata.live_context_types,generated.provider,metadata.grounded,metadata.escalation_recommended]);
      if (controller.signal.aborted) throw controller.signal.reason;
      await client.query("COMMIT");
      completedTurn=true;
      res.status(201).json({user_message:userMessage,assistant_message:assistant,...metadata,request_id:requestId});
    } catch(error) {
      await client.query("ROLLBACK");
      if (controller.signal.aborted && !completedTurn && createdUserMessageId) {
        await client.query("DELETE FROM chat_messages WHERE id=$1 AND session_id=$2 AND role='user'",[createdUserMessageId,req.params.id]);
      }
      if (controller.signal.aborted) return;
      console.error("Chat turn failed:",error.code||error.name);
      res.status(500).json({error:"Unable to complete the message; retry with the same request_id",request_id:requestId});
    } finally {
      if(locked) await client.query("SELECT pg_advisory_unlock(hashtextextended($1,0))",[req.params.id]);
      client.release();
    }
  });

  app.post("/api/chat/messages/:id/feedback", requireAuth, requireChatRole, async (req, res) => {
    const messageId = Number(req.params.id), helpful = req.body?.helpful;
    const reason = cleanText(req.body?.reason, 1000) || null;
    if (!isValidInt(messageId) || typeof helpful !== "boolean") return res.status(400).json({ error: "A valid assistant message id and helpful boolean are required" });
    const owned = await pool.query("SELECT m.id FROM chat_messages m JOIN chat_sessions s ON s.id=m.session_id WHERE m.id=$1 AND m.role='assistant' AND s.user_id=$2", [messageId, req.user.id]);
    if (!owned.rowCount) return res.status(404).json({ error: "Assistant message not found" });
    const feedback = await pool.query("INSERT INTO chatbot_message_feedback (assistant_message_id,user_id,helpful,reason) VALUES ($1,$2,$3,$4) ON CONFLICT (assistant_message_id) DO UPDATE SET helpful=EXCLUDED.helpful,reason=EXCLUDED.reason,created_at=NOW() RETURNING *", [messageId, req.user.id, helpful, reason]);
    res.json({ feedback: feedback.rows[0] });
  });

  const guestBuckets = new Map();
  app.post("/api/chat/public/query", async (req, res) => {
    const controller = new AbortController();
    res.on("close", () => { if (!res.writableEnded) controller.abort(); });
    const key = req.ip, now = Date.now(), current = guestBuckets.get(key);
    const bucket = !current || current.resetAt <= now ? { count: 0, resetAt: now + 15 * 60 * 1000 } : current;
    bucket.count += 1; guestBuckets.set(key, bucket);
    if (bucket.count > 20) return res.status(429).json({ error: "Too many guest chatbot requests; try again later" });
    if(guestBuckets.size>1000) for(const [ip,entry] of guestBuckets) if(entry.resetAt<=now) guestBuckets.delete(ip);
    const message=typeof req.body?.message==="string"?req.body.message.trim():"";
    if(!message||message.length>4000) return res.status(400).json({error:"A message of up to 4000 characters is required"});
    if(req.body?.provider != null && !["ollama","groq"].includes(req.body.provider)) return res.status(400).json({error:"provider must be ollama or groq"});
    const history=reasoning.publicHistory(req.body.history);
    // Client history helps conversation only; it never supplies personal records.
    const previous=history.filter(h=>h.role==="user").reduce((p,h)=>reasoning.fallbackPlan(h.content,[],p),{});
    let generated,metadata;
    try { ({generated,metadata}=await replyFor(pool,null,message,history,previous,req.body,controller.signal)); }
    catch (error) { if (controller.signal.aborted) return; throw error; }
    res.json({reply:generated.reply,...metadata,personal_data_accessed:false});
  });

}

module.exports = { registerRagChatRoutes, detectIntent, detectLanguage, retrieveKnowledge, buildHostelContext, generateAnswer, personalActionSuggestions };
