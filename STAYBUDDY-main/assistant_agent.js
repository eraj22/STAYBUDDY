"use strict";
// StayBuddy assistant "agent" layer (round 18).
//
// 1. snapshot(): a compact copy of what the signed-in user can see on their own
//    dashboard (only their own role's records), so the assistant can answer any
//    question about it: a parent asking where their child is, an owner asking
//    for a student's phone, a warden asking for pending leave requests, etc.
// 2. An action catalog per role. The language model may propose catalog actions
//    with arguments; buildActions() checks every id against the user's own
//    records and turns each proposal into a confirm-first button. Nothing runs
//    until the user taps Confirm, and the change then goes through the same API
//    endpoint (and permission checks) the normal screen uses.
// 3. /api/assistant/execute runs the few actions that need more than one API
//    call (edit a record = read it, merge the change, save it; send a message =
//    open the conversation, then post), calling this same server with the
//    user's own token.

const crypto = require("node:crypto");

const rowsOf = (pool, sql, params) => pool.query(sql, params).then((r) => r.rows).catch((error) => {
  if (process.env.CHAT_DEBUG === "1") console.warn("assistant snapshot query failed:", error.message);
  return [];
});
const PK_TIME = (col) => `to_char(${col} AT TIME ZONE 'Asia/Karachi','Dy DD Mon YYYY, HH12:MI AM')`;
const PK_DATE = (col) => `to_char(${col},'DD Mon YYYY')`;

// Names the user mentions ("edit Ali's phone") get full details; the rest stay brief.
function mentioned(message, name) {
  const text = ` ${String(message || "").toLowerCase().replace(/[^a-z\s]/g, " ")} `;
  return String(name || "").toLowerCase().split(/\s+/).filter((part) => part.length >= 3).some((part) => text.includes(` ${part} `));
}
function focusList(rows, message, brief, limit = 30) {
  const focus = rows.filter((row) => mentioned(message, row.name));
  const others = rows.filter((row) => !focus.includes(row)).slice(0, limit).map(brief);
  return [...focus, ...others];
}

// Round 19c: today's date in Pakistan, so "yesterday", "this month" and
// "next due" are answered against the real calendar.
function today() {
  const now = new Date();
  const fmt = (o) => now.toLocaleString("en-GB", { timeZone: "Asia/Karachi", ...o });
  return { today_pakistan: fmt({ weekday: "short", day: "2-digit", month: "short", year: "numeric" }),
    time_pakistan: fmt({ hour: "2-digit", minute: "2-digit", hour12: true }),
    current_month: fmt({ month: "short", year: "numeric" }) };
}

// Per-resident rent overview: this month's bill, overdue bills and the next
// upcoming due date, worked out in SQL against today's date in Pakistan.
function rentSummary(pool, studentIds) {
  return rowsOf(pool, `WITH inv AS (
      SELECT a.student_user_id AS student_id,i.billing_month,i.due_date,i.amount,i.status,
        (CASE WHEN i.status='paid' THEN 0 ELSE GREATEST(i.amount-COALESCE((SELECT SUM(amount) FROM fee_receipt_allocations WHERE invoice_id=i.id),0)-COALESCE((SELECT SUM(amount) FROM warden_cash_fee_payments WHERE invoice_id=i.id AND voided_at IS NULL),0),0) END) AS balance
      FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id
      WHERE a.student_user_id=ANY($1::int[]) AND i.status NOT IN ('cancelled','void')),
    d AS (SELECT (NOW() AT TIME ZONE 'Asia/Karachi')::date AS today)
    SELECT s.student_id,
      (SELECT jsonb_build_object('month',to_char(billing_month,'Mon YYYY'),'due',to_char(due_date,'DD Mon YYYY'),'amount_pkr',amount,'balance_pkr',balance,
          'paid',balance<=0,'status',CASE WHEN balance<=0 THEN 'paid' WHEN due_date<d.today THEN 'unpaid (overdue)' ELSE 'unpaid (not due yet)' END)
        FROM inv, d WHERE inv.student_id=s.student_id AND date_trunc('month',billing_month)=date_trunc('month',d.today) LIMIT 1) AS this_month_rent,
      (SELECT jsonb_build_object('month',to_char(billing_month,'Mon YYYY'),'due',to_char(due_date,'DD Mon YYYY'),'balance_pkr',balance)
        FROM inv, d WHERE inv.student_id=s.student_id AND balance>0 AND due_date>=d.today ORDER BY due_date LIMIT 1) AS next_upcoming_due,
      COALESCE((SELECT jsonb_agg(jsonb_build_object('month',to_char(billing_month,'Mon YYYY'),'was_due',to_char(due_date,'DD Mon YYYY'),'balance_pkr',balance) ORDER BY due_date)
        FROM inv, d WHERE inv.student_id=s.student_id AND balance>0 AND due_date<d.today),'[]'::jsonb) AS overdue_bills,
      (SELECT COALESCE(SUM(balance),0) FROM inv WHERE inv.student_id=s.student_id) AS total_outstanding_pkr
    FROM unnest($1::int[]) AS s(student_id)`, [studentIds]);
}

// Who is inside the hostel right now: the latest gate scan of each current resident.
function presence(pool, hostelIds) {
  return rowsOf(pool, `WITH res AS (
      SELECT b.hostel_id,b.user_id,u.name FROM bookings b JOIN users u ON u.id=b.user_id
      WHERE b.hostel_id=ANY($1::int[]) AND b.status='confirmed'),
    last AS (
      SELECT res.*,(SELECT COALESCE(c.corrected_direction,e.direction) FROM attendance_events e
          LEFT JOIN LATERAL (SELECT corrected_direction FROM attendance_corrections ac WHERE ac.attendance_event_id=e.id ORDER BY ac.created_at DESC,ac.id DESC LIMIT 1) c ON true
          WHERE e.hostel_id=res.hostel_id AND e.student_user_id=res.user_id ORDER BY e.occurred_at DESC,e.id DESC LIMIT 1) AS direction,
        (SELECT ${PK_TIME("e.occurred_at")} FROM attendance_events e WHERE e.hostel_id=res.hostel_id AND e.student_user_id=res.user_id ORDER BY e.occurred_at DESC,e.id DESC LIMIT 1) AS last_scan
      FROM res)
    SELECT h.name AS hostel,
      -- Round 19f: the plain answer to "how many are present/inside now".
      COUNT(*) FILTER (WHERE direction='in')||' of '||COUNT(last.user_id)||' residents are inside the hostel now ('||
        COUNT(*) FILTER (WHERE direction='out')||' outside, '||COUNT(*) FILTER (WHERE last.user_id IS NOT NULL AND direction IS NULL)||' with no gate scan yet)' AS present_now_answer,
      COUNT(last.user_id)::int AS residents_total,
      COUNT(*) FILTER (WHERE direction='in')::int AS inside_now,
      COUNT(*) FILTER (WHERE direction='out')::int AS outside_now,
      COUNT(*) FILTER (WHERE last.user_id IS NOT NULL AND direction IS NULL)::int AS no_gate_scan_yet,
      COALESCE(jsonb_agg(jsonb_build_object('name',last.name,'status',CASE direction WHEN 'in' THEN 'inside' WHEN 'out' THEN 'outside' ELSE 'no gate scan yet' END,'last_scan',last.last_scan)
        ORDER BY last.name) FILTER (WHERE last.user_id IS NOT NULL),'[]'::jsonb) AS residents_list
    FROM hostels h LEFT JOIN last ON last.hostel_id=h.id WHERE h.id=ANY($1::int[]) GROUP BY h.id,h.name ORDER BY h.id`, [hostelIds]);
}

// Rooms by type (seater), floors, and the rooms that still have a free bed.
async function roomOverview(pool, hostelIds, message = "") {
  // One compact line per hostel: rooms by seater with free beds and rent, plus floors.
  const wantFree = /\b(assign|move|shift|allot\w*|free|vacan\w*|empty|available|put|place|give)\b/i.test(String(message || ""));
  const [types, free] = await Promise.all([
    rowsOf(pool, `SELECT h.name AS hostel,
        string_agg(t.line, '; ' ORDER BY t.capacity) AS rooms_by_seater,
        (SELECT string_agg(DISTINCT floor_label, ', ') FROM rooms WHERE hostel_id=h.id) AS floors_with_rooms
      FROM hostels h JOIN (
        SELECT hostel_id,capacity,capacity||'-seater: '||COUNT(*)||' room(s), '||SUM(GREATEST(available_capacity,0))||' free bed(s), rent PKR '||
          COALESCE(MIN(monthly_rent)::text,'?')||CASE WHEN MAX(monthly_rent)<>MIN(monthly_rent) THEN '-'||MAX(monthly_rent) ELSE '' END AS line
        FROM rooms WHERE hostel_id=ANY($1::int[]) GROUP BY hostel_id,capacity) t ON t.hostel_id=h.id
      GROUP BY h.id,h.name ORDER BY h.name`, [hostelIds]),
    wantFree ? rowsOf(pool, `SELECT r.id AS room_id,h.name AS hostel,r.room_number AS room,r.floor_label AS floor,r.capacity AS seater,
        GREATEST(0,r.capacity-(SELECT COUNT(DISTINCT b.bed_number)::int FROM bookings b WHERE b.room_id=r.id AND b.status='confirmed' AND b.bed_number IS NOT NULL)) AS free_beds,r.monthly_rent AS rent_pkr
      FROM rooms r JOIN hostels h ON h.id=r.hostel_id WHERE r.hostel_id=ANY($1::int[]) AND r.available_capacity>0
      ORDER BY h.name,r.capacity,r.floor_label,r.room_number LIMIT 20`, [hostelIds]) : [],
  ]);
  return { room_types: types, ...(wantFree ? { rooms_with_free_beds: free } : {}) };
}

// Bigger sections are only read when the question is about them, so the
// request stays within the language model's size limit.
const TOPICS = {
  presence: /\b(present|inside|in the hostel|outside|out of the hostel|who is (?:in|out)|gate|attendance|scan\w*|checked? (?:in|out)|here now|at the moment|right now)\b/i,
  rooms: /\b(rooms?|beds?|seater|sharing|floors?|vacan\w*|free|empty|available|capacity|occupan\w*|assign|move|shift|allot\w*|rent of|price|single|double|triple)\b/i,
  announcements: /\b(announc\w*|notices?|notice board|posted)\b/i,
};
const about = (message, topic) => TOPICS[topic].test(String(message || ""));

let guardianDetailsFn = null;
/** index.js passes guardian_routes' guardianDetails() so staff see every guardian. */
function setGuardianDetails(fn) { guardianDetailsFn = typeof fn === "function" ? fn : null; }
async function withGuardians(rows, message) {
  if (!guardianDetailsFn) return rows;
  // Full guardian details for residents the user names; a short list for a few others.
  return Promise.all(rows.map(async (row, index) => {
    if (row.student_id == null || !mentioned(message, row.name)) return row;
    const list = await guardianDetailsFn(row.student_id).catch(() => []);
    const guardians = (list || []).map((g) => ({ name: g.name, relation: g.relation, phone: g.phone, email: g.email, cnic: g.cnic, city: g.city,
      has_login: g.has_login, login_email: g.login_email, primary: g.is_primary }));
    return { ...row, guardians };
  }));
}

async function studentSnapshot(pool, userId) {
  const [me] = await rowsOf(pool, `SELECT u.name,u.phone,u.email AS login_email,p.gender,p.university,p.department
    FROM users u LEFT JOIN student_profiles p ON p.user_id=u.id WHERE u.id=$1`, [userId]);
  const stays = await rowsOf(pool, `SELECT b.id AS booking_id,b.status AS booking_status,h.id AS hostel_id,h.name AS hostel,h.city,
      r.floor_label AS floor,r.room_number AS room,r.room_type,r.capacity AS beds_in_room,b.bed_number AS bed,r.monthly_rent AS room_rent_pkr
    FROM bookings b JOIN hostels h ON h.id=b.hostel_id LEFT JOIN rooms r ON r.id=b.room_id
    WHERE b.user_id=$1 AND b.status IN ('confirmed','pending') ORDER BY (b.status='confirmed') DESC,b.created_at DESC LIMIT 2`, [userId]);
  const hostelId = stays.find((s) => s.booking_status === "confirmed")?.hostel_id || stays[0]?.hostel_id || 0;
  const [rent, penalties, complaints, leave, roomChange, attendance, announcements, notifications, guardians, sharing, emergencies, wardens] = await Promise.all([
    rowsOf(pool, `SELECT i.id AS invoice_id,to_char(i.billing_month,'Mon YYYY') AS month,${PK_DATE("i.due_date")} AS due,i.amount AS amount_pkr,
        (CASE WHEN i.status='paid' THEN 0 ELSE GREATEST(i.amount-COALESCE((SELECT SUM(amount) FROM fee_receipt_allocations WHERE invoice_id=i.id),0)-COALESCE((SELECT SUM(amount) FROM warden_cash_fee_payments WHERE invoice_id=i.id AND voided_at IS NULL),0),0) END) AS balance_pkr,i.status
      FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id WHERE a.student_user_id=$1 AND i.status<>'cancelled'
      ORDER BY i.billing_month DESC LIMIT 6`, [userId]),
    rowsOf(pool, `SELECT id AS penalty_id,reason,amount AS amount_pkr,status,${PK_DATE("penalty_date")} AS date FROM warden_penalties
      WHERE student_user_id=$1 ORDER BY penalty_date DESC,id DESC LIMIT 6`, [userId]),
    rowsOf(pool, `SELECT id AS complaint_id,category,status,${PK_TIME("created_at")} AS submitted,left(description,120) AS description
      FROM complaints WHERE user_id=$1 ORDER BY created_at DESC LIMIT 6`, [userId]),
    rowsOf(pool, `SELECT id AS leave_request_id,status,left(reason,100) AS reason,${PK_TIME("created_at")} AS submitted
      FROM hostel_leave_requests WHERE student_user_id=$1 ORDER BY created_at DESC LIMIT 3`, [userId]),
    rowsOf(pool, `SELECT id AS room_change_request_id,status,left(reason,100) AS reason,${PK_TIME("created_at")} AS submitted
      FROM student_room_change_requests WHERE student_user_id=$1 ORDER BY created_at DESC LIMIT 3`, [userId]),
    rowsOf(pool, `SELECT CASE e.direction WHEN 'in' THEN 'entered the hostel' ELSE 'left the hostel' END AS event,${PK_TIME("e.occurred_at")} AS time
      FROM attendance_events e WHERE e.student_user_id=$1 ORDER BY e.occurred_at DESC LIMIT 5`, [userId]),
    rowsOf(pool, `SELECT title,left(body,200) AS body,${PK_TIME("created_at")} AS posted FROM announcements WHERE hostel_id=$1 ORDER BY created_at DESC LIMIT 10`, [hostelId]),
    rowsOf(pool, `SELECT title,left(body,140) AS body,read_at IS NOT NULL AS read,${PK_TIME("created_at")} AS time FROM notifications
      WHERE user_id=$1 ORDER BY created_at DESC LIMIT 6`, [userId]),
    rowsOf(pool, `SELECT u.id AS parent_user_id,u.name,COALESCE(l.relation,'guardian') AS relation,COALESCE(pp.phone,u.phone) AS phone
      FROM parent_student_links l JOIN users u ON u.id=l.parent_user_id LEFT JOIN parent_profiles pp ON pp.parent_user_id=u.id
      WHERE l.student_user_id=$1 AND l.status='active' ORDER BY l.is_primary DESC NULLS LAST,u.name`, [userId]),
    rowsOf(pool, `SELECT ${PK_TIME("expires_at")} AS sharing_until FROM location_sharing_sessions
      WHERE student_user_id=$1 AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at>NOW()) ORDER BY started_at DESC LIMIT 1`, [userId]),
    rowsOf(pool, `SELECT id AS emergency_id,alert_type,status,${PK_TIME("created_at")} AS sent FROM emergency_incidents
      WHERE student_user_id=$1 ORDER BY created_at DESC LIMIT 3`, [userId]),
    rowsOf(pool, `SELECT u.id AS warden_user_id,u.name,u.phone FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id
      WHERE wa.hostel_id=$1 ORDER BY u.name LIMIT 3`, [hostelId]),
  ]);
  const [rentOverview] = await rentSummary(pool, [userId]);
  return { ...today(), me: me || {}, my_stay: stays, rent_overview: rentOverview || {}, my_wardens: wardens, rent_invoices: rent, penalties, complaints, leave_requests: leave,
    room_change_requests: roomChange, latest_attendance: attendance, hostel_announcements: announcements, notifications,
    my_guardians: guardians, location_sharing: sharing.length ? sharing[0] : { sharing: false }, my_emergency_alerts: emergencies };
}

async function parentSnapshot(pool, userId) {
  const [profile] = await rowsOf(pool, `SELECT u.name,COALESCE(NULLIF(p.phone,''),u.phone) AS phone,p.relation,p.cnic,p.personal_email
    FROM users u LEFT JOIN parent_profiles p ON p.parent_user_id=u.id WHERE u.id=$1`, [userId]);
  // Round 19c: study details (the same ones the parent's child-details screen shows).
  const children = await rowsOf(pool, `SELECT u.id AS student_id,u.name,u.phone,u.email,h.id AS hostel_id,h.name AS hostel,r.floor_label AS floor,
      r.room_number AS room,b.bed_number AS bed,
      COALESCE(NULLIF(d.institute,''),NULLIF(sp.university,''),NULLIF(ba.university,'')) AS university,
      COALESCE(NULLIF(d.department,''),NULLIF(sp.department,''),NULLIF(ba.department,'')) AS department,
      COALESCE(NULLIF(pref.degree_program,''),NULLIF(ba.degree,'')) AS degree_program,
      COALESCE(NULLIF(pref.semester::text,''),NULLIF(ba.semester,'')) AS semester
    FROM parent_student_links l JOIN users u ON u.id=l.student_user_id
    LEFT JOIN LATERAL (SELECT * FROM bookings b WHERE b.user_id=u.id AND b.status IN ('confirmed','pending')
      ORDER BY (b.status='confirmed') DESC,b.created_at DESC LIMIT 1) b ON true
    LEFT JOIN hostels h ON h.id=b.hostel_id LEFT JOIN rooms r ON r.id=b.room_id
    LEFT JOIN student_profiles sp ON sp.user_id=u.id
    LEFT JOIN warden_student_records d ON d.student_user_id=u.id
    LEFT JOIN booking_applications ba ON ba.booking_id=b.id
    LEFT JOIN LATERAL (SELECT degree_program,semester FROM student_room_preferences p WHERE p.student_user_id=u.id
      ORDER BY p.updated_at DESC NULLS LAST LIMIT 1) pref ON true
    WHERE l.parent_user_id=$1 AND l.status='active' ORDER BY u.name`, [userId]);
  const ids = children.map((c) => c.student_id);
  const hostelIds = children.map((c) => c.hostel_id).filter(Boolean);
  if (!ids.length) return { ...today(), my_profile: profile || {}, children: [] };
  const [locations, attendance, rent, penalties, complaints, emergencies, announcements, meetings, notifications, wardens] = await Promise.all([
    rowsOf(pool, `SELECT s.student_user_id AS student_id,${PK_TIME("u.reported_at")} AS last_reported,u.latitude,u.longitude,
        'https://www.google.com/maps?q='||u.latitude||','||u.longitude AS map_link,COALESCE(${PK_TIME("s.expires_at")},'until your child stops sharing') AS sharing_until
      FROM location_sharing_sessions s JOIN LATERAL (SELECT * FROM location_sharing_updates x WHERE x.session_id=s.id ORDER BY x.reported_at DESC LIMIT 1) u ON true
      WHERE s.student_user_id=ANY($1::int[]) AND s.revoked_at IS NULL AND (s.expires_at IS NULL OR s.expires_at>NOW())`, [ids]),
    rowsOf(pool, `SELECT * FROM (SELECT e.student_user_id AS student_id,CASE e.direction WHEN 'in' THEN 'entered the hostel' ELSE 'left the hostel' END AS event,
        ${PK_TIME("e.occurred_at")} AS time,ROW_NUMBER() OVER (PARTITION BY e.student_user_id ORDER BY e.occurred_at DESC) AS n
      FROM attendance_events e WHERE e.student_user_id=ANY($1::int[])) x WHERE n<=3`, [ids]),
    rowsOf(pool, `SELECT a.student_user_id AS student_id,i.id AS invoice_id,to_char(i.billing_month,'Mon YYYY') AS month,${PK_DATE("i.due_date")} AS due,
        i.amount AS amount_pkr,(CASE WHEN i.status='paid' THEN 0 ELSE GREATEST(i.amount-COALESCE((SELECT SUM(amount) FROM fee_receipt_allocations WHERE invoice_id=i.id),0)-COALESCE((SELECT SUM(amount) FROM warden_cash_fee_payments WHERE invoice_id=i.id AND voided_at IS NULL),0),0) END) AS balance_pkr,i.status
      FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id WHERE a.student_user_id=ANY($1::int[]) AND i.status<>'cancelled'
      ORDER BY i.billing_month DESC LIMIT 8`, [ids]),
    rowsOf(pool, `SELECT student_user_id AS student_id,reason,amount AS amount_pkr,status,${PK_DATE("penalty_date")} AS date FROM warden_penalties
      WHERE student_user_id=ANY($1::int[]) ORDER BY penalty_date DESC LIMIT 6`, [ids]),
    rowsOf(pool, `SELECT user_id AS student_id,category,status,${PK_TIME("created_at")} AS submitted FROM complaints
      WHERE user_id=ANY($1::int[]) AND NOT COALESCE(is_anonymous,false) ORDER BY created_at DESC LIMIT 5`, [ids]),
    rowsOf(pool, `SELECT student_user_id AS student_id,alert_type,status,${PK_TIME("created_at")} AS sent,
        CASE WHEN latitude IS NOT NULL THEN 'https://www.google.com/maps?q='||latitude||','||longitude END AS map_link
      FROM emergency_incidents WHERE student_user_id=ANY($1::int[]) ORDER BY created_at DESC LIMIT 3`, [ids]),
    rowsOf(pool, `SELECT a.id AS announcement_id,h.name AS hostel,a.title,left(a.body,160) AS body,${PK_TIME("a.created_at")} AS posted
      FROM announcements a JOIN hostels h ON h.id=a.hostel_id WHERE a.hostel_id=ANY($1::int[]) ORDER BY a.created_at DESC LIMIT 10`, [hostelIds]),
    rowsOf(pool, `SELECT id AS meeting_id,student_user_id AS student_id,topic,status,mode,${PK_TIME("scheduled_for")} AS scheduled_for
      FROM parent_staff_meeting_requests WHERE parent_user_id=$1 ORDER BY created_at DESC LIMIT 3`, [userId]),
    rowsOf(pool, `SELECT title,left(body,140) AS body,read_at IS NOT NULL AS read,${PK_TIME("created_at")} AS time FROM notifications
      WHERE user_id=$1 ORDER BY created_at DESC LIMIT 6`, [userId]),
    rowsOf(pool, `SELECT wa.hostel_id,u.name,u.phone,u.email FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id
      WHERE wa.hostel_id=ANY($1::int[]) ORDER BY u.name`, [hostelIds]),
  ]);
  const rentOverview = await rentSummary(pool, ids);
  const byChild = (list) => (id) => list.filter((row) => row.student_id === id).map(({ student_id, n, ...rest }) => rest);
  return {
    ...today(),
    my_profile: profile || {},
    // Round 20: the count helps the model cover every child.
    number_of_children: children.length,
    children_names: children.map((c) => c.name),
    children: children.map((child) => ({
      ...child,
      rent_overview: (({ student_id, ...rest }) => rest)(rentOverview.find((r) => r.student_id === child.student_id) || {}),
      wardens: wardens.filter((w) => w.hostel_id === child.hostel_id).map(({ hostel_id, ...w }) => w),
      live_location: locations.find((l) => l.student_id === child.student_id)
        ? (({ student_id, ...rest }) => rest)(locations.find((l) => l.student_id === child.student_id))
        : { sharing: false, note: "The child is not sharing their live location right now. Mention their latest gate scan from latest_attendance instead." },
      latest_attendance: byChild(attendance)(child.student_id),
      rent_invoices: byChild(rent)(child.student_id),
      penalties: byChild(penalties)(child.student_id),
      complaints: byChild(complaints)(child.student_id),
      emergency_alerts: byChild(emergencies)(child.student_id),
    })),
    hostel_announcements: announcements, meeting_requests: meetings, notifications,
  };
}

async function wardenSnapshot(pool, userId, message) {
  const hostels = await rowsOf(pool, `SELECT h.id AS hostel_id,h.name AS hostel,h.city,h.address,h.hostel_type,h.floors,h.contact_phone,
      (SELECT COUNT(*)::int FROM rooms WHERE hostel_id=h.id) AS rooms,
      (SELECT COALESCE(SUM(capacity),0)::int FROM rooms WHERE hostel_id=h.id) AS total_beds,
      GREATEST(0,(SELECT COALESCE(SUM(capacity),0)::int FROM rooms WHERE hostel_id=h.id)-(SELECT COUNT(DISTINCT (b.room_id,b.bed_number))::int FROM bookings b JOIN rooms rm ON rm.id=b.room_id AND rm.hostel_id=h.id WHERE b.hostel_id=h.id AND b.status='confirmed' AND b.bed_number IS NOT NULL)) AS free_beds
    FROM warden_assignments wa JOIN hostels h ON h.id=wa.hostel_id
    WHERE wa.warden_user_id=$1 ORDER BY h.id`, [userId]);
  const ids = hostels.map((h) => h.hostel_id);
  if (!ids.length) return { my_hostels: [] };
  const [students, pending, complaints, leave, roomChange, receipts, unpaid, emergencies, penalties, announcements, present, rooms, paid] = await Promise.all([
    staffStudents(pool, ids),
    rowsOf(pool, `SELECT b.id AS booking_id,u.name AS student,${PK_TIME("b.created_at")} AS requested FROM bookings b JOIN users u ON u.id=b.user_id
      WHERE b.hostel_id=ANY($1::int[]) AND b.status='pending' ORDER BY b.created_at DESC LIMIT 8`, [ids]),
    rowsOf(pool, `SELECT c.id AS complaint_id,CASE WHEN c.is_anonymous THEN 'Anonymous' ELSE u.name END AS student,c.category,c.status,
        left(c.description,100) AS description,${PK_TIME("c.created_at")} AS submitted
      FROM complaints c JOIN users u ON u.id=c.user_id WHERE c.hostel_id=ANY($1::int[]) AND c.status NOT IN ('resolved','closed')
      ORDER BY c.created_at DESC LIMIT 10`, [ids]),
    rowsOf(pool, `SELECT l.id AS leave_request_id,u.name AS student,left(l.reason,100) AS reason,${PK_TIME("l.created_at")} AS submitted
      FROM hostel_leave_requests l JOIN users u ON u.id=l.student_user_id WHERE l.hostel_id=ANY($1::int[]) AND l.status='pending' ORDER BY l.created_at DESC LIMIT 8`, [ids]),
    rowsOf(pool, `SELECT q.id AS room_change_request_id,u.name AS student,left(q.reason,100) AS reason,${PK_TIME("q.created_at")} AS submitted
      FROM student_room_change_requests q JOIN users u ON u.id=q.student_user_id WHERE q.hostel_id=ANY($1::int[]) AND q.status='pending' ORDER BY q.created_at DESC LIMIT 8`, [ids]),
    rowsOf(pool, `SELECT r.id AS receipt_id,u.name AS student,r.amount AS amount_pkr,r.payment_method,${PK_TIME("r.created_at")} AS submitted
      FROM fee_receipt_submissions r JOIN users u ON u.id=r.student_user_id WHERE r.hostel_id=ANY($1::int[]) AND r.status='submitted' ORDER BY r.created_at DESC LIMIT 8`, [ids]),
    unpaidInvoices(pool, ids),
    rowsOf(pool, `SELECT e.id AS emergency_id,u.name AS student,e.alert_type,e.status,${PK_TIME("e.created_at")} AS sent,
        CASE WHEN e.latitude IS NOT NULL THEN 'https://www.google.com/maps?q='||e.latitude||','||e.longitude END AS map_link
      FROM emergency_incidents e JOIN users u ON u.id=e.student_user_id WHERE e.hostel_id=ANY($1::int[]) AND e.status IN ('active','acknowledged','escalated')
      ORDER BY e.created_at DESC LIMIT 5`, [ids]),
    rowsOf(pool, `SELECT p.id AS penalty_id,u.name AS student,p.reason,p.amount AS amount_pkr,p.status,${PK_DATE("p.penalty_date")} AS date
      FROM warden_penalties p JOIN users u ON u.id=p.student_user_id WHERE p.hostel_id=ANY($1::int[]) ORDER BY p.penalty_date DESC,p.id DESC LIMIT 8`, [ids]),
    rowsOf(pool, `SELECT title,left(body,160) AS body,${PK_TIME("created_at")} AS posted FROM announcements WHERE hostel_id=ANY($1::int[]) ORDER BY created_at DESC LIMIT ${about(message, "announcements") ? 10 : 3}`, [ids]),
    about(message, "presence") ? presence(pool, ids) : null,
    about(message, "rooms") && !/\b(how (?:do|can|to)|steps?)\b/i.test(message) ? roomOverview(pool, ids, message) : {},
    paidThisMonth(pool, ids),
  ]);
  return { ...today(), my_hostels: hostels, ...(present ? { residents_present_now: present } : {}), ...rooms, rent_paid_this_month: paid, residents: await withGuardians(focusList(students, message, briefStudent), message), pending_bookings: pending, open_complaints: complaints,
    pending_leave_requests: leave, pending_room_change_requests: roomChange, receipts_waiting_review: receipts, unpaid_rent: unpaid,
    open_emergencies: emergencies, penalties, latest_announcements: announcements };
}

async function ownerSnapshot(pool, userId, message) {
  const hostels = await rowsOf(pool, `SELECT h.id AS hostel_id,h.name AS hostel,h.publication_status AS listing_status,h.city,h.address,h.hostel_type,
      h.floors,h.contact_phone,(SELECT COUNT(*)::int FROM rooms WHERE hostel_id=h.id) AS rooms,
      (SELECT COALESCE(SUM(capacity),0)::int FROM rooms WHERE hostel_id=h.id) AS total_beds,
      GREATEST(0,(SELECT COALESCE(SUM(capacity),0)::int FROM rooms WHERE hostel_id=h.id)-(SELECT COUNT(DISTINCT (b.room_id,b.bed_number))::int FROM bookings b JOIN rooms rm ON rm.id=b.room_id AND rm.hostel_id=h.id WHERE b.hostel_id=h.id AND b.status='confirmed' AND b.bed_number IS NOT NULL)) AS free_beds,
      (SELECT COUNT(*)::int FROM bookings WHERE hostel_id=h.id AND status='confirmed') AS residents
    FROM hostel_owners ho JOIN hostels h ON h.id=ho.hostel_id WHERE ho.owner_user_id=$1 ORDER BY h.id`, [userId]);
  const ids = hostels.map((h) => h.hostel_id);
  if (!ids.length) return { my_hostels: [] };
  // Contact and address details only when asked, so many hostels stay compact.
  if (!/\b(address|contact|phone|city|located|location|where|type|boys|girls)\b/i.test(String(message || "")))
    for (const h of hostels) for (const k of ["address", "contact_phone", "city", "hostel_type"]) delete h[k];
  const askedComplaints = /\b(complain\w*|issues?|problems?)\b/i.test(String(message || ""));
  const [students, wardens, pending, unpaid, complaints, emergencies, revenue, present, rooms, announcements, paid] = await Promise.all([
    staffStudents(pool, ids),
    rowsOf(pool, `SELECT u.id AS warden_user_id,u.name,u.phone,u.email AS login_email,u.account_status,h.name AS hostel FROM warden_assignments wa
      JOIN users u ON u.id=wa.warden_user_id JOIN hostels h ON h.id=wa.hostel_id WHERE wa.hostel_id=ANY($1::int[]) ORDER BY h.name,u.name`, [ids]),
    rowsOf(pool, `SELECT b.id AS booking_id,u.name AS student,h.name AS hostel,${PK_TIME("b.created_at")} AS requested FROM bookings b
      JOIN users u ON u.id=b.user_id JOIN hostels h ON h.id=b.hostel_id WHERE b.hostel_id=ANY($1::int[]) AND b.status='pending' ORDER BY b.created_at DESC LIMIT 8`, [ids]),
    unpaidInvoices(pool, ids),
    rowsOf(pool, `SELECT c.id AS complaint_id,CASE WHEN c.is_anonymous THEN 'Anonymous' ELSE u.name END AS student,c.category,c.status,
        left(c.description,${askedComplaints ? 100 : 40}) AS description,${PK_TIME("c.created_at")} AS submitted
      FROM complaints c JOIN users u ON u.id=c.user_id WHERE c.hostel_id=ANY($1::int[]) AND c.status NOT IN ('resolved','closed')
      ORDER BY c.created_at DESC LIMIT ${askedComplaints ? 8 : 3}`, [ids]),
    rowsOf(pool, `SELECT e.id AS emergency_id,u.name AS student,e.alert_type,e.status,${PK_TIME("e.created_at")} AS sent FROM emergency_incidents e
      JOIN users u ON u.id=e.student_user_id WHERE e.hostel_id=ANY($1::int[]) AND e.status IN ('active','acknowledged','escalated') ORDER BY e.created_at DESC LIMIT 5`, [ids]),
    rowsOf(pool, `SELECT COALESCE(SUM(x.amount),0) AS collected_this_month_pkr FROM (
        SELECT a.amount FROM fee_receipt_allocations a JOIN fee_invoices i ON i.id=a.invoice_id JOIN student_fee_assignments fa ON fa.id=i.assignment_id
          JOIN hostel_fee_schedules s ON s.id=fa.schedule_id WHERE s.hostel_id=ANY($1::int[]) AND date_trunc('month',a.allocated_at)=date_trunc('month',NOW())
        UNION ALL SELECT amount FROM warden_cash_fee_payments WHERE hostel_id=ANY($1::int[]) AND voided_at IS NULL AND date_trunc('month',received_on)=date_trunc('month',NOW())
      ) x`, [ids]),
    about(message, "presence") ? presence(pool, ids) : null,
    about(message, "rooms") && !/\b(how (?:do|can|to)|steps?)\b/i.test(message) ? roomOverview(pool, ids, message) : {},
    about(message, "announcements") ? rowsOf(pool, `SELECT h.name AS hostel,a.title,left(a.body,160) AS body,${PK_TIME("a.created_at")} AS posted FROM announcements a JOIN hostels h ON h.id=a.hostel_id
      WHERE a.hostel_id=ANY($1::int[]) ORDER BY a.created_at DESC LIMIT 8`, [ids]) : null,
    /\b(paid|payments?|collected|received|rent|fees?|dues?)\b/i.test(String(message || "")) ? paidThisMonth(pool, ids) : null,
  ]);
  return { ...today(), my_hostels: hostels, ...(present ? { residents_present_now: present } : {}), ...rooms,
    ...(announcements ? { latest_announcements: announcements } : {}),
    ...(paid ? { rent_paid_this_month: paid } : {}),
    students: await withGuardians(focusList(students, message, briefStudent), message), wardens, pending_bookings: pending,
    unpaid_rent: unpaid, open_complaints: complaints, open_emergencies: emergencies, rent_collected_this_month: revenue[0] || {} };
}

const briefStudent = ({ student_id, booking_id, name, phone, hostel, floor, room, room_seater, bed, guardian_name, guardian_phone }) =>
  ({ student_id, booking_id, name, phone, hostel, floor, room, room_seater, bed, guardian_name, guardian_phone });
function staffStudents(pool, hostelIds) {
  return rowsOf(pool, `SELECT u.id AS student_id,b.id AS booking_id,u.name,u.phone,h.name AS hostel,r.floor_label AS floor,r.room_number AS room,r.capacity AS room_seater,b.bed_number AS bed,
      NULLIF(CASE WHEN ba.student_email ILIKE '%@staybuddy.local' THEN NULL ELSE ba.student_email END,'') AS personal_email,u.email AS login_email,
      ba.student_cnic AS cnic,ba.student_city AS city,ba.university,ba.department,ba.semester,
      ba.parent_name AS guardian_name,ba.parent_relation AS guardian_relation,ba.parent_phone AS guardian_phone
    FROM bookings b JOIN users u ON u.id=b.user_id JOIN hostels h ON h.id=b.hostel_id LEFT JOIN rooms r ON r.id=b.room_id
    LEFT JOIN booking_applications ba ON ba.booking_id=b.id
    WHERE b.hostel_id=ANY($1::int[]) AND b.status='confirmed' ORDER BY h.name,r.floor_label NULLS LAST,r.room_number NULLS LAST,u.name LIMIT 80`, [hostelIds]);
}
function unpaidInvoices(pool, hostelIds) {
  return rowsOf(pool, `SELECT i.id AS invoice_id,u.name AS student,to_char(i.billing_month,'Mon YYYY') AS month,${PK_DATE("i.due_date")} AS due,
      (CASE WHEN i.status='paid' THEN 0 ELSE GREATEST(i.amount-COALESCE((SELECT SUM(amount) FROM fee_receipt_allocations WHERE invoice_id=i.id),0)-COALESCE((SELECT SUM(amount) FROM warden_cash_fee_payments WHERE invoice_id=i.id AND voided_at IS NULL),0),0) END) AS balance_pkr,i.status
    FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id JOIN hostel_fee_schedules s ON s.id=a.schedule_id
    JOIN users u ON u.id=a.student_user_id
    WHERE s.hostel_id=ANY($1::int[]) AND i.status NOT IN ('paid','cancelled','void') ORDER BY i.due_date,i.id LIMIT 12`, [hostelIds]);
}

// Round 20: every rent payment counted for this month (verified receipts, cash or
// other recorded payments, and bills marked paid), so "who paid rent this month" is complete.
function paidThisMonth(pool, hostelIds) {
  return rowsOf(pool, `WITH d AS (SELECT date_trunc('month',(NOW() AT TIME ZONE 'Asia/Karachi')::date) AS m),
    x AS (
      SELECT a.invoice_id,a.amount,(a.allocated_at AT TIME ZONE 'Asia/Karachi')::date AS paid_on,'Receipt (verified)' AS method FROM fee_receipt_allocations a
      UNION ALL SELECT c.invoice_id,c.amount,c.received_on,COALESCE(c.payment_method,'Cash') FROM warden_cash_fee_payments c WHERE c.voided_at IS NULL
      UNION ALL SELECT i.id,i.amount,(i.updated_at AT TIME ZONE 'Asia/Karachi')::date,'Marked paid' FROM fee_invoices i
        WHERE i.status='paid' AND NOT EXISTS (SELECT 1 FROM fee_receipt_allocations WHERE invoice_id=i.id)
          AND NOT EXISTS (SELECT 1 FROM warden_cash_fee_payments WHERE invoice_id=i.id AND voided_at IS NULL))
    SELECT u.name AS student,h.name AS hostel,x.amount AS amount_pkr,to_char(x.paid_on,'DD Mon YYYY') AS paid_on,x.method,to_char(i.billing_month,'Mon YYYY') AS rent_for
      FROM x JOIN fee_invoices i ON i.id=x.invoice_id JOIN student_fee_assignments fa ON fa.id=i.assignment_id
      JOIN hostel_fee_schedules s ON s.id=fa.schedule_id JOIN hostels h ON h.id=s.hostel_id JOIN users u ON u.id=fa.student_user_id, d
     WHERE s.hostel_id=ANY($1::int[]) AND (date_trunc('month',x.paid_on)=d.m OR date_trunc('month',i.billing_month)=d.m)
     ORDER BY x.paid_on DESC,u.name LIMIT 25`, [hostelIds]);
}

async function snapshot(pool, user, message) {
  if (!user) return null;
  const builders = { student: studentSnapshot, parent: parentSnapshot, warden: wardenSnapshot, owner: ownerSnapshot };
  const build = builders[user.role];
  if (!build) return null;
  const data = await build(pool, user.id, message);
  // Round 20: every role sees who they are signed in as ("what is my name?").
  const [account] = await rowsOf(pool, `SELECT u.name,u.email AS login_email,u.phone,u.role,${PK_TIME("u.created_at")} AS account_created
    FROM users u WHERE u.id=$1`, [user.id]);
  data.me = { ...(account || {}), ...(data.me || {}) };
  if (data.me.role === "parent") data.me.role = "guardian";
  if (data.me.role === "student") data.me.role = "resident";
  // Round 20: a resident's full guardian list (father, mother, brother...), including guardians without a login.
  if (user.role === "student" && guardianDetailsFn) {
    const list = await guardianDetailsFn(user.id).catch(() => null);
    if (Array.isArray(list) && list.length) data.my_guardians = list.map((g) => ({ name: g.name, relation: g.relation, phone: g.phone, email: g.email,
      cnic: g.cnic, city: g.city, primary: g.is_primary, has_login: g.has_login }));
  }
  return { type: "my_dashboard", records: [data],
    note: `Everything this ${user.role} can see on their own StayBuddy dashboard, read live just now. Answer any question about it directly. Ids are for actions only: do not show them unless the user needs one.` };
}

// ---------------------------------------------------------------------------
// Action catalog. args marked ? are optional.
const CATALOG = {
  owner: {
    edit_student: "student_id, name?, phone?, personal_email?, cnic?, city?, university?, department?, semester?, guardian_name?, guardian_phone?, guardian_relation?",
    approve_booking: "booking_id", reject_booking: "booking_id",
    send_rent_reminder: "invoice_id", record_rent_payment: "invoice_id, amount, method (Cash|Bank Transfer|JazzCash|EasyPaisa|SadaPay)",
    pause_listing: "hostel_id", publish_listing: "hostel_id",
    disable_warden: "warden_user_id", enable_warden: "warden_user_id", reset_warden_password: "warden_user_id",
    post_announcement: "hostel_id, title, body", reply_to_complaint: "complaint_id, message",
    update_emergency: "emergency_id, status (acknowledged|resolved), note?",
    assign_room: "student_id, room_id? (from rooms_with_free_beds), seater? (beds per room, e.g. 2 for a 2-seater; used when no room_id is given)",
    create_room: "hostel_id, room_number, floor (e.g. Ground Floor, 1st Floor), beds (1-12), monthly_rent (PKR)",
  },
  warden: {
    edit_student: "student_id, name?, phone?, personal_email?, cnic?, city?, university?, department?, guardian_name?, guardian_phone?, guardian_relation?",
    post_announcement: "title, body", review_leave_request: "leave_request_id, decision (approved|rejected), note?",
    review_room_change: "room_change_request_id, decision (approved|rejected)",
    update_complaint: "complaint_id, status (in_progress|resolved)", reply_to_complaint: "complaint_id, message",
    review_receipt: "receipt_id, decision (verified|rejected), note?", record_rent_payment: "invoice_id, amount, note?",
    add_penalty: "student_id, reason, amount", mark_penalty_paid: "penalty_id, method (Cash|Online)",
    update_emergency: "emergency_id, status (acknowledged|resolved), note?",
    message_student: "student_id, message", message_parent: "student_id, message",
    set_meal_menu: "day (Monday..Sunday), meal (breakfast|lunch|dinner), menu (the food text, e.g. Tea/Bread)",
  },
  student: {
    submit_complaint: "description, category? (maintenance|cleanliness|food|security|noise|internet|other)",
    reply_to_complaint: "complaint_id, message", request_leave: "reason", request_room_change: "reason",
    update_my_profile: "name?, phone?, personal_email?, university?, department?, semester?",
    message_warden: "message", message_parent: "message, parent_user_id?",
  },
  parent: {
    message_child: "student_id, message", message_warden: "student_id, message",
    call_child: "student_id (use when the parent wants to call/phone/ring their child; the button opens the phone dialer)",
    call_warden: "student_id (use when the parent wants to call the child's warden)",
    request_meeting: "student_id, date_time (YYYY-MM-DD HH:MM, future), mode (in_person|voice), topic",
    notify_when_child_returns: "student_id",
    acknowledge_announcement: "announcement_id, student_id", cancel_meeting: "meeting_id (from meeting_requests)",
    update_my_profile: "name?, phone?, personal_email?, relation? (father|mother|sibling|guardian), cnic?",
  },
};

function catalogPrompt(role) {
  const actions = CATALOG[role];
  if (!actions) return "";
  return `ACTIONS this ${role} can ask you to do (the app turns each into a button with a Confirm step; nothing happens until the user confirms):\n`
    + Object.entries(actions).map(([name, args]) => `- ${name}(${args})`).join("\n")
    + `\nWhen the user clearly asks you to do one of these, add it to "actions" with args_json as a JSON object using ids from my_dashboard (never invent ids; if you cannot tell which record they mean, ask instead). Only include args the user gave or that are needed. Never claim the change is done; say they can tap the button to confirm. If they ask for something outside this list, explain how to do it in the app.`;
}

const str = (v, max = 1000) => (v == null ? "" : String(v).trim().slice(0, max));
const idem = () => crypto.randomUUID();
const api = (fields) => ({ type: "api", requires_confirmation: true, ...fields });
const execute = (name, args, label, success, extra = {}) => api({ id: `agent_${name}:${crypto.createHash("sha1").update(JSON.stringify(args)).digest("hex").slice(0, 10)}`,
  target: name, label, method: "POST", path: "/api/assistant/execute", body: { action: name, args }, success_message: success, ...extra });
const changeList = (args, keys) => keys.filter((k) => args[k] != null && str(args[k]) !== "").map((k) => `${k.replace(/_/g, " ")} to ${str(args[k], 80)}`).join(", ");
const pick = (args, keys) => Object.fromEntries(keys.filter((k) => args[k] != null && str(args[k]) !== "").map((k) => [k, str(args[k], 240)]));

const EDIT_KEYS = ["name", "phone", "personal_email", "cnic", "city", "university", "department", "semester", "guardian_name", "guardian_phone", "guardian_relation"];

// Turns model proposals into buttons. data is the user's my_dashboard snapshot.
function buildActions(user, proposals, data) {
  if (!user || !data || !Array.isArray(proposals)) return [];
  const allowed = CATALOG[user.role] || {};
  const out = [];
  const find = (list, key, id) => (Array.isArray(list) ? list : []).find((row) => Number(row[key]) === Number(id));
  for (const proposal of proposals.slice(0, 4)) {
    const name = str(proposal?.name, 60);
    // Round 19f: any change endpoint this role may call (checked against the route list).
    if (name === "api_call") {
      let a = {};
      try { a = typeof proposal.args_json === "string" ? JSON.parse(proposal.args_json || "{}") : (proposal.args || {}); } catch (_) { continue; }
      const action = require("./route_catalog").buildApiCall(user.role, a);
      if (action) out.push(action);
      continue;
    }
    if (!allowed[name]) continue;
    let args = {};
    try { args = typeof proposal.args_json === "string" ? JSON.parse(proposal.args_json || "{}") : (proposal.args || {}); } catch (_) { continue; }
    if (!args || typeof args !== "object") continue;
    const a = build(user.role, name, args, data, find);
    if (a) out.push(a);
  }
  return out;
}

function build(role, name, args, d, find) {
  const students = d.students || d.residents || [];
  const student = args.student_id != null ? find(students, "student_id", args.student_id) : null;
  switch (`${role}:${name}`) {
    case "owner:edit_student": case "warden:edit_student": {
      if (!student) return null;
      const keys = role === "owner" ? EDIT_KEYS : EDIT_KEYS.filter((k) => k !== "semester");
      const changes = pick(args, keys);
      if (!Object.keys(changes).length) return null;
      return execute("edit_student", { student_id: student.student_id, changes },
        `Update ${student.name}: ${changeList(changes, Object.keys(changes))}`, `${student.name}'s details were updated.`);
    }
    case "owner:approve_booking": { const b = find(d.pending_bookings, "booking_id", args.booking_id); if (!b) return null;
      return api({ id: `issue_access:${b.booking_id}`, target: "issue_hostel_access", label: `Approve booking #${b.booking_id} (${b.student}) and issue hostel access`,
        method: "POST", path: `/api/owner/bookings/${b.booking_id}/hostel-access-credentials`, body: {}, success_message: `Hostel access issued to ${b.student}.` }); }
    case "owner:reject_booking": { const b = find(d.pending_bookings, "booking_id", args.booking_id); if (!b) return null;
      return api({ id: `reject_booking:${b.booking_id}`, target: "reject_booking", label: `Reject booking #${b.booking_id} (${b.student})`,
        method: "PATCH", path: `/api/owner/bookings/${b.booking_id}`, body: { status: "rejected" }, success_message: `Booking #${b.booking_id} rejected.` }); }
    case "owner:assign_room": {
      if (!student || !student.booking_id) return null;
      const free = (d.rooms_with_free_beds || []).filter((r) => Number(r.free_beds) > 0 && r.hostel === student.hostel);
      const seater = Number(args.seater);
      const room = args.room_id != null ? free.find((r) => Number(r.room_id) === Number(args.room_id))
        : free.find((r) => Number(r.seater) === seater && String(r.room) !== String(student.room));
      if (!room) return null;
      return api({ id: `assign_room:${student.booking_id}:${room.room_id}`, target: "assign_room",
        label: `Move ${student.name} to room ${room.room} (${room.seater}-seater, ${room.floor}${room.rent_pkr != null ? `, PKR ${Math.round(Number(room.rent_pkr))}/month` : ""})`,
        method: "POST", path: `/api/bookings/${student.booking_id}/assign-room`, body: { room_id: room.room_id },
        success_message: `${student.name} now has a bed in room ${room.room}.` }); }
    case "owner:create_room": {
      const h = find(d.my_hostels, "hostel_id", args.hostel_id) || (d.my_hostels?.length === 1 ? d.my_hostels[0] : null);
      const number = str(args.room_number, 20), floor = str(args.floor, 80) || "Ground Floor";
      const beds = Number(args.beds), rent = Number(args.monthly_rent);
      if (!h || !number || !Number.isInteger(beds) || beds < 1 || beds > 12 || !Number.isInteger(rent) || rent < 0) return null;
      return api({ id: `create_room:${h.hostel_id}:${number}`, target: "create_room",
        label: `Create room ${number} in ${h.hostel}: ${beds}-seater on ${floor}, PKR ${rent}/month`,
        method: "POST", path: "/api/rooms", body: { hostel_id: h.hostel_id, room_number: number, floor_label: floor, capacity: beds,
          room_type: `${beds} Seater`, monthly_rent: rent, amenities: [] },
        success_message: `Room ${number} was created with ${beds} bed${beds === 1 ? "" : "s"}.` }); }
    case "owner:send_rent_reminder": { const i = find(d.unpaid_rent, "invoice_id", args.invoice_id); if (!i) return null;
      return api({ id: `rent_reminder:${i.invoice_id}`, target: "rent_reminder", label: `Send a rent reminder to ${i.student} (${i.month}, PKR ${Math.round(Number(i.balance_pkr))})`,
        method: "POST", path: `/api/owner/fee-invoices/${i.invoice_id}/reminders`, body: {}, success_message: `Reminder sent to ${i.student}.` }); }
    case "owner:record_rent_payment": case "warden:record_rent_payment": {
      const i = find(d.unpaid_rent, "invoice_id", args.invoice_id); const amount = Number(args.amount);
      if (!i || !(amount > 0)) return null;
      const today = new Date().toISOString().slice(0, 10);
      const method = ["Cash", "Bank Transfer", "JazzCash", "EasyPaisa", "SadaPay"].includes(args.method) ? args.method : "Cash";
      return api({ id: `record_payment:${i.invoice_id}:${amount}`, target: "record_rent_payment", label: `Record PKR ${amount} paid by ${i.student} for ${i.month}`,
        method: "POST", path: role === "owner" ? "/api/owner/cash-fee-payments" : "/api/warden/cash-fee-payments",
        body: role === "owner" ? { invoice_id: i.invoice_id, amount, received_on: today, payment_method: method } : { invoice_id: i.invoice_id, amount, received_on: today, note: str(args.note) || "Recorded through the StayBuddy assistant" },
        success_message: `Payment recorded for ${i.student}.` }); }
    case "owner:pause_listing": case "owner:publish_listing": {
      const h = find(d.my_hostels, "hostel_id", args.hostel_id); if (!h) return null;
      const pause = name === "pause_listing";
      return api({ id: `${name}:${h.hostel_id}`, target: name, label: pause ? `Pause the listing for ${h.hostel}` : `Publish ${h.hostel} (make it live)`,
        method: "PATCH", path: `/api/owner/hostels/${h.hostel_id}`, body: { publication_status: pause ? "suspended" : "published" },
        success_message: pause ? `${h.hostel} is paused.` : `${h.hostel} is live again.` }); }
    case "owner:disable_warden": case "owner:enable_warden": {
      const w = find(d.wardens, "warden_user_id", args.warden_user_id); if (!w) return null;
      const off = name === "disable_warden";
      return api({ id: `${name}:${w.warden_user_id}`, target: name, label: off ? `Disable warden ${w.name}` : `Re-enable warden ${w.name}`,
        method: "PATCH", path: `/api/owner/wardens/${w.warden_user_id}`, body: { account_status: off ? "disabled" : "active" }, urgent: off,
        success_message: off ? `${w.name} can no longer log in.` : `${w.name} can log in again.` }); }
    case "owner:reset_warden_password": { const w = find(d.wardens, "warden_user_id", args.warden_user_id); if (!w) return null;
      return api({ id: `reset_warden:${w.warden_user_id}`, target: name, label: `Reset the password for warden ${w.name}`,
        method: "POST", path: `/api/owner/wardens/${w.warden_user_id}/reset-password`, body: {}, success_message: `New temporary password created for ${w.name}.` }); }
    case "warden:set_meal_menu": {
      const days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
      const dayText = String(args.day || "").trim().toLowerCase();
      const day = days.findIndex((x) => x === dayText || x.slice(0, 3) === dayText.slice(0, 3)) + 1;
      const meal = String(args.meal || "").trim().toLowerCase();
      const menu = str(args.menu, 500);
      if (!day || !["breakfast", "lunch", "dinner"].includes(meal) || !menu || menu.length < 2) return null;
      const dayName = days[day - 1][0].toUpperCase() + days[day - 1].slice(1);
      return api({ id: `meal_menu:${day}:${meal}`, target: "set_meal_menu", label: `Set ${dayName} ${meal} to "${menu}"`,
        method: "PUT", path: "/api/warden/meal-timetable", body: { day_of_week: day, meal_key: meal, menu_text: menu },
        success_message: `${dayName} ${meal} updated.` }); }
    case "owner:post_announcement": case "warden:post_announcement": {
      const h = role === "owner" ? find(d.my_hostels, "hostel_id", args.hostel_id) || (d.my_hostels?.length === 1 ? d.my_hostels[0] : null) : d.my_hostels?.[0];
      const title = str(args.title, 120), body = str(args.body, 2000);
      if (!h || !title || !body) return null;
      return api({ id: `announce:${h.hostel_id}:${title.slice(0, 20)}`, target: "post_announcement", label: `Post announcement "${title}" to ${h.hostel}`,
        method: "POST", path: "/api/announcements", body: { hostel_id: h.hostel_id, title, body, audience: "residents" }, success_message: "Announcement posted to residents." }); }
    case "owner:reply_to_complaint": case "warden:reply_to_complaint": case "student:reply_to_complaint": {
      const list = role === "student" ? d.complaints : d.open_complaints; const c = find(list, "complaint_id", args.complaint_id); const message = str(args.message, 2000);
      if (!c || !message) return null;
      return api({ id: `complaint_reply:${c.complaint_id}`, target: "complaint_comment", label: `Reply to complaint #${c.complaint_id}: "${message.slice(0, 60)}"`,
        method: "POST", path: role === "student" ? `/api/chat/complaints/${c.complaint_id}/comments` : `/api/complaints/${c.complaint_id}/comments`,
        body: role === "student" ? { message } : { message, kind: "comment" }, success_message: "Your reply was added to the complaint." }); }
    case "owner:update_emergency": case "warden:update_emergency": {
      const e = find(d.open_emergencies, "emergency_id", args.emergency_id); const status = ["acknowledged", "resolved"].includes(args.status) ? args.status : null;
      if (!e || !status) return null;
      return api({ id: `emergency:${e.emergency_id}:${status}`, target: name, label: `Mark ${e.student}'s emergency as ${status}`, method: "PATCH",
        path: `/api/emergencies/${e.emergency_id}`, body: { status, reason: str(args.note, 500) || undefined }, urgent: true, success_message: `Emergency marked ${status}.` }); }
    case "warden:review_leave_request": { const l = find(d.pending_leave_requests, "leave_request_id", args.leave_request_id);
      const decision = ["approved", "rejected"].includes(args.decision) ? args.decision : null; if (!l || !decision) return null;
      return api({ id: `review_leave:${l.leave_request_id}:${decision}`, target: "review_leave", label: `${decision === "approved" ? "Approve" : "Reject"} ${l.student}'s leave request`,
        method: "POST", path: `/api/warden/leave-requests/${l.leave_request_id}/review`, body: { decision, note: str(args.note, 500) }, success_message: `Leave request ${decision}.` }); }
    case "warden:review_room_change": { const q = find(d.pending_room_change_requests, "room_change_request_id", args.room_change_request_id);
      const decision = ["approved", "rejected"].includes(args.decision) ? args.decision : null; if (!q || !decision) return null;
      return api({ id: `review_room_change:${q.room_change_request_id}:${decision}`, target: "review_room_change", label: `${decision === "approved" ? "Approve" : "Reject"} ${q.student}'s room change request`,
        method: "PATCH", path: `/api/warden/room-change-requests/${q.room_change_request_id}`, body: { status: decision }, success_message: `Room change request ${decision}.` }); }
    case "warden:update_complaint": { const c = find(d.open_complaints, "complaint_id", args.complaint_id);
      const status = ["in_progress", "resolved"].includes(args.status) ? args.status : null; if (!c || !status) return null;
      return api({ id: `complaint_status:${c.complaint_id}:${status}`, target: "update_complaint", label: `Mark complaint #${c.complaint_id} (${c.student}) as ${status.replace("_", " ")}`,
        method: "PATCH", path: `/api/warden/complaints/${c.complaint_id}`, body: { status }, success_message: `Complaint marked ${status.replace("_", " ")}.` }); }
    case "warden:review_receipt": { const r = find(d.receipts_waiting_review, "receipt_id", args.receipt_id);
      const decision = ["verified", "rejected"].includes(args.decision) ? args.decision : null; if (!r || !decision) return null;
      const body = { status: decision, review_note: str(args.note, 500) || (decision === "verified" ? "Verified through the StayBuddy assistant" : "Rejected through the StayBuddy assistant") };
      if (decision === "verified") Object.assign(body, { payment_method: r.payment_method === "Cash" ? "Cash" : "Online", paid_at: new Date().toISOString() });
      return api({ id: `review_receipt:${r.receipt_id}:${decision}`, target: "review_receipt", label: `${decision === "verified" ? "Verify" : "Reject"} ${r.student}'s receipt (PKR ${Math.round(Number(r.amount_pkr))})`,
        method: "PATCH", path: `/api/warden/fee-receipts/${r.receipt_id}`, body, success_message: `Receipt ${decision}.` }); }
    case "warden:add_penalty": { const amount = Number(args.amount), reason = str(args.reason, 300); if (!student || !(amount > 0) || !reason) return null;
      return api({ id: `penalty:${student.student_id}:${amount}`, target: "add_penalty", label: `Add a PKR ${amount} penalty for ${student.name}: ${reason}`,
        method: "POST", path: "/api/warden/penalties", body: { student_id: student.student_id, reason, amount, penalty_date: new Date().toISOString().slice(0, 10) },
        success_message: `Penalty added for ${student.name}.` }); }
    case "warden:mark_penalty_paid": { const p = find(d.penalties, "penalty_id", args.penalty_id); if (!p) return null;
      return api({ id: `penalty_paid:${p.penalty_id}`, target: "mark_penalty_paid", label: `Mark ${p.student}'s PKR ${Math.round(Number(p.amount_pkr))} penalty as paid`,
        method: "PATCH", path: `/api/warden/penalties/${p.penalty_id}/paid`, body: { payment_method: args.method === "Online" ? "Online" : "Cash" }, success_message: "Penalty marked as paid." }); }
    case "warden:message_student": case "warden:message_parent": {
      const message = str(args.message, 2000); if (!student || !message) return null;
      const to = name === "message_student" ? "student" : "parent";
      return execute(name, { student_id: student.student_id, to, message }, `Send ${to === "student" ? student.name : `${student.name}'s parent`}: "${message.slice(0, 70)}"`, "Message sent."); }
    case "student:submit_complaint": { const stay = (d.my_stay || []).find((s) => s.booking_status === "confirmed"); const description = str(args.description, 1000);
      if (!stay || !description) return null;
      const category = ["maintenance", "cleanliness", "food", "security", "noise", "internet", "other"].includes(args.category) ? args.category : undefined;
      return api({ id: "new_complaint", target: "submit_complaint", label: `Submit a complaint to ${stay.hostel}`, method: "POST", path: "/api/complaints",
        body: { hostel_id: stay.hostel_id, ...(category ? { category } : {}) }, required_fields: ["description"], prefill: { description }, idempotency_key: idem(),
        success_message: "Complaint submitted. Your warden has been notified." }); }
    case "student:request_leave": { const stay = (d.my_stay || []).find((s) => s.booking_status === "confirmed"); if (!stay) return null;
      return api({ id: "leave_hostel", target: "leave_hostel", label: `Ask to leave ${stay.hostel}`, method: "POST", path: "/api/student/leave-requests", body: {},
        required_fields: ["reason"], prefill: { reason: str(args.reason, 500) }, success_message: "Leave request sent to your warden." }); }
    case "student:request_room_change": { const stay = (d.my_stay || []).find((s) => s.booking_status === "confirmed"); if (!stay) return null;
      return api({ id: "room_change", target: "room_change", label: "Ask your warden for a room/bed change", method: "POST",
        path: `/api/student/hostels/${stay.hostel_id}/room-change-requests`, body: {}, required_fields: ["reason"], prefill: { reason: str(args.reason, 500) },
        success_message: "Room change request sent to your warden." }); }
    case "student:update_my_profile": { const changes = pick(args, ["name", "phone", "personal_email", "university", "department", "semester"]);
      if (!Object.keys(changes).length) return null;
      return api({ id: `profile:${Object.keys(changes).join(",")}`, target: "update_my_profile", label: `Update my profile: ${changeList(changes, Object.keys(changes))}`,
        method: "PUT", path: "/api/student/profile", body: changes, success_message: "Your profile was updated." }); }
    case "student:message_warden": case "student:message_parent": { const message = str(args.message, 2000); if (!message) return null;
      if (name === "message_warden" && !(d.my_wardens || []).length) return null;
      const parent = name === "message_parent" ? (args.parent_user_id ? find(d.my_guardians, "parent_user_id", args.parent_user_id) : (d.my_guardians || [])[0]) : null;
      if (name === "message_parent" && !parent) return null;
      return execute(name, { to: name === "message_parent" ? "parent" : "warden", parent_user_id: parent?.parent_user_id, message },
        `Send ${parent ? parent.name : "your warden"}: "${message.slice(0, 70)}"`, "Message sent."); }
    case "parent:message_child": case "parent:message_warden": { const child = find(d.children, "student_id", args.student_id) || (d.children?.length === 1 ? d.children[0] : null);
      const message = str(args.message, 2000); if (!child || !message) return null;
      return execute(name, { student_id: child.student_id, to: name === "message_child" ? "child" : "warden", message },
        `Send ${name === "message_child" ? child.name : `${child.name}'s warden`}: "${message.slice(0, 70)}"`, "Message sent."); }
    // Round 19c: a call button opens the phone's dialer with the number (nothing is sent).
    case "parent:call_child": case "parent:call_warden": { const child = find(d.children, "student_id", args.student_id) || (d.children?.length === 1 ? d.children[0] : null);
      if (!child) return null;
      const who = name === "call_child" ? { name: child.name, phone: child.phone } : (child.wardens || []).find((w) => w.phone) || null;
      const phone = String(who?.phone || "").replace(/[^\d+]/g, "");
      if (!who || phone.length < 7) return null;
      return { type: "call", id: `call:${name}:${child.student_id}`, label: `Call ${who.name} (${who.phone})`, phone }; }
    case "parent:acknowledge_announcement": { const note = find(d.hostel_announcements, "announcement_id", args.announcement_id);
      const child = find(d.children, "student_id", args.student_id) || (d.children?.length === 1 ? d.children[0] : null);
      if (!note || !child) return null;
      return api({ id: `ack:${note.announcement_id}:${child.student_id}`, target: "acknowledge_announcement", label: `Mark "${String(note.title).slice(0, 50)}" as read`,
        method: "POST", path: `/api/parent/announcements/${note.announcement_id}/acknowledge`, body: { student_id: child.student_id }, success_message: "Announcement acknowledged." }); }
    case "parent:cancel_meeting": { const meeting = find(d.meeting_requests, "meeting_id", args.meeting_id);
      if (!meeting || !["pending", "accepted", "rescheduled"].includes(String(meeting.status))) return null;
      return api({ id: `cancel_meeting:${meeting.meeting_id}`, target: "cancel_meeting", label: `Cancel the meeting request "${String(meeting.topic).slice(0, 50)}"`,
        method: "POST", path: `/api/parent/meeting-requests/${meeting.meeting_id}/cancel`, body: {}, success_message: "Meeting request cancelled." }); }
    case "parent:request_meeting": { const child = find(d.children, "student_id", args.student_id) || (d.children?.length === 1 ? d.children[0] : null);
      const when = new Date(String(args.date_time || "").replace(" ", "T") + (/[zZ]|[+-]\d\d:?\d\d$/.test(String(args.date_time || "")) ? "" : "+05:00"));
      const topic = str(args.topic, 200); const mode = args.mode === "voice" ? "voice" : "in_person";
      if (!child || !child.hostel_id || Number.isNaN(when.getTime()) || when <= new Date() || !topic) return null;
      return api({ id: `meeting:${child.student_id}:${when.toISOString()}`, target: "request_meeting", label: `Request a ${mode === "voice" ? "voice call" : "meeting"} with hostel staff about ${child.name} on ${when.toLocaleString("en-GB", { timeZone: "Asia/Karachi", dateStyle: "medium", timeStyle: "short" })}: ${topic}`,
        method: "POST", path: `/api/parent/children/${child.student_id}/meeting-requests`, body: { hostel_id: child.hostel_id, scheduled_for: when.toISOString(), duration_minutes: 30, mode, topic, details: topic },
        success_message: "Meeting request sent to the hostel staff." }); }
    case "parent:notify_when_child_returns": { const child = find(d.children, "student_id", args.student_id) || (d.children?.length === 1 ? d.children[0] : null); if (!child) return null;
      return api({ id: `return_watch:${child.student_id}`, target: "return_watch", label: `Notify me when ${child.name} returns to the hostel`, method: "POST",
        path: `/api/parent/children/${child.student_id}/attendance/notify-when-returned`, body: {}, success_message: `You'll be notified when ${child.name} is back.` }); }
    case "parent:update_my_profile": { const changes = pick(args, ["name", "phone", "personal_email", "relation", "cnic"]);
      if (changes.relation) changes.relation = changes.relation.toLowerCase();
      if (!Object.keys(changes).length) return null;
      return execute("update_parent_profile", { changes }, `Update my profile: ${changeList(changes, Object.keys(changes))}`, "Your profile was updated."); }
    default: return null;
  }
}

// ---------------------------------------------------------------------------
// Multi-step actions, run after the user confirms. Each step calls this same
// server with the user's own token, so the normal permission checks apply.
function registerAssistantRoutes({ app, pool, requireAuth }) {
  const port = () => process.env.PORT || 5000;
  async function call(req, method, path, body) {
    const response = await fetch(`http://127.0.0.1:${port()}${path}`, {
      method, headers: { "Content-Type": "application/json", Authorization: req.headers.authorization || "" },
      body: body == null ? undefined : JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) { const error = new Error(data.error || `Request failed (${response.status})`); error.status = response.status; throw error; }
    return data;
  }
  const keep = (value) => (value == null ? "" : String(value));

  app.post("/api/assistant/execute", requireAuth, async (req, res) => {
    const name = String(req.body?.action || ""), args = req.body?.args && typeof req.body.args === "object" ? req.body.args : {};
    const role = req.user.role;
    try {
      if (name === "edit_student" && role === "owner") {
        const id = Number(args.student_id), c = args.changes || {};
        const s = (await pool.query(`SELECT u.name,u.phone,ba.* FROM bookings b JOIN hostel_owners ho ON ho.hostel_id=b.hostel_id
            JOIN users u ON u.id=b.user_id LEFT JOIN booking_applications ba ON ba.booking_id=b.id
          WHERE b.user_id=$1 AND ho.owner_user_id=$2 ORDER BY (b.status='confirmed') DESC,b.id DESC LIMIT 1`, [id, req.user.id])).rows[0];
        if (!s) return res.status(404).json({ error: "Resident not found for your hostels" });
        const email = keep(s.student_email).endsWith("@staybuddy.local") ? "" : keep(s.student_email);
        const day = (v) => (v instanceof Date ? v.toISOString().slice(0, 10) : keep(v).slice(0, 10));
        const merged = {
          name: c.name ?? s.name, email: c.personal_email ?? email, phone: c.phone ?? keep(s.phone),
          cnic: c.cnic ?? keep(s.student_cnic), city: c.city ?? keep(s.student_city), university: c.university ?? keep(s.university),
          department: c.department ?? keep(s.department), semester: c.semester ?? keep(s.semester),
          parent_name: c.guardian_name ?? keep(s.parent_name), parent_phone: c.guardian_phone ?? keep(s.parent_phone),
          parent_relation: c.guardian_relation ?? keep(s.parent_relation), parent_city: keep(s.parent_city), parent_email: keep(s.parent_email),
          admission_date: day(s.admission_date), planned_joining_date: day(s.planned_joining_date),
        };
        return res.json(await call(req, "PATCH", `/api/owner/students/${id}`, merged));
      }
      if (name === "edit_student" && role === "warden") {
        const id = Number(args.student_id), c = args.changes || {};
        const s = await call(req, "GET", `/api/warden/students/${id}`);
        const merged = {};
        for (const key of ["name", "personal_email", "phone", "cnic", "address", "guardian_name", "guardian_relationship", "guardian_phone", "guardian_email", "guardian_address",
          "student_city", "institute", "department", "admission_date", "planned_joining_date", "guardian_cnic", "guardian_city"]) merged[key] = keep(s[key] instanceof Date ? s[key].toISOString() : s[key]).slice(0, key.endsWith("date") ? 10 : 4000);
        Object.assign(merged, pick({ name: c.name, personal_email: c.personal_email, phone: c.phone, cnic: c.cnic, student_city: c.city, institute: c.university,
          department: c.department, guardian_name: c.guardian_name, guardian_phone: c.guardian_phone, guardian_relationship: c.guardian_relation }, Object.keys(merged)));
        return res.json(await call(req, "PUT", `/api/warden/students/${id}`, merged));
      }
      if (name === "update_parent_profile" && role === "parent") {
        const p = (await call(req, "GET", "/api/parent/profile")).profile || {};
        const c = args.changes || {};
        return res.json(await call(req, "PUT", "/api/parent/profile", { name: c.name ?? keep(p.name), personal_email: c.personal_email ?? keep(p.personal_email),
          phone: c.phone ?? keep(p.phone), relation: c.relation ?? keep(p.relation).toLowerCase(), cnic: c.cnic ?? keep(p.cnic) }));
      }
      const message = String(args.message || "").trim().slice(0, 4000);
      if (!message) return res.status(400).json({ error: "Message text is required" });
      let conversation;
      if (role === "student" && ["message_warden", "message_parent"].includes(name)) {
                const stay = (await pool.query("SELECT hostel_id FROM bookings WHERE user_id=$1 AND status IN ('confirmed','pending') ORDER BY (status='confirmed') DESC,created_at DESC LIMIT 1", [req.user.id])).rows[0];
        if (!stay) return res.status(409).json({ error: "You need an active hostel booking to message staff" });
        let recipient = Number(args.parent_user_id);
        if (name === "message_warden") recipient = Number((await pool.query("SELECT warden_user_id FROM warden_assignments WHERE hostel_id=$1 ORDER BY assigned_at,warden_user_id LIMIT 1", [stay.hostel_id])).rows[0]?.warden_user_id);
        conversation = (await call(req, "POST", "/api/student/conversations", { hostel_id: stay.hostel_id, recipient_user_id: recipient, recipient_type: name === "message_warden" ? "warden" : "parent" })).conversation;
      } else if (role === "parent" && ["message_child", "message_warden"].includes(name)) {
        conversation = (await call(req, "POST", "/api/parent/conversations", { student_id: Number(args.student_id), type: name === "message_child" ? "parent_student" : "warden_parent" })).conversation;
      } else if (role === "warden" && ["message_student", "message_parent"].includes(name)) {
        const body = { student_id: Number(args.student_id), recipient_type: name === "message_student" ? "student" : "parent" };
        if (name === "message_parent") {
          const parent = (await pool.query("SELECT parent_user_id FROM parent_student_links WHERE student_user_id=$1 AND status='active' ORDER BY is_primary DESC NULLS LAST,id LIMIT 1", [body.student_id])).rows[0];
          if (!parent) return res.status(404).json({ error: "This resident has no linked guardian account" });
          body.parent_user_id = parent.parent_user_id;
        }
        conversation = (await call(req, "POST", "/api/warden/conversations", body)).conversation;
        return res.json(await call(req, "POST", `/api/warden/conversations/${conversation.id}/messages`, { message }));
      } else {
        return res.status(400).json({ error: "This assistant action is not available for your account" });
      }
      return res.json(await call(req, "POST", `/api/conversations/${conversation.id}/messages`, { body: message }));
    } catch (error) {
      res.status(error.status && error.status < 500 ? error.status : 500).json({ error: error.status ? error.message : "The assistant could not complete this action" });
    }
  });
}

module.exports = { snapshot, catalogPrompt, buildActions, registerAssistantRoutes, CATALOG, setGuardianDetails };
