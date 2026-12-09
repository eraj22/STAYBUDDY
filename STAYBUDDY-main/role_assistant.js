// Role-specific knowledge and actions for the StayBuddy assistant.
//
// The assistant only *suggests* actions. Each suggestion is a call to an
// existing, permission-checked endpoint, and the app asks the user
// "Do you want me to ...?" before running it. Every query here is limited to
// the signed-in owner's own hostels or the signed-in student's own records.
const crypto = require("node:crypto");

const MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];

const has = (text, re) => re.test(String(text || ""));

function numberAfter(message, words) {
  const m = String(message).match(new RegExp(`(?:${words})\\s*(?:id\\s*|no\\.?\\s*|number\\s*)?#?\\s*(\\d+)`, "i"));
  return m ? Number(m[1]) : null;
}

/** Month named in the message ("unpaid rent for December"), as 1-12. */
function monthIn(message) {
  const t = String(message).toLowerCase();
  const i = MONTHS.findIndex(m => t.includes(m) || t.includes(m.slice(0, 3) + " "));
  return i >= 0 ? i + 1 : null;
}

const ownerTopics = message => ({
  bookings: has(message, /\b(booking|bookings|request|requests|applicant|approve|reject|accept|decline|access|credential)\b/i),
  rooms: has(message, /\b(room|rooms|bed|beds|vacan\w*|occup\w*|capacity|empty|free)\b/i),
  students: has(message, /\b(student|students|resident|residents|tenant|tenants)\b/i),
  wardens: has(message, /\b(warden|wardens|staff)\b/i),
  fees: has(message, /\b(rent|fee|fees|unpaid|due|dues|invoice|invoices|payment|payments|paid|remind\w*|defaulter\w*)\b/i),
  complaints: has(message, /\b(complaint|complaints|issue|issues|problem|problems|reply|respond)\b/i),
  listing: has(message, /\b(publish\w*|listing|listed|visible|live|paused|status)\b/i),
});

/** True when an owner's message is about their own operations. */
function isOwnerOperational(message) {
  return Object.values(ownerTopics(message)).some(Boolean) || has(message, /\b(my|owned|owner|hostel)\b/i);
}

async function ownerExtraContext(pool, hostelIds, message, intent) {
  const t = ownerTopics(message);
  const context = [];
  if (!hostelIds.length) return context;

  const status = await pool.query(`SELECT h.id AS hostel_id,h.name AS hostel_name,h.publication_status
    FROM hostels h WHERE h.id=ANY($1::int[]) ORDER BY h.id`, [hostelIds]);
  context.push({ type: "owner_hostel_status", records: status.rows,
    note: "A hostel is visible to residents when its status is published (live). The owner can pause it (suspended) or make it live again from Hostel Profile." });

  // Full profile of the owner's own hostels for "tell me about my hostel" questions.
  if (["hostel_search", "policies", "general_support", "app_help"].includes(intent)
      || has(message, /\b(facilit\w*|amenit\w*|rules?|polic\w*|address|location|detail\w*|about|describe|profile|rating|reviews?|price|prices|rent|mess|food|wifi)\b/i)) {
    const profile = await pool.query(`SELECT h.id AS hostel_id,h.name AS hostel_name,h.city,h.area,h.address,h.hostel_type,
        h.facilities,h.amenities,h.rules,h.mess_info,h.publication_status,
        (SELECT MIN(monthly_rent) FROM rooms WHERE hostel_id=h.id) AS min_rent_pkr,
        (SELECT MAX(monthly_rent) FROM rooms WHERE hostel_id=h.id) AS max_rent_pkr,
        (SELECT ROUND(AVG(overall_rating)::numeric,1) FROM reviews WHERE hostel_id=h.id) AS average_rating,
        (SELECT COUNT(*)::int FROM reviews WHERE hostel_id=h.id) AS review_count
      FROM hostels h WHERE h.id=ANY($1::int[])
      ORDER BY (position(lower(h.name) in lower($2))>0) DESC,h.id LIMIT 6`, [hostelIds, String(message || "")]);
    // If the owner named one of their hostels, send only that one (keeps the AI prompt small).
    const named = profile.rows.filter((row) => String(message || "").toLowerCase().includes(String(row.hostel_name).toLowerCase()));
    context.push({ type: "owner_hostel_profiles", records: named.length ? named : profile.rows, note: "The owner's own hostels only (up to 6)." });
  }
  if (t.bookings || intent === "booking") {
    const pending = await pool.query(`SELECT b.id AS booking_id,u.name AS student_name,h.id AS hostel_id,h.name AS hostel_name,
        b.status,b.check_in,b.created_at
      FROM bookings b JOIN users u ON u.id=b.user_id JOIN hostels h ON h.id=b.hostel_id
      WHERE b.hostel_id=ANY($1::int[]) AND b.status='pending' ORDER BY b.created_at DESC LIMIT 10`, [hostelIds]);
    context.push({ type: "owner_pending_bookings", records: pending.rows,
      note: "Approving a pending booking means issuing hostel access: the resident then picks a bed." });
  }
  if (t.rooms) {
    const rooms = await pool.query(`SELECT h.name AS hostel_name,COALESCE(r.room_type,'other') AS room_type,COUNT(r.id)::int AS rooms,
        COALESCE(SUM(r.capacity),0)::int AS beds,COALESCE(SUM(r.capacity-r.available_capacity),0)::int AS occupied_beds,
        COALESCE(SUM(r.available_capacity),0)::int AS free_beds,MIN(r.monthly_rent) AS min_rent_pkr,MAX(r.monthly_rent) AS max_rent_pkr
      FROM hostels h JOIN rooms r ON r.hostel_id=h.id WHERE h.id=ANY($1::int[])
      GROUP BY h.name,COALESCE(r.room_type,'other') ORDER BY h.name,2`, [hostelIds]);
    context.push({ type: "owner_rooms_and_beds", records: rooms.rows });
  }
  if (t.students) {
    const residents = await pool.query(`SELECT u.name AS student_name,h.name AS hostel_name,r.room_number,b.bed_number,b.status
      FROM bookings b JOIN users u ON u.id=b.user_id JOIN hostels h ON h.id=b.hostel_id LEFT JOIN rooms r ON r.id=b.room_id
      WHERE b.hostel_id=ANY($1::int[]) AND b.status='confirmed' ORDER BY h.name,r.room_number NULLS LAST,u.name LIMIT 25`, [hostelIds]);
    const total = await pool.query("SELECT COUNT(*)::int AS confirmed_students FROM bookings WHERE hostel_id=ANY($1::int[]) AND status='confirmed'", [hostelIds]);
    context.push({ type: "owner_students", records: residents.rows, note: `Confirmed residents in total: ${total.rows[0].confirmed_students} (list shows up to 25).` });
  }
  if (t.wardens) {
    const wardens = await pool.query(`SELECT u.id AS warden_user_id,u.name AS warden_name,u.account_status,h.name AS hostel_name
      FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id JOIN hostels h ON h.id=wa.hostel_id
      WHERE wa.hostel_id=ANY($1::int[]) ORDER BY h.name,u.name`, [hostelIds]);
    context.push({ type: "owner_wardens", records: wardens.rows });
  }
  if (t.fees || intent === "fees") {
    const month = monthIn(message);
    const unpaid = await pool.query(`SELECT i.id AS invoice_id,u.name AS student_name,h.name AS hostel_name,
        to_char(i.billing_month,'Mon YYYY') AS month,i.due_date,i.amount,
        GREATEST(i.amount-COALESCE((SELECT SUM(amount) FROM fee_receipt_allocations WHERE invoice_id=i.id),0),0) AS balance_pkr,i.status
      FROM fee_invoices i JOIN student_fee_assignments a ON a.id=i.assignment_id
      JOIN hostel_fee_schedules s ON s.id=a.schedule_id JOIN hostels h ON h.id=s.hostel_id JOIN users u ON u.id=a.student_user_id
      WHERE s.hostel_id=ANY($1::int[]) AND i.status NOT IN ('paid','cancelled','void')
        AND ($2::int IS NULL OR EXTRACT(MONTH FROM i.billing_month)=$2)
      ORDER BY i.due_date ASC,i.id LIMIT 15`, [hostelIds, month]);
    context.push({ type: "owner_unpaid_rent", records: unpaid.rows,
      note: month ? `Only invoices for ${MONTHS[month - 1]} are listed.` : "Unpaid and partly paid invoices, oldest due first (up to 15)." });
  }
  if (t.complaints || intent === "complaint_status") {
    const complaints = await pool.query(`SELECT c.id AS complaint_id,c.category,c.severity,c.status,c.created_at,h.name AS hostel_name,
        CASE WHEN c.is_anonymous THEN 'Anonymous' ELSE u.name END AS student_name,left(c.description,160) AS description
      FROM complaints c JOIN hostels h ON h.id=c.hostel_id JOIN users u ON u.id=c.user_id
      WHERE c.hostel_id=ANY($1::int[]) AND c.status NOT IN ('closed') ORDER BY (c.id=$2) DESC,c.created_at DESC LIMIT 10`,
      [hostelIds, numberAfter(message, "complaint") || 0]);
    context.push({ type: "owner_complaints", records: complaints.rows });
  }
  return context;
}

async function studentExtraContext(pool, userId, message, intent) {
  const context = [];
  if (intent === "fees" || has(message, /\b(penalt\w*|fine|fines|charge|charges|rent|dues?)\b/i)) {
    const penalties = await pool.query(`SELECT d.id,d.action_type,d.amount,d.status,d.issued_at,h.name AS hostel_name
      FROM attendance_disciplinary_actions d JOIN hostels h ON h.id=d.hostel_id
      WHERE d.student_user_id=$1 ORDER BY d.issued_at DESC LIMIT 10`, [userId]);
    context.push({ type: "my_penalties", records: penalties.rows });
  }
  if (has(message, /\b(favou?rites?|saved|save|shortlist\w*)\b/i)) {
    const favs = await pool.query(`SELECT h.id AS hostel_id,h.name AS hostel_name,h.city FROM favorites f JOIN hostels h ON h.id=f.hostel_id
      WHERE f.user_id=$1 AND h.verified AND h.publication_status='published' ORDER BY f.created_at DESC LIMIT 10`, [userId]);
    context.push({ type: "my_favourites", records: favs.rows });
  }
  return context;
}

const idem = () => crypto.randomUUID();

function ownerActions(message, liveContext) {
  const actions = [];
  const t = String(message);
  const firstHostel = (liveContext.find(c => c.type === "owner_hostels")?.records || [])[0];
  const hostelName = firstHostel?.name || "My hostel";
  const pending = liveContext.find(c => c.type === "owner_pending_bookings")?.records || [];
  const wantsApprove = has(t, /\b(approve|accept|confirm|issue|give|grant)\b/i);
  const wantsReject = has(t, /\b(reject|decline|deny|refuse)\b/i);
  const bookingId = numberAfter(t, "booking|request");
  const targets = bookingId ? pending.filter(b => Number(b.booking_id) === bookingId) : (wantsApprove || wantsReject ? pending.slice(0, 3) : []);
  for (const b of targets) {
    if (!wantsReject) actions.push({ type: "api", id: `issue_access:${b.booking_id}`, target: "issue_hostel_access",
      label: `Approve booking #${b.booking_id} (${b.student_name}) and issue hostel access`,
      method: "POST", path: `/api/owner/bookings/${b.booking_id}/hostel-access-credentials`, body: {}, requires_confirmation: true,
      success_message: `Hostel access issued to ${b.student_name}. They can now choose a bed in My Bookings.` });
    if (!wantsApprove || wantsReject) actions.push({ type: "api", id: `reject_booking:${b.booking_id}`, target: "reject_booking",
      label: `Reject booking #${b.booking_id} (${b.student_name})`,
      method: "PATCH", path: `/api/owner/bookings/${b.booking_id}`, body: { status: "rejected" }, requires_confirmation: true,
      success_message: `Booking #${b.booking_id} rejected. ${b.student_name} has been notified.` });
  }

  const complaints = liveContext.find(c => c.type === "owner_complaints")?.records || [];
  const complaintId = numberAfter(t, "complaint");
  if (complaintId && complaints.some(c => Number(c.complaint_id) === complaintId) && has(t, /\b(reply|respond|answer|comment|message|tell)\b/i)) {
    actions.push({ type: "api", id: `owner_complaint_reply:${complaintId}`, target: "complaint_comment",
      label: `Reply to complaint #${complaintId}`, method: "POST", path: `/api/complaints/${complaintId}/comments`,
      required_fields: ["message"], body: { kind: "comment" }, requires_confirmation: true,
      success_message: `Your reply was added to complaint #${complaintId}; the resident can see it.` });
  }

  const unpaid = liveContext.find(c => c.type === "owner_unpaid_rent")?.records || [];
  if (has(t, /\b(remind\w*|reminder|notify|nudge|chase)\b/i)) {
    for (const i of unpaid.slice(0, 5)) actions.push({ type: "api", id: `rent_reminder:${i.invoice_id}`, target: "rent_reminder",
      label: `Send a rent reminder to ${i.student_name} (${i.month}, PKR ${Math.round(Number(i.balance_pkr))})`,
      method: "POST", path: `/api/owner/fee-invoices/${i.invoice_id}/reminders`, body: {}, requires_confirmation: true,
      success_message: `Reminder sent to ${i.student_name}.` });
  }

  // Pause or publish the owner's own listing.
  const listings = liveContext.find(c => c.type === "owner_hostel_status")?.records || [];
  const wantsPause = has(t, /\b(pause|suspend|hide|unpublish|take (?:it )?down|stop showing|offline)\b/i) && !has(t, /\bwardens?\b/i);
  const wantsPublish = !wantsPause && has(t, /\b(publish|go live|make (?:it )?live|unpause|resume|show (?:it )?again|online)\b/i);
  for (const h of listings.slice(0, 5)) {
    if (wantsPause && h.publication_status === "published") actions.push({ type: "api", id: `pause_listing:${h.hostel_id}`, target: "pause_listing",
      label: `Pause the listing for ${h.hostel_name}`, method: "PATCH", path: `/api/owner/hostels/${h.hostel_id}`,
      body: { publication_status: "suspended" }, requires_confirmation: true,
      success_message: `${h.hostel_name} is paused. Residents can't find or book it until you publish it again.` });
    if (wantsPublish && h.publication_status !== "published") actions.push({ type: "api", id: `publish_listing:${h.hostel_id}`, target: "publish_listing",
      label: `Publish ${h.hostel_name} (make it live)`, method: "PATCH", path: `/api/owner/hostels/${h.hostel_id}`,
      body: { publication_status: "published" }, requires_confirmation: true,
      success_message: `${h.hostel_name} is live again. Residents can find and book it.` });
  }

  // Disable or re-enable one of the owner's wardens.
  const wardens = liveContext.find(c => c.type === "owner_wardens")?.records || [];
  const disable = has(t, /\b(disable|deactivate|suspend|block|remove access)\b/i);
  const enable = !disable && has(t, /\b(enable|activate|reactivate|unblock|restore access)\b/i);
  if ((disable || enable) && wardens.length) {
    const named = wardens.filter(w => w.warden_name && t.toLowerCase().includes(String(w.warden_name).toLowerCase().split(" ")[0]));
    const chosen = named.length ? named : wardens.length === 1 ? wardens : [];
    for (const w of chosen.slice(0, 3)) {
      if (disable && w.account_status === "active") actions.push({ type: "api", id: `disable_warden:${w.warden_user_id}`, target: "disable_warden",
        label: `Disable warden ${w.warden_name}`, method: "PATCH", path: `/api/owner/wardens/${w.warden_user_id}`,
        body: { account_status: "disabled" }, requires_confirmation: true, urgent: true,
        success_message: `${w.warden_name} can no longer log in.` });
      if (enable && w.account_status !== "active") actions.push({ type: "api", id: `enable_warden:${w.warden_user_id}`, target: "enable_warden",
        label: `Re-enable warden ${w.warden_name}`, method: "PATCH", path: `/api/owner/wardens/${w.warden_user_id}`,
        body: { account_status: "active" }, requires_confirmation: true,
        success_message: `${w.warden_name} can log in again.` });
    }
  }

  // Screens that need a form (adding a warden, rooms)
  // open directly instead of being filled in by chat.
  const nav = (target, label) => ({ type: "navigate", target, label, hostel_name: hostelName, hostel_id: firstHostel?.id });
  if (has(t, /\b(add|new|hire|create)\b.*\bwardens?\b|\bwardens?\b.*\b(add|new)\b/i)) actions.push(nav("owner_add_warden", "Add a warden"));
  else if (has(t, /\bwardens?\b/i)) actions.push(nav("owner_wardens", "Open wardens"));
  if (has(t, /\b(room|rooms|bed|beds|vacan\w*)\b/i)) actions.push(nav("owner_rooms", "Open rooms & beds"));
  if (has(t, /\b(student|students|resident|residents)\b/i)) actions.push(nav("owner_students", "Open residents"));
  if (has(t, /\b(booking|bookings|request|requests|access|credential)\b/i)) actions.push(nav("owner_credentials", "Open booking requests"));
  if (has(t, /\b(rent|fee|fees|unpaid|invoice|payment)\b/i)) actions.push(nav("owner_fees", "Open rent & fees"));
  if (has(t, /\b(complaint|complaints)\b/i)) actions.push(nav("owner_complaints", "Open complaints"));
  return actions;
}

function studentActions(message, plan, liveContext) {
  const actions = [];
  const t = String(message);
  const stay = (liveContext.find(c => c.type === "my_stay")?.records || []).find(s => s.booking_status === "confirmed");

  // No SOS button inside chats: emergencies go through the Emergency Alert
  // button on the student dashboard.

  const complaintId = numberAfter(t, "complaint");
  const wantsNewComplaint = !complaintId && has(t, /\b(complain|complaint|report|not working|broken|leak\w*|dirty|noisy|no water|no electricity|issue with|problem with)\b/i)
    && !has(t, /\b(status|update|my complaints|track)\b/i);
  if (wantsNewComplaint && stay?.hostel_id) {
    actions.push({ type: "api", id: "new_complaint", target: "submit_complaint", label: `Submit a complaint to ${stay.hostel_name}`,
      method: "POST", path: "/api/complaints", body: { hostel_id: stay.hostel_id }, required_fields: ["description"],
      prefill: { description: t.slice(0, 1000) }, idempotency_key: idem(), requires_confirmation: true,
      success_message: "Complaint submitted. Your warden has been notified; track it under My complaints." });
  }

  // Confirm that a resolved complaint was fixed (closes it).
  const mine = liveContext.find(c => c.type === "complaints")?.records || [];
  if (complaintId && has(t, /\b(resolved|fixed|accept|satisfied|close|closed|sorted)\b/i)) {
    const c = mine.find(x => Number(x.id) === complaintId && x.status === "resolved");
    if (c) actions.push({ type: "api", id: `accept_resolution:${c.id}`, target: "accept_resolution",
      label: `Confirm complaint #${c.id} is fixed and close it`, method: "POST", path: `/api/complaints/${c.id}/accept`, body: {},
      requires_confirmation: true, success_message: `Complaint #${c.id} is closed. Thanks for confirming.` });
  }

  // Ask to leave the hostel (the warden checks dues and approves).
  if (stay?.hostel_id && has(t, /\b(leave (?:the |my |this )?hostel|leaving (?:the |my )?hostel|move out|moving out|vacate|leave request|check ?out of (?:the )?hostel)\b/i)) {
    actions.push({ type: "api", id: "leave_hostel", target: "leave_hostel", label: `Ask to leave ${stay.hostel_name}`,
      method: "POST", path: "/api/student/leave-requests", body: {}, required_fields: ["reason"], requires_confirmation: true,
      success_message: "Leave request sent. Your warden will check your dues and approve or reject it." });
  }

  const results = liveContext.find(c => c.type === "hostel_search")?.records || [];
  if (has(t, /\b(save|favou?rite|shortlist|bookmark)\b/i)) {
    for (const h of results.slice(0, 3)) actions.push({ type: "api", id: `favourite:${h.id}`, target: "save_favourite",
      label: `Save ${h.name} to favourites`, method: "POST", path: "/api/favorites", body: { hostel_id: h.id }, requires_confirmation: true,
      success_message: `${h.name} saved to your favourites.` });
  }

  const nav = (target, label, extra = {}) => ({ type: "navigate", target, label, ...extra });
  if (has(t, /\b(book|booking|reserve|apply)\b/i) && results.length) actions.push(nav("hostel_details", `Book at ${results[0].name}`, { hostel_id: results[0].id }));
  if (has(t, /\b(compare|comparison)\b/i)) actions.push(nav("hostel_search", "Compare hostels in search"));
  if (has(t, /\b(room change|change (my )?room|change (my )?bed|shift (my )?room|move (to )?(another|a different) room)\b/i) && stay?.hostel_id)
    actions.push(nav("room_change", "Request a room/bed change", { hostel_id: stay.hostel_id, hostel_name: stay.hostel_name }));
  if (complaintId || has(t, /\b(my complaints|complaint status|track)\b/i)) actions.push(nav("complaints", "Open my complaints"));
  if (has(t, /\b(favou?rites?|saved)\b/i)) actions.push(nav("favourites", "Open favourites"));
  return actions;
}

module.exports = { ownerTopics, isOwnerOperational, ownerExtraContext, studentExtraContext, ownerActions, studentActions, monthIn };
