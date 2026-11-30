// Extended fictional demo data for StayBuddy. Runs after seed_demo_data.js
// (see main() there) and is idempotent: every insert is keyed on a stable
// external id, email, or an existence check, so re-running does not duplicate.

const { hashPassword } = require("../passwords");

const EXTRA_ACCOUNTS = Object.freeze([
  { key: "admin", role: "admin", name: "Platform Admin", email: "admin@staybuddy.test", password: "DemoAdmin123!", phone: "0300-0000010" },
  { key: "parent", role: "parent", name: "Tariq Ali", email: "tariq.parent@staybuddy.test", password: "DemoParent123!", phone: "0300-0000004" },
  { key: "owner2", role: "owner", name: "Bilal Ahmed", email: "bilal.owner@staybuddy.test", password: "DemoOwner123!", phone: "0300-0000011" },
  { key: "owner3", role: "owner", name: "Nadia Hussain", email: "nadia.owner@staybuddy.test", password: "DemoOwner123!", phone: "0300-0000012" },
]);

const CHECKLIST = [
  ["ownership_proof", "Ownership or lease documents verified"],
  ["owner_identity", "Owner CNIC / identity verified"],
  ["fire_safety", "Fire safety equipment and exits present"],
  ["building_safety", "Building structure and electrical safety acceptable"],
  ["sanitation", "Washrooms, water and sanitation acceptable"],
  ["photos_match", "Listing photos and details match the property"],
];

// Minimal valid PDF used for fictional verification / booking documents.
function demoPdf(title) {
  const text = `StayBuddy demo document: ${title}`.replace(/[()\\]/g, "");
  const stream = `BT /F1 14 Tf 40 760 Td (${text}) Tj ET`;
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`,
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  ];
  let body = "%PDF-1.4\n";
  const offsets = [];
  objects.forEach((obj, i) => { offsets.push(body.length); body += `${i + 1} 0 obj\n${obj}\nendobj\n`; });
  const xref = body.length;
  body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("")}`;
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(body, "latin1");
}

function photos(seed, count = 4) {
  const slug = seed.toLowerCase().replace(/[^a-z0-9]+/g, "-");
  return Array.from({ length: count }, (_, i) => ({
    url: `https://picsum.photos/seed/${slug}-${i + 1}/800/500`,
    type: "image",
    caption: ["Building exterior", "Room", "Common area", "Mess / dining", "Study room"][i] || `Photo ${i + 1}`,
  }));
}

async function upsertAccount(client, account) {
  const hash = await hashPassword(account.password);
  const r = await client.query(
    `INSERT INTO users (name,email,password_hash,role,phone,account_status)
     VALUES ($1,$2,$3,$4,$5,'active')
     ON CONFLICT (email) DO UPDATE SET name=EXCLUDED.name,password_hash=EXCLUDED.password_hash,role=EXCLUDED.role,phone=EXCLUDED.phone,account_status='active'
     RETURNING id,name,email,role`,
    [account.name, account.email, hash, account.role, account.phone],
  );
  await client.query("INSERT INTO notification_preferences (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING", [r.rows[0].id]);
  return r.rows[0];
}

async function upsertHostelRow(client, h) {
  const r = await client.query(
    `INSERT INTO hostels (
       external_id,name,address,city,university,hostel_type,area,latitude,longitude,
       total_capacity,available_capacity,description,verified,publication_status,
       amenities,facilities,rules,mess_info,media,room_types_available,
       single_room_price,double_room_price,dorm_room_price,total_rooms,source,
       meal_included,food_type,food_rating,internet_speed_mbps,noise_level,curfew_hour,
       study_environment_score,distance_from_fast_km,price_tier,contact_phone,contact_email,floors
     ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15::jsonb,$16::jsonb,$17::jsonb,$18::jsonb,$19::jsonb,$20::jsonb,
               $21,$22,$23,$24,'demo_seed',$25,$26,$27,$28,$29,$30,$31,$32,$33,$34,$35,$36)
     ON CONFLICT (external_id) WHERE external_id IS NOT NULL DO UPDATE SET
       name=EXCLUDED.name,address=EXCLUDED.address,city=EXCLUDED.city,university=EXCLUDED.university,
       hostel_type=EXCLUDED.hostel_type,area=EXCLUDED.area,latitude=EXCLUDED.latitude,longitude=EXCLUDED.longitude,
       total_capacity=EXCLUDED.total_capacity,description=EXCLUDED.description,
       amenities=EXCLUDED.amenities,facilities=EXCLUDED.facilities,rules=EXCLUDED.rules,mess_info=EXCLUDED.mess_info,
       media=EXCLUDED.media,room_types_available=EXCLUDED.room_types_available,
       single_room_price=EXCLUDED.single_room_price,double_room_price=EXCLUDED.double_room_price,dorm_room_price=EXCLUDED.dorm_room_price,
       total_rooms=EXCLUDED.total_rooms,meal_included=EXCLUDED.meal_included,food_type=EXCLUDED.food_type,food_rating=EXCLUDED.food_rating,
       internet_speed_mbps=EXCLUDED.internet_speed_mbps,noise_level=EXCLUDED.noise_level,curfew_hour=EXCLUDED.curfew_hour,
       study_environment_score=EXCLUDED.study_environment_score,distance_from_fast_km=EXCLUDED.distance_from_fast_km,
       price_tier=EXCLUDED.price_tier,contact_phone=EXCLUDED.contact_phone,contact_email=EXCLUDED.contact_email,floors=EXCLUDED.floors
     RETURNING id,name,publication_status`,
    [
      h.externalId, h.name, h.address, h.city, h.university, h.type, h.area, h.lat, h.lng,
      h.capacity, h.available, h.description, h.verified, h.status,
      JSON.stringify(h.amenities), JSON.stringify(h.facilities || []), JSON.stringify(h.rules || []),
      JSON.stringify(h.mess || {}), JSON.stringify(h.media), JSON.stringify(h.roomTypes || ["single", "shared"]),
      h.single, h.double, h.dorm, h.rooms, h.meal, h.food || "halal", h.foodRating || 3.8, h.internet || 20, h.noise || 3, h.curfew ?? 22,
      h.study || 0.75, h.distanceFast ?? null, h.tier || "mid", h.phone || "042-0000000", h.email || null, h.floors || 2,
    ],
  );
  return r.rows[0];
}

async function linkOwner(client, ownerId, hostelId) {
  await client.query("INSERT INTO hostel_owners (owner_user_id,hostel_id) SELECT $1,$2 WHERE NOT EXISTS (SELECT 1 FROM hostel_owners WHERE hostel_id=$2)", [ownerId, hostelId]);
}

async function ensurePendingApplication(client, documentStorage, createdKeys, { ownerId, hostelId, adminId, status, docs, checklistPassed, notes }) {
  const existing = await client.query("SELECT id FROM hostel_registration_applications WHERE hostel_id=$1 ORDER BY id LIMIT 1", [hostelId]);
  if (existing.rowCount) return existing.rows[0].id;
  const a = await client.query(
    `INSERT INTO hostel_registration_applications (owner_user_id,hostel_id,status,submission_notes,submitted_at,created_at)
     VALUES ($1,$2,$3,$4,NOW() - ($5 || ' days')::interval,NOW() - ($5 || ' days')::interval) RETURNING id`,
    [ownerId, hostelId, status, notes, String(docs.length + 1)],
  );
  const id = a.rows[0].id;
  for (const [index, [code, label]] of CHECKLIST.entries()) {
    const passed = index < checklistPassed;
    await client.query(
      `INSERT INTO hostel_verification_checklist_items (application_id,item_code,label,required,status,review_note,reviewed_by_user_id,reviewed_at,created_by_user_id)
       VALUES ($1,$2,$3,true,$4,$5,$6,$7,$8)`,
      [id, code, label, passed ? "passed" : "open", passed ? "Checked from documents" : null, passed ? adminId : null, passed ? new Date() : null, ownerId],
    );
  }
  for (const doc of docs) {
    const bytes = demoPdf(`${doc.type} for application ${id}`);
    const key = documentStorage.createKey(id);
    await documentStorage.save(key, bytes);
    createdKeys.push(key);
    await client.query(
      `INSERT INTO hostel_registration_documents (application_id,document_type,storage_provider,storage_key,original_filename,content_type,byte_size,submitted_by_user_id,verification_status)
       VALUES ($1,$2,$3,$4,$5,'application/pdf',$6,$7,$8)`,
      [id, doc.type, documentStorage.provider, key, doc.filename, bytes.length, ownerId, doc.status || "pending"],
    );
  }
  await client.query("INSERT INTO hostel_verification_events (application_id,event_type,actor_user_id,details) VALUES ($1,'submitted',$2,'{\"source\":\"demo_seed\"}'::jsonb)", [id, ownerId]);
  if (status === "more_information_requested") {
    await client.query(
      "INSERT INTO hostel_verification_information_requests (application_id,details,due_at,requested_by_user_id) VALUES ($1,$2,NOW()+INTERVAL '5 days',$3)",
      [id, "Please upload a clearer copy of the fire safety certificate.", adminId],
    );
  }
  return id;
}

async function seedExtendedDemoData(pool, base, { documentStorage }) {
  const client = await pool.connect();
  const createdKeys = [];
  try {
    await client.query("BEGIN");
    const users = {};
    for (const account of EXTRA_ACCOUNTS) users[account.key] = await upsertAccount(client, account);
    const { ids } = base;
    const summary = {};

    // ---- Pending hostel verification applications (A-1) -------------------
    const pending = [
      { owner: users.owner2, ext: "DEMO-PENDING-01", name: "Sunrise Boys Hostel", area: "Johar Town", lat: 31.4697, lng: 74.2728, uni: "UCP", status: "submitted", passed: 2,
        docs: [{ type: "ownership_deed", filename: "ownership-deed.pdf" }, { type: "owner_cnic", filename: "owner-cnic.pdf" }, { type: "fire_safety_certificate", filename: "fire-safety.pdf" }] },
      { owner: users.owner3, ext: "DEMO-PENDING-02", name: "Maple Girls Residence", area: "Faisal Town", lat: 31.4805, lng: 74.3048, uni: "FAST-NUCES Lahore", status: "more_information_requested", passed: 4,
        docs: [{ type: "lease_agreement", filename: "lease.pdf", status: "accepted" }, { type: "owner_cnic", filename: "cnic.pdf", status: "accepted" }] },
      { owner: users.owner2, ext: "DEMO-PENDING-03", name: "Scholars Den", area: "Model Town", lat: 31.4834, lng: 74.3262, uni: "UMT", status: "inspection_scheduled", passed: 5,
        docs: [{ type: "ownership_deed", filename: "deed.pdf", status: "accepted" }, { type: "owner_cnic", filename: "cnic.pdf", status: "accepted" }, { type: "building_approval", filename: "lda-approval.pdf" }, { type: "fire_safety_certificate", filename: "fire.pdf" }] },
    ];
    summary.pending_applications = 0;
    for (const p of pending) {
      const hostel = await upsertHostelRow(client, {
        externalId: p.ext, name: p.name, address: `Plot ${p.ext.slice(-2)}, ${p.area}`, city: "Lahore", university: p.uni,
        type: p.name.includes("Girls") ? "Girls" : "Boys", area: p.area, lat: p.lat, lng: p.lng, capacity: 40, available: 40,
        description: `${p.name} is a newly registered hostel in ${p.area}, Lahore awaiting StayBuddy verification.`,
        verified: false, status: "submitted", amenities: ["wifi", "security guard", "laundry"], media: photos(p.name, 3),
        single: 22000, double: 15000, dorm: 10000, rooms: 12, meal: true,
      });
      await linkOwner(client, p.owner.id, hostel.id);
      const appId = await ensurePendingApplication(client, documentStorage, createdKeys, {
        ownerId: p.owner.id, hostelId: hostel.id, adminId: users.admin.id, status: p.status, docs: p.docs, checklistPassed: p.passed,
        notes: `Registration for ${p.name}`,
      });
      if (p.status === "inspection_scheduled") {
        await client.query(
          "INSERT INTO hostel_inspections (application_id,priority,scheduled_for,scope,created_by_user_id) SELECT $1,'standard',NOW()+INTERVAL '3 days','[\"fire_safety\",\"sanitation\"]'::jsonb,$2 WHERE NOT EXISTS (SELECT 1 FROM hostel_inspections WHERE application_id=$1)",
          [appId, users.admin.id],
        );
      }
      summary.pending_applications += 1;
    }

    // ---- Stage 5 world data: hostels, residents, attendance, complaints... ----
    const { seedWorld, RESIDENTS, RESIDENT_PASSWORD } = require("./seed_demo_world");
    Object.assign(summary, await seedWorld(client, { users, ids }));

    await client.query("COMMIT");
    const residentAccounts = [
      ...RESIDENTS.slice(0, 2).map((r) => ({ key: r.key, email: r.email, password: RESIDENT_PASSWORD })),
      { key: "usman (other hostel)", email: "usman.student@staybuddy.test", password: RESIDENT_PASSWORD },
      { key: "mother (2nd guardian of hira)", email: "samina.parent@staybuddy.test", password: "DemoParent123!" },
    ];
    return { summary, users, accounts: [...EXTRA_ACCOUNTS, ...residentAccounts], ids };
  } catch (error) {
    try { await client.query("ROLLBACK"); } catch (_) {}
    for (const key of createdKeys) { try { await documentStorage.remove(key); } catch (_) {} }
    throw error;
  } finally {
    client.release();
  }
}

module.exports = { EXTRA_ACCOUNTS, seedExtendedDemoData, demoPdf, photos };
