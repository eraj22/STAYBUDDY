// Fictional "world" data for the StayBuddy demo (Stage 5). Called from
// seed_demo_extended.js inside its transaction. Everything is idempotent:
// rows are keyed on external ids, idempotency keys, emails or NOT EXISTS
// checks so the seed can be re-run safely.

const { hashPassword } = require("../passwords");

const day = 86400000;
const isoDate = (offsetDays) => new Date(Date.now() - offsetDays * day).toISOString().slice(0, 10);

const RESIDENTS = [
  { key: "zara", name: "Zara Khan", email: "zara.student@staybuddy.test", phone: "0300-0000021", university: "FAST-NUCES", department: "Software Engineering" },
  { key: "mehak", name: "Mehak Fatima", email: "mehak.student@staybuddy.test", phone: "0300-0000022", university: "FAST-NUCES", department: "Data Science" },
  { key: "reviewer1", name: "Sara Iqbal", email: "sara.reviewer@staybuddy.test", phone: "0300-0000031", university: "NUST", department: "Civil Engineering" },
  { key: "reviewer2", name: "Ali Raza", email: "ali.reviewer@staybuddy.test", phone: "0300-0000032", university: "UMT", department: "Business" },
];
const RESIDENT_PASSWORD = "DemoStudent123!";

// ~15 published hostels around FAST, NUST and Lahore campuses.
const HOSTELS = [
  ["DEMO-WORLD-01", "Margalla View Girls Hostel", "Islamabad", "H-11", "FAST-NUCES", "Girls", 33.6560, 72.9905, 19000, 13500, 9000, 0.6, true],
  ["DEMO-WORLD-02", "Scholars Inn Girls Residence", "Islamabad", "H-11/4", "FAST-NUCES", "Girls", 33.6588, 72.9842, 22000, 15000, null, 0.9, true],
  ["DEMO-WORLD-03", "NUST Gate Boys Hostel", "Islamabad", "H-12", "NUST", "Boys", 33.6432, 72.9925, 17000, 12000, 8500, 1.8, true],
  ["DEMO-WORLD-04", "Blue Area Executive Hostel", "Islamabad", "G-9/4", "NUST", "Girls", 33.6935, 73.0315, 28000, 20000, null, 5.2, true],
  ["DEMO-WORLD-05", "Faisal Town Girls Hostel", "Lahore", "Faisal Town", "FAST-NUCES Lahore", "Girls", 31.4815, 74.3048, 18000, 12500, 8000, 0.7, true],
  ["DEMO-WORLD-06", "Johar Town Boys Residency", "Lahore", "Johar Town", "UCP", "Boys", 31.4697, 74.2728, 16000, 11000, 7500, 3.5, true],
  ["DEMO-WORLD-07", "Model Town Comfort Hostel", "Lahore", "Model Town", "UMT", "Girls", 31.4834, 74.3262, 21000, 14500, null, 2.6, true],
  ["DEMO-WORLD-08", "Gulberg Smart Stay", "Lahore", "Gulberg III", "LUMS", "Boys", 31.5125, 74.3496, 30000, 22000, null, 6.1, false],
  ["DEMO-WORLD-09", "Garden Town Study Lodge", "Lahore", "Garden Town", "FAST-NUCES Lahore", "Girls", 31.5007, 74.3242, 17500, 12000, 7000, 2.2, true],
  ["DEMO-WORLD-10", "Campus Edge Budget Hostel", "Lahore", "Township", "UMT", "Boys", 31.4520, 74.2970, 12000, 8500, 6000, 4.0, true],
  ["DEMO-WORLD-11", "I-8 Quiet Girls Hostel", "Islamabad", "I-8/2", "NUST", "Girls", 33.6681, 73.0757, 20000, 14000, null, 7.4, true],
  ["DEMO-WORLD-12", "G-10 Family Style Hostel", "Islamabad", "G-10/2", "FAST-NUCES", "Girls", 33.6772, 73.0137, 16500, 11500, 8000, 2.4, true],
  ["DEMO-WORLD-13", "Rawalpindi Saddar Boys Hostel", "Rawalpindi", "Saddar", "NUST", "Boys", 33.5973, 73.0479, 13000, 9000, 6500, 9.8, true],
  ["DEMO-WORLD-14", "Wapda Town Residence", "Lahore", "Wapda Town", "UCP", "Girls", 31.4385, 74.2645, 15500, 11000, null, 3.1, true],
  ["DEMO-WORLD-15", "Bahria Enclave Premium Hostel", "Islamabad", "Bahria Enclave", "NUST", "Boys", 33.7016, 73.1960, 32000, 24000, null, 15.0, false],
];
const AMENITY_SETS = [
  ["wifi", "security guard", "laundry", "generator", "mess", "study room", "cctv"],
  ["wifi", "security guard", "laundry", "air conditioning", "cctv"],
  ["wifi", "generator", "mess", "study room"],
  ["wifi", "security guard", "cctv", "laundry", "air conditioning", "gym"],
];

function photos(seed, count = 4) {
  const slug = seed.toLowerCase().replace(/[^a-z0-9]+/g, "-");
  const captions = ["Building exterior", "Bedroom", "Common room", "Mess / dining", "Study area"];
  return Array.from({ length: count }, (_, i) => ({ url: `https://picsum.photos/seed/${slug}-${i + 1}/800/500`, type: "image", caption: captions[i] }));
}

async function upsertUser(client, u, role) {
  const hash = await hashPassword(RESIDENT_PASSWORD);
  const r = await client.query(
    `INSERT INTO users (name,email,password_hash,role,phone,account_status) VALUES ($1,$2,$3,$4,$5,'active')
     ON CONFLICT (email) DO UPDATE SET name=EXCLUDED.name,password_hash=EXCLUDED.password_hash,role=EXCLUDED.role,phone=EXCLUDED.phone,account_status='active'
     RETURNING id,name,email`,
    [u.name, u.email, hash, role, u.phone],
  );
  await client.query("INSERT INTO notification_preferences (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING", [r.rows[0].id]);
  await client.query(
    `INSERT INTO student_profiles (user_id,university,department,gender,budget_max,max_distance_km,food_preference,updated_at)
     VALUES ($1,$2,$3,'female',20000,6,'halal',NOW()) ON CONFLICT (user_id) DO UPDATE SET university=EXCLUDED.university, department=EXCLUDED.department`,
    [r.rows[0].id, u.university, u.department],
  );
  return r.rows[0];
}

async function ensureRoom(client, hostelId, number, type, capacity, rent, floor = "Ground Floor", beds = []) {
  const r = await client.query(
    `INSERT INTO rooms (hostel_id,room_number,floor_label,capacity,available_capacity,room_type,monthly_rent,amenities)
     VALUES ($1,$2,$3,$4,$4,$5,$6,'["bed","cupboard","study table"]'::jsonb)
     ON CONFLICT (hostel_id,room_number) DO UPDATE SET room_type=EXCLUDED.room_type, monthly_rent=EXCLUDED.monthly_rent, capacity=EXCLUDED.capacity, floor_label=EXCLUDED.floor_label
     RETURNING *`,
    [hostelId, number, floor, capacity, type, rent],
  );
  for (const bed of beds) {
    await client.query("INSERT INTO room_beds (room_id,bed_number,status) VALUES ($1,$2,'available') ON CONFLICT (room_id,bed_number) DO NOTHING", [r.rows[0].id, bed]);
  }
  return r.rows[0];
}

async function ensureBookingFor(client, { studentId, hostelId, roomId, bed, status, key, rent, wardenId, checkIn = "2026-09-01" }) {
  let b = await client.query("SELECT * FROM bookings WHERE user_id=$1 AND idempotency_key=$2", [studentId, key]);
  if (!b.rowCount) {
    b = await client.query(
      `INSERT INTO bookings (user_id,hostel_id,room_id,check_in,check_out,status,idempotency_key,requested_room_type,bed_number,price_snapshot,currency,updated_at)
       VALUES ($1,$2,$3,$4,'2027-06-30',$5,$6,'shared',$7,$8,'PKR',NOW()) RETURNING *`,
      [studentId, hostelId, roomId, checkIn, status, key, bed, rent],
    );
  }
  const booking = b.rows[0];
  if (status === "confirmed") {
    await client.query(
      `INSERT INTO booking_stays (booking_id,checked_in_at,checked_in_by_user_id) VALUES ($1,$2,$3)
       ON CONFLICT (booking_id) DO NOTHING`,
      [booking.id, `${checkIn}T14:00:00+05:00`, wardenId],
    );
  }
  return booking;
}

async function ensureEvent(client, { hostelId, studentId, direction, at, key, wardenId }) {
  await client.query(
    `INSERT INTO attendance_events (hostel_id,student_user_id,direction,occurred_at,source,entry_point,idempotency_key,metadata,created_by_user_id)
     SELECT $1::int,$2::int,$3::varchar,$4::timestamptz,'manual','Main gate',$5::varchar,'{"demo":"world"}'::jsonb,$6::int
     WHERE NOT EXISTS (SELECT 1 FROM attendance_events WHERE hostel_id=$1::int AND source='manual' AND idempotency_key=$5::varchar)`,
    [hostelId, studentId, direction, at, key, wardenId],
  );
}

async function ensureComplaintRow(client, c) {
  const existing = await client.query("SELECT * FROM complaints WHERE user_id=$1 AND idempotency_key=$2", [c.studentId, c.key]);
  if (existing.rowCount) return { row: existing.rows[0], created: false };
  const r = await client.query(
    `INSERT INTO complaints (user_id,hostel_id,room_id,category,severity,status,description,idempotency_key,priority,sla_due_at,triage_source,created_at,assigned_to,resolved_at,resolution_due_at,reopened_at,reopen_reason,reopen_count,escalated_at)
     VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,NOW()+INTERVAL '2 days','fallback',NOW() - ($10::int * INTERVAL '1 hour'),$11,$12,$13,$14,$15,$16,$17) RETURNING *`,
    [c.studentId, c.hostelId, c.roomId || null, c.category, c.severity, c.status, c.description, c.key, c.priority || c.severity, c.ageHours,
      c.assignedTo || null, c.resolvedAt || null, c.resolutionDueAt || null, c.reopenedAt || null, c.reopenReason || null, c.reopenCount || 0, c.escalatedAt || null],
  );
  return { row: r.rows[0], created: true };
}

async function seedWorld(client, { users, ids }) {
  const summary = {};
  const owner = { id: ids.ownerUserId };
  const warden = { id: ids.wardenUserId };
  const student = { id: ids.studentUserId };
  const hostelOne = ids.hostelOneId;

  // ---- Photos for the two base hostels -------------------------------------
  await client.query("UPDATE hostels SET media=$1::jsonb, contact_phone=COALESCE(contact_phone,'051-1234567'), meal_included=true, food_type='halal', curfew_hour=22, internet_speed_mbps=30 WHERE external_id='DEMO-HOSTEL-01'", [JSON.stringify(photos("Green View Girls Hostel", 5))]);
  await client.query("UPDATE hostels SET media=$1::jsonb, contact_phone=COALESCE(contact_phone,'051-7654321') WHERE external_id='DEMO-HOSTEL-02'", [JSON.stringify(photos("Campus Comfort Residence", 4))]);

  // ---- 15 published hostels with rooms and beds ------------------------------
  const worldHostels = [];
  for (const [i, h] of HOSTELS.entries()) {
    const [ext, name, city, area, university, type, lat, lng, single, double, dorm, distance, meal] = h;
    const amenities = AMENITY_SETS[i % AMENITY_SETS.length];
    const r = await client.query(
      `INSERT INTO hostels (external_id,name,address,city,university,hostel_type,area,latitude,longitude,total_capacity,available_capacity,description,verified,publication_status,
         amenities,facilities,rules,mess_info,media,room_types_available,single_room_price,double_room_price,dorm_room_price,total_rooms,source,meal_included,food_type,food_rating,
         internet_speed_mbps,noise_level,curfew_hour,study_environment_score,distance_from_fast_km,price_tier,contact_phone,contact_email,floors)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,12,7,$10,true,'published',$11::jsonb,'["common room","generator","water filter"]'::jsonb,
         '["Curfew 10 PM","No smoking","Visitors in lobby only"]'::jsonb,$12::jsonb,$13::jsonb,$14::jsonb,$15,$16,$17,3,'demo_seed',$18,'halal',$19,$20,$21,22,$22,$23,$24,$25,NULL,3)
       ON CONFLICT (external_id) WHERE external_id IS NOT NULL DO UPDATE SET name=EXCLUDED.name, media=EXCLUDED.media, amenities=EXCLUDED.amenities, latitude=EXCLUDED.latitude, longitude=EXCLUDED.longitude,
         single_room_price=EXCLUDED.single_room_price, double_room_price=EXCLUDED.double_room_price, dorm_room_price=EXCLUDED.dorm_room_price, verified=true, publication_status='published'
       RETURNING id,name`,
      [ext, name, `House ${10 + i}, Street ${3 + (i % 7)}, ${area}`, city, university, type, area, lat, lng,
        `${name} is a ${type.toLowerCase()} hostel in ${area}, ${city}, about ${distance} km from ${university}. Furnished rooms, ${amenities.slice(0, 3).join(", ")} and a quiet study environment.`,
        JSON.stringify(amenities), JSON.stringify(meal ? { available: true, meals: ["breakfast", "dinner"], timing: "7-9 AM, 7-10 PM" } : { available: false }),
        JSON.stringify(photos(name, 4)), JSON.stringify(["single", "double", ...(dorm ? ["dorm"] : [])]), single, double, dorm, meal,
        (3.4 + (i % 5) * 0.3).toFixed(1), 15 + (i % 4) * 10, 2 + (i % 3), (0.6 + (i % 4) * 0.08).toFixed(2), distance, single >= 25000 ? "premium" : single <= 14000 ? "budget" : "mid", `0300-55500${String(i + 10).slice(-2)}`],
    );
    const hostel = r.rows[0];
    worldHostels.push(hostel);
    await client.query("INSERT INTO hostel_owners (owner_user_id,hostel_id) VALUES ($1,$2) ON CONFLICT (hostel_id) DO NOTHING", [owner.id, hostel.id]);
    await ensureRoom(client, hostel.id, "101", "single", 1, single, "Ground Floor", ["A"]);
    await ensureRoom(client, hostel.id, "102", "double", 2, double, "Ground Floor", ["A", "B"]);
    if (dorm) await ensureRoom(client, hostel.id, "201", "dorm", 4, dorm, "First Floor", ["A", "B", "C", "D"]);
  }
  summary.hostels = worldHostels.length + 2;

  // ---- Residents of the demo hostel ------------------------------------------
  const people = {};
  for (const r of RESIDENTS) people[r.key] = await upsertUser(client, r, "student");
  await client.query("UPDATE hostels SET total_capacity=7, available_capacity=3, source_available_capacity=NULL WHERE id=$1", [hostelOne]);
  const roomA101 = (await client.query("SELECT * FROM rooms WHERE hostel_id=$1 AND room_number='A-101'", [hostelOne])).rows[0];
  const roomA102 = (await client.query("SELECT * FROM rooms WHERE hostel_id=$1 AND room_number='A-102'", [hostelOne])).rows[0];
  const roomA103 = await ensureRoom(client, hostelOne, "A-103", "dorm", 4, 9000, "First Floor", ["BED-1", "BED-2", "BED-3", "BED-4"]);
  const zaraBooking = await ensureBookingFor(client, { studentId: people.zara.id, hostelId: hostelOne, roomId: roomA101.id, bed: "BED-1", status: "confirmed", key: "world-booking-zara", rent: 18000, wardenId: warden.id });
  const mehakBooking = await ensureBookingFor(client, { studentId: people.mehak.id, hostelId: hostelOne, roomId: roomA103.id, bed: "BED-1", status: "confirmed", key: "world-booking-mehak", rent: 9000, wardenId: warden.id });
  for (const r of ["reviewer1", "reviewer2"]) {
    // Past stays so the reviews are realistic.
    for (const h of worldHostels.slice(0, 10)) {
      await ensureBookingFor(client, { studentId: people[r].id, hostelId: h.id, roomId: null, bed: null, status: "completed", key: `world-past-${r}-${h.id}`, rent: 15000, wardenId: warden.id, checkIn: "2025-09-01" });
    }
  }
  summary.residents = 3;

  // ---- Guardians: many-to-many ------------------------------------------------
  // Tariq (father) has three children: Hira and Zara in Green View, and Usman
  // in NUST Gate Boys Hostel. Hira also has her mother Samina as a guardian.
  await client.query("ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS relation VARCHAR(40)");
  await client.query("ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT false");
  const usman = await upsertUser(client, { name: "Usman Ali", email: "usman.student@staybuddy.test", phone: "0300-0000023", university: "NUST", department: "Mechanical Engineering" }, "student");
  await client.query("UPDATE student_profiles SET gender='male' WHERE user_id=$1", [usman.id]);
  const nustHostel = worldHostels[2];
  const usmanRoom = (await client.query("SELECT * FROM rooms WHERE hostel_id=$1 AND room_number='102'", [nustHostel.id])).rows[0];
  await ensureBookingFor(client, { studentId: usman.id, hostelId: nustHostel.id, roomId: usmanRoom.id, bed: "A", status: "confirmed", key: "world-booking-usman", rent: usmanRoom.monthly_rent, wardenId: warden.id });
  people.usman = usman;
  const motherHash = await hashPassword("DemoParent123!");
  const mother = (await client.query(
    `INSERT INTO users (name,email,password_hash,role,phone,account_status) VALUES ('Samina Ali','samina.parent@staybuddy.test',$1,'parent','0300-0000005','active')
     ON CONFLICT (email) DO UPDATE SET password_hash=EXCLUDED.password_hash, role='parent', account_status='active' RETURNING id`,
    [motherHash],
  )).rows[0];
  await client.query("INSERT INTO notification_preferences (user_id) VALUES ($1) ON CONFLICT (user_id) DO NOTHING", [mother.id]);
  await client.query(
    `INSERT INTO parent_profiles (parent_user_id,personal_email,phone,relation,updated_at) VALUES ($1,'samina.parent@staybuddy.test','0300-0000005','mother',NOW())
     ON CONFLICT (parent_user_id) DO UPDATE SET relation='mother'`,
    [mother.id],
  );
  for (const [parentId, childId, relation, primary] of [
    [users.parent.id, student.id, "father", true],
    [users.parent.id, people.zara.id, "father", true],
    [users.parent.id, usman.id, "father", true],
    [mother.id, student.id, "mother", false],
  ]) {
    await client.query(
      `INSERT INTO parent_student_links (parent_user_id,student_user_id,invited_by_student_id,invitation_token_hash,status,expires_at,accepted_at,relation,is_primary)
       SELECT $1::int,$2::int,$2::int,md5($3::text),'active',NOW()+INTERVAL '1 year',NOW(),$4::varchar,$5::boolean
       WHERE NOT EXISTS (SELECT 1 FROM parent_student_links WHERE parent_user_id=$1::int AND student_user_id=$2::int AND status='active')`,
      [parentId, childId, `demo-parent-link-${parentId}-${childId}`, relation, primary],
    );
    await client.query("UPDATE parent_student_links SET relation=$3, is_primary=$4 WHERE parent_user_id=$1 AND student_user_id=$2 AND status='active'", [parentId, childId, relation, primary]);
  }
  await client.query(
    `INSERT INTO parent_profiles (parent_user_id,personal_email,phone,relation,updated_at) VALUES ($1,'tariq.parent@staybuddy.test','0300-0000004','father',NOW())
     ON CONFLICT (parent_user_id) DO UPDATE SET relation='father'`,
    [users.parent.id],
  );

  // ---- Reviews ---------------------------------------------------------------
  const reviewTexts = [
    [5, "Clean rooms, friendly warden and very close to campus."],
    [4, "Good food and reliable Wi-Fi. Laundry can be slow on weekends."],
    [3, "Decent value for money but the common room gets noisy."],
    [4, "Safe area with CCTV and a strict curfew, which my parents liked."],
  ];
  let reviews = 0;
  for (const [i, h] of worldHostels.slice(0, 10).entries()) {
    for (const [j, r] of ["reviewer1", "reviewer2"].entries()) {
      const [rating, text] = reviewTexts[(i + j) % reviewTexts.length];
      const res = await client.query(
        `INSERT INTO reviews (user_id,hostel_id,overall_rating,cleanliness,facilities,management,text_review,created_at)
         SELECT $1::int,$2::int,$3::int,$4::int,$5::int,$6::int,$7::text,NOW() - ($8::int * INTERVAL '1 day') WHERE NOT EXISTS (SELECT 1 FROM reviews WHERE user_id=$1::int AND hostel_id=$2::int)`,
        [people[r].id, h.id, rating, Math.min(5, rating + 1), rating, Math.max(1, rating - (i % 2)), text, 3 + i + j * 5],
      );
      reviews += res.rowCount;
    }
  }
  await client.query(
    `INSERT INTO reviews (user_id,hostel_id,overall_rating,cleanliness,facilities,management,text_review)
     SELECT $1::int,$2::int,4,5,4,4,'Wardens respond quickly and the rooms are well kept.' WHERE NOT EXISTS (SELECT 1 FROM reviews WHERE user_id=$1::int AND hostel_id=$2::int)`,
    [people.zara.id, hostelOne],
  );
  summary.reviews = reviews;

  // ---- Favourites, lists, search history, alerts (UC2, UC8) --------------------
  const favHostels = [worldHostels[0], worldHostels[1], worldHostels[11], worldHostels[4]];
  const favIds = [];
  for (const [i, h] of favHostels.entries()) {
    const r = await client.query(
      `INSERT INTO favorites (user_id,hostel_id,note,price_snapshot,availability_snapshot) VALUES ($1,$2,$3,$4,7)
       ON CONFLICT (user_id,hostel_id) DO UPDATE SET note=COALESCE(favorites.note,EXCLUDED.note) RETURNING id`,
      [student.id, h.id, ["Visit on Saturday", "Ask about AC rooms", null, "Backup option in Lahore"][i], [19000, 22000, 16500, 18000][i]],
    );
    favIds.push(r.rows[0].id);
  }
  const lists = {};
  for (const name of ["Near campus", "Budget picks"]) {
    const r = await client.query("INSERT INTO favorite_lists (user_id,name) VALUES ($1,$2) ON CONFLICT (user_id,name) DO UPDATE SET updated_at=NOW() RETURNING id", [student.id, name]);
    lists[name] = r.rows[0].id;
  }
  for (const [listName, favs] of [["Near campus", [favIds[0], favIds[1]]], ["Budget picks", [favIds[2]]]]) {
    for (const f of favs) await client.query("INSERT INTO favorite_list_items (list_id,favorite_id) VALUES ($1,$2) ON CONFLICT DO NOTHING", [lists[listName], f]);
  }
  for (const [source, q, filters] of [
    ["text", "Near FAST-NUCES", { mode: "university", university: "FAST-NUCES", sort: "recommended", amenities: [] }],
    ["voice", "girls hostel in Lahore under 20000 with wifi", { mode: "city", city: "Lahore", max_price: 20000, hostel_type: "girls", amenities: ["wifi"], sort: "recommended" }],
    ["text", "Near NUST", { mode: "university", university: "NUST", sort: "price", amenities: [] }],
  ]) {
    await client.query(
      "INSERT INTO hostel_search_history (user_id,source,query_text,filters,result_count) SELECT $1::int,$2::varchar,$3::varchar,$4::jsonb,5 WHERE NOT EXISTS (SELECT 1 FROM hostel_search_history WHERE user_id=$1::int AND query_text=$3::varchar)",
      [student.id, source, q, JSON.stringify(filters)],
    );
  }
  await client.query(
    "INSERT INTO hostel_availability_alerts (student_user_id,university,max_price,hostel_type) SELECT $1::int,'LUMS',25000,'girls' WHERE NOT EXISTS (SELECT 1 FROM hostel_availability_alerts WHERE student_user_id=$1::int AND university='LUMS')",
    [student.id],
  );

  // ---- Booking document requirements (UC11) -----------------------------------
  for (const h of [hostelOne, ids.hostelTwoId, ...worldHostels.map((x) => x.id)]) {
    for (const [code, label, required] of [["student_cnic", "Student CNIC / B-Form", true], ["student_card", "University student card", true], ["passport_photo", "Passport-size photo", false]]) {
      await client.query(
        "INSERT INTO booking_document_requirements (hostel_id,document_code,label,required,created_by_user_id) VALUES ($1,$2,$3,$4,$5) ON CONFLICT (hostel_id,document_code) DO NOTHING",
        [h, code, label, required, owner.id],
      );
    }
  }

  // ---- Attendance: last 14 days incl. late returns and a missed curfew --------
  const schedule = {
    [student.id]: { late: new Set([2, 5, 9]), missed: new Set() },
    [people.zara.id]: { late: new Set([7]), missed: new Set([3, 11]) },
    [people.mehak.id]: { late: new Set(), missed: new Set() },
  };
  let events = 0;
  for (const [sid, plan] of Object.entries(schedule)) {
    for (let d = 14; d >= 1; d -= 1) {
      const date = isoDate(d);
      const outAt = `${date}T08:${String(10 + (d % 40)).padStart(2, "0")}:00+05:00`;
      await ensureEvent(client, { hostelId: hostelOne, studentId: Number(sid), direction: "out", at: outAt, key: `world-${sid}-${date}-out`, wardenId: warden.id });
      events += 1;
      if (plan.missed.has(d)) {
        await client.query(
          `INSERT INTO attendance_exceptions (hostel_id,student_user_id,policy_date,exception_type,details) VALUES ($1,$2,$3,'absent_at_curfew','{"demo":"world"}'::jsonb)
           ON CONFLICT DO NOTHING`,
          [hostelOne, Number(sid), date],
        );
        continue; // did not come back that night
      }
      const inAt = plan.late.has(d) ? `${date}T22:${String(35 + (d % 20)).padStart(2, "0")}:00+05:00` : `${date}T${17 + (d % 4)}:${String(5 + d).padStart(2, "0")}:00+05:00`;
      await ensureEvent(client, { hostelId: hostelOne, studentId: Number(sid), direction: "in", at: inAt, key: `world-${sid}-${date}-in`, wardenId: warden.id });
      events += 1;
      if (plan.late.has(d)) {
        await client.query(
          `INSERT INTO attendance_exceptions (hostel_id,student_user_id,policy_date,exception_type,details,status) VALUES ($1,$2,$3,'late_return','{"demo":"world"}'::jsonb,'open')
           ON CONFLICT DO NOTHING`,
          [hostelOne, Number(sid), date],
        );
      }
    }
  }
  // Today (relative to now): Hira and Mehak went out and came back; Zara went
  // out an hour ago and has not returned yet (shows as "not returned" after curfew).
  const today = isoDate(0);
  const ago = (minutes) => new Date(Date.now() - minutes * 60000).toISOString();
  await ensureEvent(client, { hostelId: hostelOne, studentId: student.id, direction: "out", at: ago(8 * 60), key: `world-${student.id}-${today}-out`, wardenId: warden.id });
  await ensureEvent(client, { hostelId: hostelOne, studentId: student.id, direction: "in", at: ago(90), key: `world-${student.id}-${today}-in`, wardenId: warden.id });
  await ensureEvent(client, { hostelId: hostelOne, studentId: people.mehak.id, direction: "out", at: ago(7 * 60), key: `world-${people.mehak.id}-${today}-out`, wardenId: warden.id });
  await ensureEvent(client, { hostelId: hostelOne, studentId: people.mehak.id, direction: "in", at: ago(3 * 60), key: `world-${people.mehak.id}-${today}-in`, wardenId: warden.id });
  await ensureEvent(client, { hostelId: hostelOne, studentId: people.zara.id, direction: "out", at: ago(60), key: `world-${people.zara.id}-${today}-out`, wardenId: warden.id });
  summary.attendance_events = events + 5;

  // ---- Complaints in every state, including a related group ---------------------
  const now = new Date();
  const complaintDefs = [
    { key: "world-c-open", studentId: student.id, roomId: roomA102.id, category: "internet", severity: "high", status: "open", description: "Wi-Fi drops every evening between 8 and 11 PM in room A-102.", ageHours: 20 },
    { key: "world-c-progress", studentId: people.zara.id, roomId: roomA101.id, category: "maintenance", severity: "medium", status: "in_progress", description: "The geyser on the ground floor is not heating water.", ageHours: 30, assignedTo: warden.id },
    { key: "world-c-related", studentId: people.mehak.id, roomId: roomA103.id, category: "maintenance", severity: "medium", status: "open", description: "No hot water in the first-floor washroom since yesterday.", ageHours: 26 },
    { key: "world-c-resolved", studentId: student.id, roomId: roomA102.id, category: "furniture", severity: "low", status: "resolved", description: "A chair in the study room is broken.", ageHours: 72, assignedTo: warden.id, resolvedAt: new Date(now - 6 * 3600000), resolutionDueAt: new Date(now.getTime() + 66 * 3600000) },
    { key: "world-c-closed", studentId: people.mehak.id, roomId: roomA103.id, category: "food", severity: "medium", status: "closed", description: "Dinner was served cold two nights in a row.", ageHours: 200, assignedTo: warden.id, resolvedAt: new Date(now - 150 * 3600000) },
    { key: "world-c-reopened", studentId: people.zara.id, roomId: roomA101.id, category: "cleanliness", severity: "high", status: "in_progress", description: "Cockroaches seen in the kitchen area.", ageHours: 120, assignedTo: warden.id, reopenedAt: new Date(now - 10 * 3600000), reopenReason: "They are back after the spray, please call pest control.", reopenCount: 1 },
    { key: "world-c-escalated", studentId: student.id, roomId: roomA102.id, category: "security", severity: "high", status: "in_progress", priority: "urgent", description: "The back gate lock is broken and stays open at night.", ageHours: 48, assignedTo: warden.id, escalatedAt: new Date(now - 24 * 3600000) },
  ];
  const complaints = {};
  for (const c of complaintDefs) {
    const { row, created } = await ensureComplaintRow(client, { ...c, hostelId: hostelOne });
    complaints[c.key] = row;
    if (!created) continue;
    await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id,changed_at) VALUES ($1,NULL,'open',$2,$3)", [row.id, c.studentId, row.created_at]);
    if (c.status !== "open") {
      await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id,changed_at) VALUES ($1,'open','in_progress',$2,$3)", [row.id, warden.id, new Date(new Date(row.created_at).getTime() + 2 * 3600000)]);
    }
    if (["resolved", "closed"].includes(c.status)) {
      await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id,changed_at) VALUES ($1,'in_progress','resolved',$2,$3)", [row.id, warden.id, c.resolvedAt]);
      await client.query(
        "INSERT INTO complaint_resolution_records (complaint_id,final_status,safe_resolution_summary,actions_taken,resolver_user_id,resolved_at) VALUES ($1,'resolved',$2,$3,$4,$5) ON CONFLICT (complaint_id) DO NOTHING",
        [row.id, c.category === "food" ? "Kitchen staff now serve dinner from heated trays." : "The broken chair was replaced.", c.category === "food" ? "Bought two food warmers and briefed the cook." : "Carpenter replaced the chair on the same day.", warden.id, c.resolvedAt],
      );
    }
    if (c.status === "closed") {
      await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id,changed_at) VALUES ($1,'resolved','closed',$2,$3)", [row.id, c.studentId, new Date(c.resolvedAt.getTime() + 3600000)]);
      await client.query("INSERT INTO complaint_resolution_feedback (complaint_id,student_user_id,rating,comment) VALUES ($1,$2,4,'Food is warm now, thanks!') ON CONFLICT (complaint_id) DO NOTHING", [row.id, c.studentId]);
    }
    if (c.reopenCount) {
      await client.query("INSERT INTO complaint_status_history (complaint_id,previous_status,next_status,changed_by_user_id,changed_at) VALUES ($1,'resolved','in_progress',$2,$3)", [row.id, c.studentId, c.reopenedAt]);
    }
  }
  // Related group: the hot-water complaint is grouped under the geyser complaint.
  await client.query(
    `INSERT INTO complaint_related_links (source_complaint_id,primary_complaint_id,reason,idempotency_key,linked_by_user_id)
     VALUES ($1,$2,'Same geyser fault affects both floors','world-related-geyser',$3) ON CONFLICT DO NOTHING`,
    [complaints["world-c-related"].id, complaints["world-c-progress"].id, warden.id],
  );
  await client.query(
    `INSERT INTO complaint_owner_escalations (complaint_id,reason,urgency,idempotency_key,escalated_by_user_id)
     VALUES ($1,'Lock replacement needs owner approval and budget.','urgent','world-escalate-gate',$2) ON CONFLICT DO NOTHING`,
    [complaints["world-c-escalated"].id, warden.id],
  );
  for (const [key, userId, text] of [
    ["world-c-open", warden.id, "Thanks for reporting. Does it happen on all devices or only your laptop?"],
    ["world-c-open", student.id, "Both my phone and laptop disconnect."],
    ["world-c-progress", warden.id, "Plumber is booked for tomorrow morning."],
  ]) {
    await client.query("INSERT INTO chatbot_complaint_comments (complaint_id,user_id,content) SELECT $1::int,$2::int,$3::text WHERE NOT EXISTS (SELECT 1 FROM chatbot_complaint_comments WHERE complaint_id=$1::int AND content=$3::text)", [complaints[key].id, userId, text]);
  }
  await client.query(
    "INSERT INTO complaint_activity_events (complaint_id,event_type,actor_user_id,details) SELECT $1::int,'clarification_requested',$2::int,$3::jsonb WHERE NOT EXISTS (SELECT 1 FROM complaint_activity_events WHERE complaint_id=$1::int AND event_type='clarification_requested')",
    [complaints["world-c-open"].id, warden.id, JSON.stringify({ message: "Does it happen on all devices or only your laptop?" })],
  );
  summary.complaints = Object.keys(complaints).length + 2;

  // ---- Emergencies: a resolved one for history (base seed has an active one) ----
  const resolved = await client.query(
    `INSERT INTO emergency_incidents (student_user_id,hostel_id,booking_id,room_id,alert_type,description,status,latitude,longitude,location_accuracy_m,idempotency_key,resolved_by_user_id,resolved_at,resolution_reason,created_at)
     VALUES ($1,$2,$3,$4,'safety','Stranger seen near the back gate (fictional).','resolved',33.6763,73.0112,20,'world-emergency-resolved',$5,NOW()-INTERVAL '2 days','Guard checked the area; gate locked.',NOW()-INTERVAL '2 days 1 hour')
     ON CONFLICT (idempotency_key) DO UPDATE SET description=EXCLUDED.description RETURNING id`,
    [people.zara.id, hostelOne, zaraBooking.id, roomA101.id, warden.id],
  );
  for (const [type, offsetMin, actor, details] of [["created", 0, people.zara.id, {}], ["acknowledged", 3, warden.id, { reason: "On my way" }], ["note", 10, warden.id, { note: "Guard is checking the back gate." }], ["resolved", 25, warden.id, { reason: "Gate locked, area safe." }]]) {
    await client.query(
      `INSERT INTO emergency_timeline_events (incident_id,event_type,actor_user_id,details,created_at)
       SELECT $1::bigint,$2::varchar,$3::int,$4::jsonb,NOW()-INTERVAL '2 days 1 hour' + ($5::int * INTERVAL '1 minute') WHERE NOT EXISTS (SELECT 1 FROM emergency_timeline_events WHERE incident_id=$1::bigint AND event_type=$2::varchar)`,
      [resolved.rows[0].id, type, actor, JSON.stringify(details), offsetMin],
    );
  }

  // ---- Transport service with stops and assignments (P-8) ----------------------
  let service = await client.query("SELECT id FROM hostel_transport_services WHERE hostel_id=$1 AND name='Green View Campus Shuttle'", [hostelOne]);
  if (!service.rowCount) {
    service = await client.query(
      `INSERT INTO hostel_transport_services (hostel_id,name,mode,vehicle_number,driver_name,driver_phone,operating_days,safety_features,monthly_cost,created_by_user_id)
       VALUES ($1,'Green View Campus Shuttle','shuttle','LEA-2041','Rashid Mehmood','0300-0000099','["Mon","Tue","Wed","Thu","Fri"]','["Verified driver","GPS tracked","Female attendant"]',3500,$2) RETURNING id`,
      [hostelOne, warden.id],
    );
    const sid = service.rows[0].id;
    const stops = [];
    for (const [i, [name, lat, lng, time]] of [["Green View Hostel gate", 33.676, 73.0115, "07:30"], ["G-10 Markaz", 33.6750, 73.0150, "07:40"], ["FAST-NUCES H-11 main gate", 33.6560, 72.9876, "08:00"]].entries()) {
      const s = await client.query("INSERT INTO hostel_transport_stops (service_id,name,latitude,longitude,stop_order,scheduled_time) VALUES ($1,$2,$3,$4,$5,$6) RETURNING id", [sid, name, lat, lng, i, time]);
      stops.push(s.rows[0].id);
    }
    for (const studentId of [student.id, people.zara.id]) {
      const a = await client.query(
        "INSERT INTO student_transport_assignments (service_id,student_user_id,pickup_stop_id,dropoff_stop_id,assigned_by_user_id) VALUES ($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING RETURNING id",
        [sid, studentId, stops[0], stops[2], warden.id],
      );
      if (a.rowCount) {
        for (const [type, minutesAgo] of [["departed", 1500], ["picked_up", 1495], ["arrived", 1470], ["delayed", 60]]) {
          await client.query(
            "INSERT INTO transport_trip_events (assignment_id,event_type,occurred_at,note,idempotency_key,created_by_user_id) VALUES ($1,$2,NOW()-($3::int * INTERVAL '1 minute'),$4,$5,$6) ON CONFLICT DO NOTHING",
            [a.rows[0].id, type, minutesAgo, type === "delayed" ? "Traffic on Kashmir Highway, ~15 minutes late." : null, `world-trip-${a.rows[0].id}-${type}`, warden.id],
          );
        }
      }
    }
  }

  // ---- Location sharing with history + geofences (P-7) ---------------------------
  await client.query("UPDATE location_sharing_sessions SET history_enabled=true, geofencing_enabled=true, expires_at=GREATEST(expires_at, NOW()+INTERVAL '30 days') WHERE id=$1", [ids.locationSessionId]);
  const trail = [[33.6761, 73.0116, 300], [33.6720, 73.0080, 250], [33.6650, 73.0000, 200], [33.6590, 72.9920, 150], [33.6562, 72.9880, 120], [33.6565, 72.9885, 60], [33.6700, 73.0060, 30], [33.6760, 73.0114, 10]];
  const updateIds = [];
  for (const [i, [lat, lng, minutesAgo]] of trail.entries()) {
    const u = await client.query(
      `INSERT INTO location_sharing_updates (session_id,latitude,longitude,accuracy_m,client_event_id,reported_at) VALUES ($1,$2,$3,12,$4,NOW()-($5::int * INTERVAL '1 minute'))
       ON CONFLICT (session_id,client_event_id) DO UPDATE SET reported_at=EXCLUDED.reported_at RETURNING id`,
      [ids.locationSessionId, lat, lng, `world-trail-${i}`, minutesAgo],
    );
    updateIds.push(u.rows[0].id);
  }
  const zones = {};
  for (const [name, lat, lng, radius] of [["Green View Hostel", 33.676, 73.0115, 200], ["FAST-NUCES Campus", 33.6560, 72.9876, 400]]) {
    let g = await client.query("SELECT id FROM location_geofences WHERE parent_user_id=$1 AND student_user_id=$2 AND name=$3 AND active=true", [users.parent.id, student.id, name]);
    if (!g.rowCount) g = await client.query("INSERT INTO location_geofences (student_user_id,parent_user_id,name,latitude,longitude,radius_m) VALUES ($1,$2,$3,$4,$5,$6) RETURNING id", [student.id, users.parent.id, name, lat, lng, radius]);
    zones[name] = g.rows[0].id;
  }
  for (const [zone, idx, type, minutesAgo] of [["Green View Hostel", 1, "exited", 250], ["FAST-NUCES Campus", 4, "entered", 120], ["FAST-NUCES Campus", 6, "exited", 30], ["Green View Hostel", 7, "entered", 10]]) {
    await client.query(
      "INSERT INTO location_geofence_events (geofence_id,session_id,location_update_id,event_type,occurred_at) VALUES ($1,$2,$3,$4,NOW()-($5::int * INTERVAL '1 minute')) ON CONFLICT DO NOTHING",
      [zones[zone], ids.locationSessionId, updateIds[idx], type, minutesAgo],
    );
  }

  // ---- Meeting requests (P-4) -------------------------------------------------
  for (const [topic, status, daysAhead, note] of [["Discuss attendance and late returns", "pending", 3, null], ["Room change for next semester", "accepted", 6, "Please come to the office at the scheduled time."]]) {
    await client.query(
      `INSERT INTO parent_staff_meeting_requests (parent_user_id,student_user_id,hostel_id,requested_staff_user_id,scheduled_for,duration_minutes,mode,topic,status,response_note,responded_by_user_id,responded_at)
       SELECT $1::int,$2::int,$3::int,$4::int,NOW()+($5::int * INTERVAL '1 day'),30,'in_person',$6::varchar,$7::varchar,$8::text,CASE WHEN $7::varchar='accepted' THEN $4::int END,CASE WHEN $7::varchar='accepted' THEN NOW() END
       WHERE NOT EXISTS (SELECT 1 FROM parent_staff_meeting_requests WHERE parent_user_id=$1::int AND topic=$6::varchar)`,
      [users.parent.id, student.id, hostelOne, warden.id, daysAhead, topic, status, note],
    );
  }

  // ---- Announcements (P-9) ------------------------------------------------------
  for (const [title, body] of [
    ["Mess timing update", "From Monday dinner will be served 7:30-10:00 PM."],
    ["Water tank cleaning", "Water supply will be off on Saturday 10 AM - 1 PM for tank cleaning."],
    ["Fire drill", "A fire drill will be held on Friday at 6 PM. Please gather at the front lawn."],
  ]) {
    await client.query("INSERT INTO announcements (hostel_id,author_user_id,title,body,audience) SELECT $1::int,$2::int,$3::varchar,$4::text,'residents' WHERE NOT EXISTS (SELECT 1 FROM announcements WHERE hostel_id=$1::int AND title=$3::varchar)", [hostelOne, warden.id, title, body]);
  }

  // ---- Invoices for the second child and an upcoming one (P-6) --------------------
  const schedule1 = await client.query("SELECT id FROM hostel_fee_schedules WHERE hostel_id=$1 ORDER BY id LIMIT 1", [hostelOne]);
  if (schedule1.rowCount) {
    for (const [booking, studentId] of [[zaraBooking, people.zara.id], [mehakBooking, people.mehak.id]]) {
      const a = await client.query(
        `INSERT INTO student_fee_assignments (schedule_id,booking_id,student_user_id,starts_on,ends_on,active,assigned_by_user_id)
         VALUES ($1,$2,$3,'2026-09-01','2027-06-30',true,$4) ON CONFLICT (schedule_id,booking_id) DO UPDATE SET active=true RETURNING id`,
        [schedule1.rows[0].id, booking.id, studentId, owner.id],
      );
      await client.query(
        "INSERT INTO fee_invoices (assignment_id,billing_month,due_date,amount,currency,status) VALUES ($1,date_trunc('month',CURRENT_DATE)::date,CURRENT_DATE+5,12000,'PKR','pending') ON CONFLICT (assignment_id,billing_month) DO NOTHING",
        [a.rows[0].id],
      );
    }
  }

  // ---- Notifications for every role ------------------------------------------
  const notes = [
    [users.parent.id, "fee_reminder", "Rent reminder", "Hira's September rent of PKR 6,000 is overdue."],
    [users.parent.id, "attendance_exception", "Missed curfew", "Zara was recorded outside the hostel after curfew."],
    [student.id, "complaint_reply", "Reply on your complaint", "Does it happen on all devices or only your laptop?"],
    [student.id, "hostel_availability", "Saved hostel available", "Margalla View Girls Hostel has a free bed."],
    [warden.id, "complaint_owner_escalated", "Complaint escalated", "Broken back-gate lock escalated to the owner."],
    [owner.id, "complaint_owner_escalated", "Complaint escalated", "A warden escalated an urgent security complaint."],
    [users.admin.id, "university_request", "University addition requested", "A student asked to add LUMS (Lahore)."],
  ];
  for (const [userId, type, title, body] of notes) {
    await client.query("INSERT INTO notifications (user_id,type,title,body,data) SELECT $1::int,$2::varchar,$3::varchar,$4::text,'{\"demo\":\"world\"}'::jsonb WHERE NOT EXISTS (SELECT 1 FROM notifications WHERE user_id=$1::int AND title=$3::varchar AND body=$4::text)", [userId, type, title, body]);
  }

  // ---- Admin queues: chat escalation and a reported message ---------------------
  const session = await client.query("SELECT id FROM chat_sessions WHERE user_id=$1 ORDER BY created_at LIMIT 1", [student.id]);
  if (session.rowCount) {
    await client.query(
      `INSERT INTO chatbot_support_escalations (session_id,user_id,reason,conversation_snapshot)
       SELECT $1::uuid,$2::int,'The bot could not explain why my booking is still pending.','{"demo":"world"}'::jsonb
       WHERE NOT EXISTS (SELECT 1 FROM chatbot_support_escalations WHERE session_id=$1::uuid)`,
      [session.rows[0].id, student.id],
    );
  }
  let convo = await client.query("SELECT id FROM conversations WHERE conversation_type='warden_student' AND student_user_id=$1 AND staff_user_id=$2 AND hostel_id=$3", [people.zara.id, warden.id, hostelOne]);
  if (!convo.rowCount) {
    convo = await client.query(
      "INSERT INTO conversations (conversation_type,parent_user_id,student_user_id,hostel_id,staff_user_id) VALUES ('warden_student',$1,$2,$3,$4) RETURNING id",
      [users.parent.id, people.zara.id, hostelOne, warden.id],
    );
  }
  if (convo.rowCount) {
    const m = await client.query(
      `INSERT INTO conversation_messages (conversation_id,sender_user_id,body) SELECT $1::bigint,$2::int,'Buy cheap assignment help at www.example.invalid!!!'
       WHERE NOT EXISTS (SELECT 1 FROM conversation_messages WHERE conversation_id=$1::bigint AND body LIKE 'Buy cheap%') RETURNING id`,
      [convo.rows[0].id, people.zara.id],
    );
    const messageId = m.rowCount ? m.rows[0].id : (await client.query("SELECT id FROM conversation_messages WHERE conversation_id=$1 AND body LIKE 'Buy cheap%'", [convo.rows[0].id])).rows[0]?.id;
    if (messageId) {
      await client.query("INSERT INTO conversation_message_reports (message_id,reporter_user_id,reason,details) VALUES ($1,$2,'spam','Advertising in the warden chat') ON CONFLICT DO NOTHING", [messageId, warden.id]);
    }
  }

  // Keep bed inventory consistent with the seeded residents: every room has
  // its beds, beds used by confirmed bookings are occupied, and free capacity
  // is what is really left.
  await client.query(`INSERT INTO room_beds (room_id,bed_number,status)
    SELECT r.id, 'BED-' || g, 'available' FROM rooms r CROSS JOIN LATERAL generate_series(1, GREATEST(r.capacity,1)) g
    WHERE NOT EXISTS (SELECT 1 FROM room_beds x WHERE x.room_id=r.id)
    ON CONFLICT (room_id,bed_number) DO NOTHING`);
  await client.query(`INSERT INTO room_beds (room_id,bed_number,status)
    SELECT DISTINCT b.room_id, b.bed_number, 'occupied' FROM bookings b
    WHERE b.status='confirmed' AND b.room_id IS NOT NULL AND NULLIF(TRIM(b.bed_number),'') IS NOT NULL
    ON CONFLICT (room_id,bed_number) DO NOTHING`);
  await client.query(`UPDATE room_beds rb SET status = CASE WHEN EXISTS (SELECT 1 FROM bookings b
      WHERE b.room_id=rb.room_id AND b.bed_number=rb.bed_number AND b.status='confirmed') THEN 'occupied' ELSE 'available' END`);
  await client.query(`UPDATE rooms r SET available_capacity = GREATEST(0, r.capacity - (SELECT COUNT(*) FROM bookings b
      WHERE b.room_id=r.id AND b.status='confirmed'))`);

  return summary;
}

module.exports = { seedWorld, RESIDENTS, RESIDENT_PASSWORD };
