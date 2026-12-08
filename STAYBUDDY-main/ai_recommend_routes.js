"use strict";
// AI Recommendation Engine (hybrid content-based + collaborative), served by
// the main backend so it works wherever the app is deployed.
//
// It follows the same method as ml-notebooks/app_api.py (student preference
// vector -> cosine similarity with each hostel's feature vector, food / room
// compatibility multipliers, student-type alpha for the hybrid blend), but it
// ranks the hostels that are registered and published in StayBuddy instead of
// the sample CSV dataset the Python notebook was trained on.

const fs = require("fs");
const path = require("path");

let hybridConfig = { best_alpha: 0.18, type_alphas: { study_focused: 0.1, budget_conscious: 0.08, comfort_seeking: 0.06, balanced: 0.0 } };
try {
  hybridConfig = JSON.parse(fs.readFileSync(path.join(__dirname, "ml-notebooks", "models", "hybrid_config.json"), "utf8"));
} catch (_) { /* defaults above */ }

const TECH_DEPTS = ["Computer Science", "Electrical Engineering", "Software Engineering", "Cyber Security", "Data Science"];
const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
const num = (v) => (v === null || v === undefined || v === "" || Number.isNaN(Number(v)) ? null : Number(v));
const lowerList = (v) => (Array.isArray(v) ? v : []).map((x) => String(x).toLowerCase().trim());

function classifyStudentType(study, priceSens, comfort) {
  if (study > 0.7) return "study_focused";
  if (priceSens > 0.7) return "budget_conscious";
  if (comfort > 0.7) return "comfort_seeking";
  return "balanced";
}

// Hostel food_type values: halal / veg / non-veg / both / none.
function foodCompat(pref, hostelFood, mealIncluded) {
  const f = String(hostelFood || "").toLowerCase();
  if (!mealIncluded && !f) return 0.8;
  if (pref === "None" || pref === "Both") return 1.0;
  if (!f || f === "both" || f === "halal") return 0.9;
  if (pref === "Veg") return f.includes("veg") && !f.includes("non") ? 1.0 : 0.3;
  if (pref === "Non-Veg") return f.includes("non") ? 1.0 : 0.6;
  return 0.8;
}

const ROOM_ALIASES = { single: ["single"], double: ["double", "shared"], triple: ["triple", "shared"], dormitory: ["dorm", "dormitory"] };
function roomCompat(preferred, available) {
  const list = lowerList(available);
  if (!list.length) return 0.5;
  const want = ROOM_ALIASES[String(preferred || "").toLowerCase()] || [String(preferred || "").toLowerCase()];
  if (list.some((r) => want.includes(r))) return 1.0;
  const alts = { single: ["double", "shared"], double: ["single", "triple", "shared"], dormitory: ["triple", "shared"], triple: ["double", "dorm", "dormitory", "shared"] };
  return (alts[String(preferred || "").toLowerCase()] || []).some((a) => list.includes(a)) ? 0.6 : 0.3;
}

const AMENITY_MATCH = {
  wifi: ["wifi", "internet"], "hot water": ["hot water", "geyser"], ac: ["air conditioning", "ac"], generator: ["generator", "ups", "backup power"],
  "study room": ["study room", "library"], laundry: ["laundry"], security: ["security guard", "security", "cctv"], cctv: ["cctv"],
  gym: ["gym"], mess: ["mess", "meals"], transport: ["transport", "pick and drop", "shuttle"], parking: ["parking"],
};
function hasAmenity(amenities, wanted) {
  const keys = AMENITY_MATCH[String(wanted).toLowerCase()] || [String(wanted).toLowerCase()];
  return amenities.some((a) => keys.some((k) => a.includes(k)));
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}
function minMax(map) {
  const vals = [...map.values()];
  const lo = Math.min(...vals), hi = Math.max(...vals);
  if (!(hi > lo)) return map;
  return new Map([...map].map(([k, v]) => [k, (v - lo) / (hi - lo)]));
}

function registerAiRecommendRoutes({ app, pool, verifyAuthToken }) {
  app.post("/api/ai/recommend", async (req, res) => {
    try {
      const b = req.body || {};
      let gender = b.gender === "Male" ? "Male" : "Female";
      // 17.x: a signed-in student always gets hostels for their own profile
      // gender, whatever the form says.
      try {
        const token = String(req.headers.authorization || "").replace("Bearer ", "").trim();
        const user = token && typeof verifyAuthToken === "function" ? verifyAuthToken(token) : null;
        if (user && user.role === "student") {
          const g = (await pool.query("SELECT LOWER(gender) AS g FROM student_profiles WHERE user_id=$1", [user.id])).rows[0]?.g;
          if (g === "male") gender = "Male";
          else if (g === "female") gender = "Female";
        }
      } catch (_) { /* fall back to the form value */ }
      const department = String(b.department || "");
      const budgetMax = clamp(num(b.budget_max) ?? 20000, 1000, 500000);
      const maxDist = clamp(num(b.max_distance_km) ?? 3, 0.1, 100);
      const study = clamp(num(b.study_preference) ?? 0.6);
      const foodPref = ["Veg", "Non-Veg", "Both", "None"].includes(b.food_preference) ? b.food_preference : "Both";
      const roomType = String(b.room_type || "Single");
      const priceSens = clamp(num(b.price_sensitivity) ?? 0.6);
      const comfort = clamp(num(b.comfort_preference) ?? 0.5);
      const noiseTol = clamp(num(b.noise_tolerance) ?? 0.3);
      const curfewFlex = clamp(num(b.curfew_flexibility) ?? 0.5);
      const needsTransport = b.needs_transport === true;
      const mustHave = Array.isArray(b.must_have) ? b.must_have.map(String).slice(0, 20) : [];
      const topK = Math.round(clamp(num(b.top_k) ?? 5, 1, 20));

      const wantType = gender === "Female" ? "girls" : "boys";
      const rows = (await pool.query(`
        SELECT h.id, h.name, h.hostel_type, h.area, h.city, h.latitude, h.longitude, h.distance_from_fast_km,
               h.single_room_price, h.double_room_price, h.dorm_room_price, h.meal_included, h.food_type,
               h.room_types_available, h.amenities, h.internet_speed_mbps, h.noise_level, h.curfew_hour,
               h.study_environment_score, h.available_capacity,
               COALESCE((SELECT AVG(r.overall_rating) FROM reviews r WHERE r.hostel_id=h.id),0)::float AS avg_rating,
               (SELECT COUNT(*) FROM reviews r WHERE r.hostel_id=h.id)::int AS review_count,
               (SELECT COUNT(*) FROM bookings bk WHERE bk.hostel_id=h.id AND bk.status IN ('confirmed','completed'))::int AS bookings
          FROM hostels h
         WHERE h.publication_status='published'
           -- 17.x: only registered hostels of the student's gender. A hostel
           -- with no type set counts only if its name says boys/girls.
           AND (LOWER(COALESCE(h.hostel_type,'')) = $1
                OR (COALESCE(TRIM(h.hostel_type),'') = '' AND LOWER(h.name) LIKE '%' || $1 || '%'))`, [wantType])).rows;
      if (!rows.length) return res.json({ success: true, engine: "staybuddy_hybrid_v2", gender, student_type: classifyStudentType(study, priceSens, comfort), alpha_used: 0, count: 0, recommendations: [] });

      const priceOf = (h) => {
        const prices = [h.single_room_price, h.double_room_price, h.dorm_room_price].map(num).filter((v) => v && v > 0);
        const byType = { single: num(h.single_room_price), double: num(h.double_room_price), triple: num(h.double_room_price), dormitory: num(h.dorm_room_price) }[roomType.toLowerCase()];
        return byType || (prices.length ? Math.min(...prices) : null);
      };
      const maxPrice = Math.max(1, ...rows.map(priceOf).filter(Boolean), budgetMax);
      const maxDistance = Math.max(1, ...rows.map((h) => num(h.distance_from_fast_km)).filter((v) => v !== null), maxDist);
      const maxNet = Math.max(1, ...rows.map((h) => num(h.internet_speed_mbps)).filter((v) => v !== null));

      // Student vector (same terms and weights as app_api.build_student_vector).
      const internetScore = TECH_DEPTS.includes(department) ? 0.9 : 0.5;
      const foodScore = { Veg: 0.33, "Non-Veg": 0.66, Both: 1.0 }[foodPref] ?? 0.5;
      const base = [
        clamp(1 - budgetMax / maxPrice), clamp(1 - maxDist / maxDistance), study, study,
        gender === "Female" ? 0.9 : 0.7, comfort, Math.min(mustHave.length / 14, 1), priceSens,
        internetScore, 1 - noiseTol, foodScore, curfewFlex, needsTransport ? 1 : 0, foodPref !== "None" ? 1 : 0, priceSens * 0.5,
      ];
      let weights = [
        priceSens, 1.0, study, study, gender === "Female" ? 0.9 : 0.7, comfort, Math.min(mustHave.length / 5, 1), priceSens,
        internetScore, 1 - noiseTol, 0.8, curfewFlex, needsTransport ? 1 : 0, 0.7, priceSens * 0.5,
      ];
      const wsum = weights.reduce((a, c) => a + c, 0) + 1e-9;
      weights = weights.map((w) => w / wsum);
      const svec = base.map((v, i) => v * weights[i]);

      const cb = new Map(), cf = new Map(), info = new Map();
      for (const h of rows) {
        const amenities = lowerList(h.amenities);
        const price = priceOf(h);
        const dist = num(h.distance_from_fast_km);
        const rating = num(h.avg_rating) || 0;
        const studyEnv = num(h.study_environment_score);
        const noise = num(h.noise_level); // 1 (quiet) .. 5 (loud)
        const curfew = num(h.curfew_hour);
        const net = num(h.internet_speed_mbps);
        const priceNorm = price ? clamp(1 - price / maxPrice) : 0.5;
        // Hostel feature vector in the same order as hybrid_config.cb_feature_cols.
        const hvec = [
          priceNorm,
          dist !== null ? clamp(1 - dist / maxDistance) : 0.5,
          rating ? rating / 5 : 0.5,
          studyEnv !== null ? clamp(studyEnv > 1 ? studyEnv / 10 : studyEnv) : (hasAmenity(amenities, "study room") ? 0.75 : 0.5),
          hasAmenity(amenities, "security") ? (hasAmenity(amenities, "cctv") ? 0.95 : 0.8) : 0.5,
          clamp((hasAmenity(amenities, "ac") ? 0.4 : 0) + (hasAmenity(amenities, "laundry") ? 0.2 : 0) + (hasAmenity(amenities, "gym") ? 0.2 : 0) + 0.2),
          Math.min(amenities.length / 14, 1),
          clamp(priceNorm * 0.6 + (rating ? rating / 5 : 0.5) * 0.4),
          net !== null ? clamp(net / maxNet) : (hasAmenity(amenities, "wifi") ? 0.6 : 0.2),
          noise !== null ? clamp(1 - (noise - 1) / 4) : 0.5,
          h.meal_included ? 1.0 : 0.33,
          curfew !== null ? clamp((curfew - 18) / 6) : 0.5,
          hasAmenity(amenities, "transport") ? 1 : 0,
          h.meal_included ? 1 : 0,
          hasAmenity(amenities, "generator") ? 1 : 0,
        ];
        let score = cosine(svec, hvec);
        score *= foodCompat(foodPref, h.food_type, h.meal_included);
        score *= 0.7 + 0.3 * roomCompat(roomType, h.room_types_available);
        score *= 0.85 + 0.15 * (Number(h.available_capacity) > 0 ? 1 : 0);
        // Hard preferences the student set: budget, distance and must-haves.
        if (price && price > budgetMax) score *= clamp(1 - (price - budgetMax) / budgetMax, 0.25, 1);
        if (dist !== null && dist > maxDist) score *= clamp(1 - (dist - maxDist) / Math.max(maxDist, 1), 0.3, 1);
        if (mustHave.length) score *= 0.5 + 0.5 * (mustHave.filter((m) => hasAmenity(amenities, m)).length / mustHave.length);
        cb.set(h.id, score);
        // Collaborative signal from how residents rated and booked each hostel.
        cf.set(h.id, (rating ? rating / 5 : 0.5) * 0.6 + Math.min(Number(h.bookings) / 10, 1) * 0.4);
        info.set(h.id, { h, price, dist, rating });
      }
      const cbN = minMax(cb), cfN = minMax(cf);
      const stype = classifyStudentType(study, priceSens, comfort);
      // With little resident history in the app, lean on the student's own
      // preferences (content-based) instead of the trained notebook alpha.
      const interactions = rows.reduce((a, h) => a + Number(h.review_count) + Number(h.bookings), 0);
      const trainedAlpha = hybridConfig.type_alphas?.[stype] ?? hybridConfig.best_alpha ?? 0.18;
      const alpha = interactions >= 200 ? Math.max(trainedAlpha, 0.5) : 0.8;
      const hybrid = minMax(new Map(rows.map((h) => [h.id, alpha * (cbN.get(h.id) || 0) + (1 - alpha) * (cfN.get(h.id) || 0)])));

      const recommendations = [...hybrid.entries()]
        .sort((a, b2) => b2[1] - a[1])
        .slice(0, topK)
        .map(([id, score]) => {
          const { h, price, dist, rating } = info.get(id);
          return {
            hostel_id: String(id),
            hostel_name: h.name,
            hostel_type: h.hostel_type || "",
            area: [h.area, h.city].filter(Boolean).join(", "),
            latitude: num(h.latitude) ?? 0,
            longitude: num(h.longitude) ?? 0,
            single_room_price: price ?? 0,
            distance_from_fast_km: dist ?? 0,
            overall_rating: Math.round(rating * 10) / 10,
            hybrid_score: Math.round(score * 10000) / 10000,
            cb_score: Math.round((cbN.get(id) || 0) * 10000) / 10000,
            cf_score: Math.round((cfN.get(id) || 0) * 10000) / 10000,
            student_type: stype,
            alpha_used: alpha,
          };
        });
      res.json({ success: true, engine: "staybuddy_hybrid_v2", gender, student_type: stype, alpha_used: alpha, count: recommendations.length, recommendations });
    } catch (error) {
      console.error("AI recommend failed:", error.message);
      res.status(500).json({ success: false, error: "Could not build recommendations right now", recommendations: [] });
    }
  });
}

module.exports = { registerAiRecommendRoutes };
