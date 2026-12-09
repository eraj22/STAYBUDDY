// Round 20: stops the assistant from acting on a person who is not in the
// user's records. "Change city of Umair Ali" when only "Umair Khan" and
// "Ali Ahmed" exist must not be matched to some other resident.

const NOT_A_NAME = new Set(("to from and or in on at is was has have the a an of for with by about " +
  "city phone number mobile room bed floor cnic email address guardian guardians father mother brother sister uncle aunt " +
  "son daughter child details detail profile rent fee fees dues hostel university department semester name names " +
  "ka ki ke ko se ne hai please kindly now today change update edit set move record add remove delete show list tell " +
  "s his her their account login password status booking complaint leave penalty message call").split(" "));

// Everyone this user can see by name: residents, guardians, wardens, linked children.
async function peopleFor(pool, user) {
  const q = async (sql, args) => { try { return (await pool.query(sql, args)).rows.map((r) => r.name); } catch (_) { return []; } };
  if (!user) return [];
  if (user.role === "owner" || user.role === "warden") {
    const hostels = user.role === "owner"
      ? "SELECT hostel_id FROM hostel_owners WHERE owner_user_id=$1"
      : "SELECT hostel_id FROM warden_assignments WHERE warden_user_id=$1";
    const [residents, guardians, formGuardians, wardens] = await Promise.all([
      q(`SELECT DISTINCT u.name FROM bookings b JOIN users u ON u.id=b.user_id WHERE b.hostel_id IN (${hostels})`, [user.id]),
      q(`SELECT DISTINCT g.name FROM student_guardians g JOIN bookings b ON b.user_id=g.student_user_id WHERE b.hostel_id IN (${hostels})`, [user.id]),
      q(`SELECT DISTINCT ba.parent_name AS name FROM booking_applications ba JOIN bookings b ON b.id=ba.booking_id WHERE b.hostel_id IN (${hostels})`, [user.id]),
      q(`SELECT DISTINCT u.name FROM warden_assignments wa JOIN users u ON u.id=wa.warden_user_id WHERE wa.hostel_id IN (${hostels})`, [user.id]),
    ]);
    return [...residents, ...guardians, ...formGuardians, ...wardens];
  }
  if (user.role === "parent") {
    const [children, wardens] = await Promise.all([
      q(`SELECT u.name FROM parent_student_links l JOIN users u ON u.id=l.student_user_id WHERE l.parent_user_id=$1 AND l.status='active'`, [user.id]),
      q(`SELECT DISTINCT u.name FROM parent_student_links l JOIN bookings b ON b.user_id=l.student_user_id AND b.status='confirmed'
           JOIN warden_assignments wa ON wa.hostel_id=b.hostel_id JOIN users u ON u.id=wa.warden_user_id
          WHERE l.parent_user_id=$1 AND l.status='active'`, [user.id]),
    ]);
    return [...children, ...wardens];
  }
  return [];
}

const words = (text) => [...String(text || "").matchAll(/[A-Za-z]+/g)].map((m) => ({ raw: m[0], low: m[0].toLowerCase(), start: m.index, end: m.index + m[0].length }));

/** Names the message uses that match nobody in `people`, with close matches. */
function unknownNames(message, people) {
  const names = [...new Set((people || []).filter(Boolean).map((n) => String(n).trim()).filter(Boolean))];
  const nameWords = names.map((n) => words(n).map((w) => w.low));
  const known = new Set(nameWords.flat().filter((w) => w.length >= 3));
  const isPartOfName = (a, b) => nameWords.some((ws) => ws.some((w, i) => w === a && ws[i + 1] === b));
  const text = String(message || "");
  const ws = words(text);
  const found = [];
  for (let i = 0; i + 1 < ws.length; i++) {
    const w = ws[i], next = ws[i + 1];
    if (!known.has(w.low)) continue;
    if (i > 0 && /^\s+$/.test(text.slice(ws[i - 1].end, w.start)) && isPartOfName(ws[i - 1].low, w.low)) continue;
    if (!/^\s+$/.test(text.slice(w.end, next.start))) continue; // "Umair's", "Umair, ..." are not two-word names
    if (NOT_A_NAME.has(next.low) || next.low.length < 3) continue;
    const looksLikeName = /^[A-Z]/.test(next.raw) || known.has(next.low);
    if (!looksLikeName || isPartOfName(w.low, next.low)) continue;
    if (/^\s+(hostels?|boys|girls|house|residence|university|college|campus)\b/i.test(text.slice(next.end))) continue;
    const phrase = `${w.raw} ${next.raw}`;
    const close = names.filter((n) => { const t = words(n).map((x) => x.low); return t.includes(w.low) || t.includes(next.low); }).slice(0, 4);
    found.push({ phrase, close });
  }
  // "change city of Bilal Raza": a capitalised full name after of/for/named that matches nobody at all.
  for (const m of text.matchAll(/\b(?:of|for|named|called|resident|student|guardian)\s+([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b/g)) {
    const a = m[1].toLowerCase(), b = m[2].toLowerCase();
    if (known.has(a) || known.has(b) || NOT_A_NAME.has(b)) continue;
    // A hostel or place name ("Green Valley Hostel"), not a person.
    if (/^\s+(hostels?|boys|girls|house|residence|university|college|campus)\b/i.test(text.slice(m.index + m[0].length))) continue;
    found.push({ phrase: `${m[1]} ${m[2]}`, close: [] });
  }
  return found;
}

function notFoundReply(found, language) {
  const f = found[0];
  if (language === "ur") {
    return `آپ کے ریکارڈ میں "${f.phrase}" نام کا کوئی شخص نہیں ملا۔` + (f.close.length ? ` کیا آپ کا مطلب ${f.close.join("، ")} ہے؟` : "");
  }
  return `I couldn't find anyone named "${f.phrase}" in your records, so I haven't prepared any change.` +
    (f.close.length ? ` Did you mean ${f.close.length === 1 ? f.close[0] : f.close.slice(0, -1).join(", ") + " or " + f.close.at(-1)}?` : "");
}

module.exports = { peopleFor, unknownNames, notFoundReply };
