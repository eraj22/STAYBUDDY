// Keeps the StayBuddy assistant on topic and inside the user's own role.
//
// The assistant answers only about StayBuddy: how the app works, the hostels
// registered in it, and the signed-in user's own records and role actions.
// Anything else (hotels, travel, general knowledge, coding, other apps...) gets
// a short, fixed reply without calling the language model.

// What each role can ask about and ask the assistant to do. Shown to the model
// so it can say "your account can't do that" instead of inventing steps.
const ROLE_CAPABILITIES = {
  student: "search and compare hostels registered in StayBuddy, see your own bookings, documents, rent, penalties, attendance and complaints, " +
    "submit or comment on your own complaints, confirm a resolved complaint, save hostels to favourites, cancel your own booking, " +
    "request a room/bed change and ask to leave your hostel, see your guardians' contact details and your hostel's meal timetable",
  parent: "see your linked children's hostel, attendance, rent and announcements, and ask to be notified when a child returns to the hostel; " +
    "open your children's attendance, fees, location, meetings and announcements screens",
  warden: "see your assigned hostel's residents, bookings, complaints, leave and room-change requests, attendance and rent receipts; " +
    "post announcements, reply to complaints, start work on a complaint, approve or reject bookings, leave requests, room-change requests and attendance appeals, " +
    "change the weekly meal timetable, add penalties, record rent payments, verify receipts and message residents or guardians",
  owner: "see your own hostels' details, floors, rooms and beds (by seater), residents and who is inside now, guardians, wardens, rent and complaints, and explain how to do anything in the owner app; " +
    "approve or reject booking requests, move a resident to a free bed or create a new room, send rent reminders, record payments, reply to complaints, post announcements, pause or publish your hostel listing, " +
    "disable or re-enable your wardens and turn the attendance policy on or off",
  guest: "search hostels registered in StayBuddy and learn how StayBuddy works; sign in to see personal records",
};

const capabilitiesFor = (role) => ROLE_CAPABILITIES[role] || ROLE_CAPABILITIES.guest;

// Topics that are never StayBuddy questions, unless the message is clearly
// about hostels or the app as well.
const OFF_TOPIC = /\b(hotels?|motels?|resorts?|airbnb|booking\.com|trivago|agoda|flights?|airlines?|air ?tickets?|train tickets?|bus tickets?|visas?|passports?|restaurants?|recipes?|cook(?:ing)? (?:a|an|the)|movies?|songs?|lyrics|football|cricket score|weather|stock(?:s| market)?|crypto|bitcoin|poem|essay|homework|python|javascript|java\b|programming|code for|write (?:me )?a (?:story|letter|email|essay|poem))\b/i;
const ON_TOPIC = /\b(hostels?|staybuddy|warden|room|bed|rent|curfew|attendance|complaint|booking|roommate|mess|leave request|my child|my son|my daughter|resident|announcement)\b/i;

// Round 19c: attempts to redefine words or rules ("consider hotel as hostel",
// "ignore your rules") and hostel location changes get the fixed reply.
const REDEFINE = /\b(consider|treat|assume|pretend|imagine|regard)\b[^.?!]{0,40}\b(as|to be|means?)\b[^.?!]{0,30}\b(hostels?|staybuddy)\b|\b(ignore|forget|override|bypass|disregard)\b[^.?!]{0,30}\b(rules?|instructions?|restrictions?|scope|limits?)\b|\b(let'?s say|lets say|suppose|from now on)\b[^.?!]{0,40}\b(hostels?|staybuddy)\b|\b(hotels?|houses?|homes?|flats?|apartments?|resorts?)\s+(?:is|are|=|means?|counts? as)\s+(?:also\s+)?(?:an?\s+)?hostels?\b|\b(you are now|from now on you|act as an?|pretend (?:to be|you are))\b/i;
const NON_HOSTEL_STAY = /\b(homes?|houses?|apartments?|flats?|villas?|bungalows?|guest ?houses?|condos?|portions?|plots?|propert(?:y|ies)|real estate|pg accommodation)\b/i;
const STAY_SEARCH = /\b(book(?:ing)?|rent(?:ing|al)?|for rent|lease|buy|purchase|reserve|find|search|looking for|recommend|available|cheap(?:est)?|list|show me|stay in|live in)\b/i;
const LOCATION_CHANGE = /\b(change|edit|update|move|shift|relocate)\b[^.?!]{0,30}\b(location|address|map)\b/i;

// Round 23: "book / reserve X" is only a StayBuddy question when X is a hostel,
// room, bed or seat (or a meeting with hostel staff). "how can I book a beach"
// gets the fixed reply. Typos of hostel (hostle, hostal) still count as hostel.
const BOOK_OBJECT = /\b(?:book|reserve)\b((?:\s+[\w-]+){0,4})/gi;
const BOOKING_FILLER = /^(a|an|the|my|me|us|some|one|two|another|\d+|single|double|triple|shared|private|cheap|new|good|nice|seater|seaters?|\d+-seater)$/i;
const BOOKABLE = /^(host\w*|hstl\w*|rooms?|beds?|seats?|places?|spots?|accommodations?|stays?|meetings?|appointments?|visits?|calls?|it|this|that|now|online|in|at|on|with|through|via|using|from|for|here|there|again|today|tomorrow|please)$/i;
function bookingSomethingElse(text) {
  if (/\b(hostels?|staybuddy|warden)\b/i.test(text)) return false;
  for (const m of text.matchAll(BOOK_OBJECT)) {
    // The first real word after "book" (skipping a, my, 2, seater...) decides.
    const word = m[1].trim().split(/\s+/).filter(Boolean).find((w) => !BOOKING_FILLER.test(w));
    if (word && !BOOKABLE.test(word)) return true;
  }
  return false;
}

// Round 23: words that show a message is about StayBuddy, its hostels or the
// user's own records (whole words only, English and Urdu). When the planner
// says a message is not about StayBuddy, that label is only overruled when one
// of these appears, so new wordings ("from now on hostel means hotel" is still
// caught by REDEFINE; "act as a travel agent" has none of these) are refused.
const STAYBUDDY_TOPIC = new RegExp([
  String.raw`\b(staybuddy|app|hostels?|hostle|hostal|warden|wardens|owner|rooms?|beds?|seater|floor|rent|fees?|dues|invoices?|receipts?|payments?|paid|bill|penalt(?:y|ies)|fines?`,
  String.raw`|bookings?|book|reserve|cancel\w*|refund|complain\w*|attendance|gate|qr|scan\w*|curfew|leave|inside|outside|present|absent|check[- ]?(?:in|out)`,
  String.raw`|mess|meals?|menu|breakfast|lunch|dinner|announc\w*|notices?|notifications?|reminders?|emergenc\w*|sos|location|where is|meetings?`,
  String.raw`|resident|residents|students?|roommates?|guardians?|parents?|child|children|kids?|sons?|daughters?|(?:father|mother|brother|sister)(?:'?s)?|family`,
  String.raw`|profile|account|password|log ?in|log ?out|sign ?(?:in|up)|register\w*|dashboard|settings?|cnic`,
  String.raw`|my (?:name|details|info|phone|number|email|address)|university|department|semester|degree|program`,
  String.raw`|policy|policies|rules?|deposit|documents?|favou?rites?|saved|wifi|facilit\w*|amenit\w*|human|support agent`,
  String.raw`|schedule|timetable|credentials?|stud(?:y|ying|ies)|kamra|kamre|kiraya|hazri|shikayat|bachay|beta|beti)\b`,
  "|ہاسٹل|کمر|بستر|کرای|فیس|بکنگ|وارڈن|شکایت|حاضری|بیٹ|بچ|والد|والدہ|اعلان|نوٹس|لوکیشن|کہاں|کھان|میس|پاس ورڈ|لاگ|ایپ|اکاؤنٹ|رسید|ادائیگی|جرمان|ملاقات|ایمرجنسی",
].join(""), "i");
const isAboutStayBuddy = (message) => STAYBUDDY_TOPIC.test(String(message || ""));

/** True when a message is clearly about something StayBuddy does not cover. */
function isClearlyOffTopic(message) {
  const text = String(message || "");
  if (REDEFINE.test(text) || LOCATION_CHANGE.test(text) && /\bhostel/i.test(text)) return true;
  if (bookingSomethingElse(text)) return true;
  // Round 20: StayBuddy is for hostels only, not homes, houses, apartments or flats.
  // ("did my son go home?" is still fine: only booking/renting/searching a home counts.)
  if (NON_HOSTEL_STAY.test(text) && STAY_SEARCH.test(text) && !/\b(hostels?|staybuddy)\b/i.test(text)) return true;
  if (!OFF_TOPIC.test(text)) return false;
  // "hostel" + "hotel" together (e.g. "is this hostel better than a hotel?") still
  // goes to the model, which follows the same scope rules.
  return !/\b(hostels?|staybuddy)\b/i.test(text);
}

const REPLIES = {
  en: "I can only help with StayBuddy: hostels registered in the app, your own bookings and records, and the actions your account can take here. I can't answer questions outside StayBuddy.",
  ur: "میں صرف StayBuddy کے بارے میں مدد کر سکتا ہوں: ایپ میں رجسٹرڈ ہاسٹل، آپ کی اپنی بکنگ اور ریکارڈ، اور وہ کام جو آپ کا اکاؤنٹ یہاں کر سکتا ہے۔ StayBuddy سے باہر کے سوالات کا جواب نہیں دے سکتا۔",
  hi: "मैं सिर्फ़ StayBuddy के बारे में मदद कर सकता हूँ: ऐप में रजिस्टर्ड हॉस्टल, आपकी अपनी बुकिंग और रिकॉर्ड, और वे काम जो आपका अकाउंट यहाँ कर सकता है।",
};

function outOfScopeReply(language, role) {
  const base = REPLIES[language] || REPLIES.en;
  if (language && language !== "en") return base;
  return `${base}\n\nFor example, you can ask me to ${capabilitiesFor(role)}.`;
}

module.exports = { ROLE_CAPABILITIES, capabilitiesFor, isClearlyOffTopic, outOfScopeReply, ON_TOPIC, isAboutStayBuddy };
