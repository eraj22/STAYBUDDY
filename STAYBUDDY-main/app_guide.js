"use strict";
// Round 19: verified "how do I ..." steps for every role, taken from the
// StayBuddy app's own menus and buttons. The assistant may quote these click
// paths (they are checked against the app), so how-to questions get real
// steps instead of "I can only help with StayBuddy".

const COMMON = [
  "Sign in: open StayBuddy, tap Get started, choose your role (Resident, Owner, Warden or Guardian), then enter your login email/ID and password and tap Sign in.",
  "Forgot your password: tap \"Forgot password?\" on your role's login screen to get a reset link by email. Guardians, wardens and residents can also ask the hostel owner to reset it: the owner creates a new temporary password in Login Credentials.",
  "New hostel owners tap \"New Owner? Register Here\" on the owner login screen to create an account and then register their hostel. Resident, warden and guardian logins are created by the hostel owner (or warden), who shares the login email and temporary password.",
  "Change language: tap the language button (Auto) at the top of the AI Assistant.",
  "AI Assistant: open it from the menu (AI Assistant) or the robot button on the dashboard. It can answer questions about your records and prepare actions; nothing changes until you tap the action button and Confirm.",
];

const GUIDE = {
  owner: [
    "Open the owner menu with the ☰ button at the top-left of the owner dashboard. Menu items: Dashboard, Hostel Profile, Residents & Guardians, Rooms & Beds, Residents, Hostel Rent, Complaints, Manage Wardens, Login Credentials, Reports, AI Assistant, Log out. The bottom bar has Home, Residents, Rooms, Reports and Settings.",
    "Add a new room: menu → Rooms & Beds (or bottom bar → Rooms) → tap \"Add room\" → enter the Room Number, choose the Floor, choose the Room Type (Single Room, Double Sharing, Triple Sharing...), set the Number of Beds and the Monthly Rent (PKR), tick any Room Amenities (WiFi, Air Conditioning, Attached Bath...) and optional notes → tap Continue → Review room → Create Room. The beds are created automatically.",
    "Add a new floor: menu → Rooms & Beds → \"Add room\" → under Floor tap \"Add a new floor\" → type the floor name (for example 4th Floor or Basement) → Add floor. The new floor is saved when you create a room on it.",
    "Add a resident (student): menu → Residents (or bottom bar → Residents) → tap \"Add Resident\" → fill in Resident Information (full name, email, phone, CNIC, city, university) → Guardian Details (guardian name, relation, phone, email, CNIC; tap \"Add another guardian\" for more) → Room Assignment (choose an available room and bed) → Fee information (monthly hostel fee) → Review & Create → Create Resident. You can then generate the resident's login (Generate resident credentials).",
    "Add a guardian (parent) for an existing resident: menu → Residents & Guardians → tap the resident → \"Add a guardian\" → enter Full name, Relation with the resident, Phone, Email, CNIC and City → save. A guardian login is created for a new guardian; an existing guardian account is simply linked.",
    "Create a guardian's login: menu → Login Credentials → tap \"Generate Guardian Login\" (or open the resident in Residents → \"Generate invitation for guardian access\"). Copy the username and temporary password and share them with the guardian.",
    "Reset a guardian's or resident's password: menu → Login Credentials → find the person (search by name, email or username) → tap \"Reset password & copy credentials\". A new temporary password is created; share it with them. You can also open the resident in Residents → Reset Password. The assistant never shows existing passwords.",
    "Manage wardens: menu → Manage Wardens → tap the warden → Disable Warden (Enable Warden turns it back on). Add a warden with \"Add Warden\" → Create Warden Account. To reset a warden's password, ask the AI Assistant (it prepares the reset for you to confirm).",
    "Resolve / handle a complaint (owner): the hostel warden resolves complaints. As the owner: open the menu → Complaints to see each complaint, its status (Open, In progress, Resolved), the resident, room and the warden's resolution. To reply to the resident, ask this AI Assistant in chat, e.g. \"reply to complaint #12: we will fix it tomorrow\"; it prepares the reply and you tap Confirm. To get it fixed, message or call your warden (menu → Manage Wardens shows their contact).",
    "Rent: menu → Hostel Rent shows monthly rent, unpaid invoices and payment records. Record a cash payment or send a rent reminder from there, or ask the AI Assistant to prepare it.",
    "Hostel details, photos, rules and facilities: menu → Hostel Profile → Edit Hostel. Floors, rooms and beds are under Hostel Profile → Floors, Rooms & Beds.",
    "Pause or publish your hostel listing, attendance policy, mess timings, entry/exit timings, notifications and change your own password: bottom bar → Settings (Change Owner Password is under Access & Security).",
    "Reports and exports: bottom bar → Reports, or Residents → Export resident list (PDF or Excel .csv), Rooms & Beds → Export rooms PDF.",
  ],
  warden: [
    "Open the warden menu with the ☰ button. Menu items: Dashboard, Complaints, Emergencies, Leave requests, Empty beds, Attendance, Gate QR code, Announcements, Penalties, Rent, Room & Beds, Residents & Guardians, Chat, Cleaning Schedule, Meal Timetable, AI Complaint Analysis, AI Assistant. The dashboard also has Quick actions (Announce, Complaints, Attendance, Rent, Gate QR, Emergencies, Leave requests, Residents).",
    "Resolve a complaint: menu → Complaints → open the complaint → mark it In progress while working on it, add a reply, then tap Resolve and write what was done. The resident is notified.",
    "Post an announcement: Quick actions → Announce (or menu → Announcements) → write the title and message → post. Or ask the AI Assistant to post it for you.",
    "Add a resident: menu → Residents & Guardians → Create Resident Record → fill in the resident and guardian details → save.",
    "Add a guardian for a resident: menu → Residents & Guardians → tap the resident → \"Add a guardian\" → enter Full name, Relation, Phone, Email, CNIC and City → save.",
    "Approve or reject leave and room-change requests: menu → Leave requests (room/bed change requests are under Room & Beds); open the request and approve or reject it.",
    "Attendance: menu → Attendance shows gate entries and exits; Gate QR code shows the QR residents scan at the gate.",
    "Penalties: menu → Penalties → the + button adds a penalty for a resident; mark it paid when collected.",
    "Rent: menu → Rent to review payment receipts residents uploaded and record cash payments.",
    "Emergencies: menu → Emergencies → open the alert → Acknowledge, then Resolve when it is handled.",
  ],
  parent: [
    "Guardian dashboard tiles: Child Details, Rent, Attendance, Live Location, Chat, Hostel Notices, Emergency Alerts. The bottom bar has Home, Notifications and Profile. If you follow several residents, tap a name at the top to switch.",
    "Rent: dashboard → Rent shows each month's bill, what was paid and what is still due. Use the month bar to choose a month.",
    "Live location: dashboard → Live Location shows where your child is and the route travelled while they share their location. Only your child can start or stop sharing.",
    "Attendance: dashboard → Attendance shows when your child entered or left the hostel gate.",
    "Hostel announcements: dashboard → Hostel Notices.",
    "Message the warden or your child: dashboard → Chat. Or ask the AI Assistant to send the message for you.",
    "Emergency alerts: dashboard → Emergency Alerts shows any open alert from your child; it disappears once the hostel resolves it.",
    "Update your phone, email or CNIC: bottom bar → Profile. Your login password can be reset by the hostel owner, or with \"Forgot password?\" on the guardian login screen.",
    "Request a meeting with hostel staff: ask the AI Assistant (it prepares the request for you to confirm).",
  ],
  student: [
    "Resident portal: the dashboard shows My room, rent, attendance and Quick access (Messages, Gate attendance, Live location, Hostel rent and more). The robot button opens the AI Assistant.",
    "Submit a complaint: dashboard → Submit a complaint → describe the issue → submit. Track it under My Complaints.",
    "Pay rent: dashboard → Hostel rent shows your bills; pay outside the app and upload the receipt with \"Upload payment receipt\" so the warden can verify it.",
    "Request a room or bed change: dashboard → Request room / bed change → write the reason → send. To leave the hostel use \"Request to leave hostel\".",
    "Share your live location with your guardian: Quick access → Live location → start sharing (you can stop at any time).",
    "Send an emergency alert: tap EMERGENCY on the dashboard; your warden and guardian are alerted with your location.",
    "Guardians: Personal records → My guardians shows your linked guardians; you can add a guardian there.",
    "Edit your details: Personal records → Edit personal records → Save details.",
    "Find and book a hostel: Find hostels → open a hostel → choose your room & bed → send the booking request.",
  ],
};

// The user asked that hostel location changes are not explained by the assistant.
const LOCATION_CHANGE = /\b(change|edit|update|move|shift)\b[^.?!]{0,30}\b(hostel'?s? )?(location|address|map)\b/i;

const WORDS = (text) => new Set(String(text || "").toLowerCase().replace(/[^a-z ]/g, " ").split(/\s+/)
  .filter((w) => w.length > 2 && !["how", "the", "and", "for", "can", "you", "your", "what", "this", "that", "with", "app", "my", "do", "does", "new"].includes(w))
  .map((w) => w.replace(/(ies|es|s)$/, "")));

/** True when a message asks how to do something in the app. */
const isHowTo = (message) => /\b(how (?:do|can|should|would|to)|steps?|where (?:do|can) i|what(?:'s| is) the (?:way|process)|password|log ?in|sign ?(?:in|up)|register|menu|button|screen|reset|add (?:a|an|new)|create)\b/i.test(String(message || ""));

function guideFor(role, message = "") {
  // The steps that share the most words with the question (plus the menu overview).
  const all = [...(GUIDE[role] || []), ...COMMON];
  const words = WORDS(message);
  const ranked = all.slice(1).map((step) => ({ step, score: [...WORDS(step)].filter((w) => words.has(w)).length }))
    .filter((s) => s.score > 0).sort((a, b) => b.score - a.score).slice(0, 4).map((s) => s.step);
  const steps = [all[0], ...ranked];
  return { type: "app_guide", records: steps.map((step) => ({ step })),
    note: `Verified StayBuddy steps for a ${role || "guest"}. For any "how do I / how to" question about the app, answer with the matching steps as a short numbered list, using these exact menu and button names. These click paths are verified, so you may name these buttons and screens.` };
}

module.exports = { guideFor, isHowTo, LOCATION_CHANGE, GUIDE };
