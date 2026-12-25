# StayBuddy

**Find, book and live in a student hostel, all in one app.**

StayBuddy connects four groups of people around the same hostel: students, their parents or guardians, wardens and hostel owners. Students find a hostel, book a bed, pay rent, check in at the gate and ask an AI assistant for help. Parents can see that their child is safe. Wardens and owners run the hostel from the same app.

| | |
|---|---|
| **Web app** | https://staybuddy-app.netlify.app |
| **API** | https://api-production-5169c6b3.up.railway.app/api/health |
| **Platforms** | Web and Android. The code also has an iOS project, which has not been built or tested yet. |
| **Status** | Final Year Project, FAST-NUCES Islamabad. Getting ready for a trial with hostels in Islamabad. |

## Contents

- [What each person can do](#what-each-person-can-do)
- [How it is built](#how-it-is-built)
- [Run it on your computer](#run-it-on-your-computer)
- [Settings](#settings)
- [Deploy it](#deploy-it)
- [Before giving it to a hostel](#before-giving-it-to-a-hostel)
- [Testing](#testing)
- [Known limits](#known-limits)
- [Team](#team)

## What each person can do

**Students**
- Search by university, distance, map or voice, with filters for budget, room type and amenities. Only hostels for the student's gender are shown.
- Get AI recommendations with a match percentage, and compare two or three hostels side by side.
- Book with guardian details and CNIC pictures. Once the owner approves, choose a room and bed.
- Upload rent receipts, ask for a room change or leave, and see penalties.
- Scan the gate QR code to go IN or OUT, and send an SOS with location to the warden and guardians.
- File complaints, with photos or anonymously, and follow them until they are solved.

**Parents and guardians**
- See each child's room, IN/OUT status, attendance, rent and announcements.
- Follow live location when the child shares it, and get SOS alerts.
- Chat with the warden and ask for a meeting.

**Wardens**
- See residents, free beds, attendance and open complaints on one dashboard.
- Handle complaints with an AI suggestion for category, priority and next step.
- Print the gate QR code, set the curfew, correct attendance, check rent receipts and approve room changes and leave.
- Post announcements, and manage the mess timetable, cleaning and transport.

**Hostel owners**
- Register a hostel with its location, rooms, beds, photos and rules.
- Approve or reject bookings, add wardens and record cash rent.
- See reports on occupancy, revenue, fees and complaints, and export them as PDF or CSV.

**AI assistant (everyone)**
- Understands English, Urdu and Roman Urdu, and answers in English or Urdu.
- Uses only the records that the signed-in person is allowed to see, and only answers questions about StayBuddy.
- Can prepare an action, such as filing a complaint, but runs it only after the person confirms.

## How it is built

```
 Flutter app (web + Android)
        |  HTTPS / JSON
        v
 Node.js + Express API ----> Groq (AI assistant)
        |                \--> Gmail API or Brevo (emails)
        |                 \-> Firebase (phone notifications)
        v
 PostgreSQL + private folder for documents
```

| Part | Technology |
|---|---|
| App | Flutter, `flutter_map` with OpenStreetMap, `mobile_scanner`, `speech_to_text` |
| API | Node.js 22, Express 5, `pg` |
| Database | PostgreSQL 18, SQL migrations |
| AI assistant | Groq `openai/gpt-oss-20b`: one call works out what is being asked, a second writes the answer from the person's own records and a keyword search over help articles |
| Recommendations | Weighted mix of content matching (15 features, cosine similarity) and a signal from ratings and bookings, in `ai_recommend_routes.js` |
| Complaint suggestions | Naive Bayes for the category and the nearest example for priority, trained at start-up from a sample data set |
| Machine-learning study | Python notebooks in `STAYBUDDY-main/ml-notebooks` (SVD recommender, complaint classifier, roommate matcher). The deployed app does not need them. |
| Hosting | Railway (API and database), Netlify (web) |

```
lib/                        Flutter app
  screens/                  one folder or file per portal and screen
  services/                 recommendations, notifications
  api.dart, config.dart     API client and API address
web/                        web page, icons, privacy policy
android/                    Android project
STAYBUDDY-main/             API
  index.js                  server start and main routes
  *_routes.js               routes by feature
  rag_chat_routes.js        AI assistant (with chat_scope.js, groq_direct.js, assistant_agent.js)
  operational_job_worker.js scheduled jobs
  staybuddy_schema.sql      first database tables
  migrations/               later database changes, in order
  scripts/                  database setup, demo data, tools
```

## Run it on your computer

You need [Node.js 22](https://nodejs.org) or newer, [PostgreSQL 18](https://www.postgresql.org/download/) and [Flutter](https://docs.flutter.dev/get-started/install) with Dart 3.11 or newer.

**1. Get the code**

```bash
git clone https://github.com/eraj22/STAYBUDDY.git
cd STAYBUDDY/STAYBUDDY-main
npm install
```

**2. Add your settings**

Copy `.env.example` to `.env`. Fill in at least `DB_PASSWORD` and `AUTH_SECRET`. Add a free key from [console.groq.com](https://console.groq.com) as `GROQ_API_KEY` to use the AI assistant.

**3. Create the database**

```bash
psql -U postgres -c "CREATE DATABASE staybuddy"
npm run db:setup
npm run seed:demo
```

`db:setup` creates every table and refuses to touch a database that already has them. `seed:demo` adds sample hostels and accounts. It is optional. If Windows says `psql` is not found, set `PSQL_PATH` to `C:\Program Files\PostgreSQL\18\bin\psql.exe`.

**4. Start the API**

```bash
npm start
```

Open http://localhost:5000/api/health. It should say `healthy`.

**5. Start the app**, in a second terminal from the project's main folder:

```bash
flutter pub get
flutter run -d chrome
```

The demo accounts and their passwords are in `STAYBUDDY-main/scripts/seed_demo_data.js`. They are public, so **never run `seed:demo` on a live database**.

If email is not set up, a local server prints owner sign-up codes in its console.

## Settings

Every setting is explained in [`STAYBUDDY-main/.env.example`](STAYBUDDY-main/.env.example). These matter most on a live server:

| Setting | What it does |
|---|---|
| `DATABASE_URL` | Database address (or use the `DB_*` settings) |
| `AUTH_SECRET` | Signs logins. Use a long random value. Changing it signs everyone out. |
| `NODE_ENV=production` | Stops sign-up codes from being printed in the logs |
| `PRIVATE_DOCUMENTS_DIR` | Where CNIC pictures and receipts are kept. It must survive a redeploy. |
| `RUN_BACKGROUND_JOBS=true` | Runs monthly rent bills, overdue marking, rent reminders, curfew checks, complaint deadlines and booking expiry |
| `GROQ_API_KEY`, `AI_CHAT_MODE=direct` | AI assistant |
| `GMAIL_*` or `BREVO_API_KEY` | Sends sign-up codes, password resets and new logins |
| `FIREBASE_SERVICE_ACCOUNT_JSON` | Phone notifications when the app is closed |

Never commit `.env`, signing keys or `key.properties`.

## Deploy it

**API on Railway**

1. Create a project with a PostgreSQL database and a service for `STAYBUDDY-main` (it has a `Dockerfile`).
2. Add a volume mounted at `/data` and set `PRIVATE_DOCUMENTS_DIR=/data/private-documents`.
3. Add the settings above.
4. On your computer, run `npm run db:setup` once with `DATABASE_URL` set to the new database's public address.
5. From `STAYBUDDY-main`, run `railway up --service api`.

**Web on Netlify**

```bash
flutter build web --release --no-tree-shake-icons --dart-define=API_BASE_URL=https://YOUR-API-ADDRESS
echo "/*  /index.html  200" > build/web/_redirects
netlify deploy --prod --dir build/web
```

**Android**

```bash
flutter build apk --release --no-tree-shake-icons --dart-define=API_BASE_URL=https://YOUR-API-ADDRESS
```

To sign the app, create `android/key.properties` with `storeFile`, `storePassword`, `keyAlias` and `keyPassword`. Keep a backup of the keystore and its password: without them, phones will not accept your next version as an update.

## Before giving it to a hostel

- [ ] The newest API is deployed and `/api/health` says `healthy`.
- [ ] `RUN_BACKGROUND_JOBS=true` is set. Without it, monthly rent bills are not created.
- [ ] A new owner can sign up and receives the code by email.
- [ ] "Forgot password" sends an email.
- [ ] A notification reaches a phone while the app is closed (needs Firebase).
- [ ] Sample hostels are removed or paused, so students do not book a bed that does not exist.
- [ ] Database backups are turned on.
- [ ] The Groq plan is big enough. The free plan allows roughly 40 assistant answers a day for all users together.
- [ ] The hostel has read the privacy policy (`/privacy.html` on the web app) and agreed to the trial.

A good first trial is one hostel, one warden and five to ten students for a week. Follow one full journey: the owner registers the hostel, a student books, the owner approves, the student picks a bed, scans the gate code, uploads a receipt, files a complaint and sends a test SOS.

## Testing

Checked on 25 December 2026 on a fresh local database:

| Tests | Result |
|---|---|
| End-to-end API journeys (8 suites) | 104 of 105 passed. The other one needs a real email account. |
| Launch checks (privacy, photos, limits, scheduled jobs) | 18 of 18 passed |
| Backend unit tests | 10 of 10 passed |
| Flutter widget tests | 22 of 22 passed |

The test files are kept outside this repository. The AI assistant's accuracy has not been measured.

## Known limits

- Rent is recorded and checked in the app, but no money is taken inside it.
- Some buttons in the owner's Settings, Credentials and CCTV pages only show "will be connected later".
- If a warden looks after more than one hostel, the assistant only knows about the first one.
- Emergency and rent reminders are shown in the app. Sending them by email needs `NOTIFICATION_DELIVERY_MODE=smtp`; SMS is not supported.
- The complaint and recommendation models were studied on sample data, so their scores do not describe real hostels.

## Team

Eraj Zaman, Samiya Saleem and Zarnab Javed
Supervisor: Dr. Akhtar Jamil
Department of Computer Science, FAST-NUCES Islamabad, 2022–2026
