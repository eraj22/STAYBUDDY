const crypto = require('node:crypto');
const PENALTY_RECEIPT_LIMIT = 5 * 1024 * 1024;
const PENALTY_RECEIPT_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
function validPenaltyBase64(value) { return typeof value === 'string' && value.length > 0 && value.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(value); }
function validPenaltyReceiptSignature(bytes, type) {
  if (type === 'application/pdf') return bytes.subarray(0, 5).toString('ascii') === '%PDF-';
  if (type === 'image/jpeg') return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  if (type === 'image/png') return bytes.length >= 8 && bytes.subarray(0, 8).equals(Buffer.from([0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a]));
  if (type === 'image/webp') return bytes.length >= 12 && bytes.subarray(0, 4).toString('ascii') === 'RIFF' && bytes.subarray(8, 12).toString('ascii') === 'WEBP';
  return false;
}

function registerWardenOperationsRoutes({ app, pool, requireAuth, requireRole, isValidInt, createNotification, documentStorage }) {
  // No seed records: a new hostel starts with genuine empty operational lists.
  const tablesReady = pool.query(`
    CREATE TABLE IF NOT EXISTS warden_penalties (
      id SERIAL PRIMARY KEY,
      hostel_id INTEGER NOT NULL REFERENCES hostels(id) ON DELETE CASCADE,
      student_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
      reason VARCHAR(240) NOT NULL,
      amount NUMERIC(12,2) NOT NULL CHECK (amount > 0),
      penalty_date DATE NOT NULL DEFAULT CURRENT_DATE,
      note TEXT,
      status VARCHAR(12) NOT NULL DEFAULT 'unpaid' CHECK (status IN ('unpaid','paid')),
      created_by_warden_id INTEGER NOT NULL REFERENCES users(id),
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      paid_at TIMESTAMPTZ,
      paid_by_warden_id INTEGER REFERENCES users(id)
    );
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS penalty_date DATE;
    UPDATE warden_penalties SET penalty_date=created_at::date WHERE penalty_date IS NULL;
    ALTER TABLE warden_penalties ALTER COLUMN penalty_date SET DEFAULT CURRENT_DATE;
    ALTER TABLE warden_penalties ALTER COLUMN penalty_date SET NOT NULL;
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS payment_method VARCHAR(24);
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS payment_submitted_at TIMESTAMPTZ;
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS payment_paid_at TIMESTAMPTZ;
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS receipt_storage_provider VARCHAR(40);
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS receipt_storage_key TEXT;
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS receipt_checksum CHAR(64);
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS receipt_filename VARCHAR(255);
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS receipt_content_type VARCHAR(120);
    ALTER TABLE warden_penalties ADD COLUMN IF NOT EXISTS receipt_byte_size BIGINT;
    ALTER TABLE warden_penalties ALTER COLUMN status TYPE VARCHAR(24);
    ALTER TABLE warden_penalties DROP CONSTRAINT IF EXISTS warden_penalties_status_check;
    ALTER TABLE warden_penalties ADD CONSTRAINT warden_penalties_status_check CHECK (status IN ('unpaid','payment_submitted','paid'));
    CREATE TABLE IF NOT EXISTS cleaning_schedules (
      id SERIAL PRIMARY KEY,
      hostel_id INTEGER NOT NULL REFERENCES hostels(id) ON DELETE CASCADE,
      area VARCHAR(300) NOT NULL,
      scheduled_date DATE NOT NULL,
      shift VARCHAR(80) NOT NULL,
      status VARCHAR(12) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','completed')),
      created_by_warden_id INTEGER NOT NULL REFERENCES users(id),
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      completed_at TIMESTAMPTZ,
      completed_by_warden_id INTEGER REFERENCES users(id)
    );
    ALTER TABLE cleaning_schedules ADD COLUMN IF NOT EXISTS floor_label VARCHAR(80);
    ALTER TABLE cleaning_schedules ADD COLUMN IF NOT EXISTS location_type VARCHAR(20) NOT NULL DEFAULT 'area';
    ALTER TABLE cleaning_schedules ADD COLUMN IF NOT EXISTS completed_at TIMESTAMPTZ;
    ALTER TABLE cleaning_schedules ADD COLUMN IF NOT EXISTS completed_by_warden_id INTEGER REFERENCES users(id);
    -- One-time removal of the two temporary cleaning records created during testing.
    DELETE FROM cleaning_schedules
    WHERE scheduled_date = DATE '2026-11-21'
      AND (
        (area = 'Bathroom' AND shift = '11:00 AM')
        OR (area = 'Floor 1 · Room 1' AND shift = '10:00 AM')
      );
  `);
  const hostelFor = (userId) => pool.query('SELECT hostel_id FROM warden_assignments WHERE warden_user_id=$1 LIMIT 1', [userId]);
  const pakistanToday = () => {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: 'Asia/Karachi',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).formatToParts(new Date());
    const value = Object.fromEntries(parts.map((part) => [part.type, part.value]));
    return `${value.year}-${value.month}-${value.day}`;
  };
  const isIsoDate = (value) => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
    const parsed = new Date(`${value}T00:00:00.000Z`);
    return !Number.isNaN(parsed.getTime()) && parsed.toISOString().slice(0, 10) === value;
  };

  const mealPlan = (messInfo) => {
    const info = messInfo && typeof messInfo === 'object' ? messInfo : {};
    const count = Math.max(0, Math.min(3, Number(info.meals_per_day || 0)));
    const all = [{key:'breakfast',label:'Breakfast'}, {key:'lunch',label:'Lunch'}, {key:'dinner',label:'Dinner'}];
    // Two stored formats exist: {meals_per_day, meal_type} from owner registration
    // and {meals: ['breakfast','dinner'], available} from older listings.
    if (Array.isArray(info.meals) && info.available !== false) {
      const listed = all.filter((meal) => info.meals.map((m) => String(m).toLowerCase()).includes(meal.key));
      if (listed.length) {
        const timings = Array.isArray(info.meal_timings) ? info.meal_timings : [];
        return listed.map((meal, index) => ({ ...meal, timing: String(timings[index] || '').trim() }));
      }
    }
    const type = String(info.meal_type || '').toLowerCase();
    const named = all.filter((meal) => type.includes(meal.key));
    const meals = named.length === count && count > 0 ? named : count === 2 ? [all[0], all[2]] : all.slice(0, count || (info.mess_included ? 3 : 0));
    const timings = Array.isArray(info.meal_timings) ? info.meal_timings : [];
    return meals.map((meal, index) => ({ ...meal, timing: String(timings[index] || '').trim() }));
  };

  app.get('/api/warden/meal-timetable', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const hostel = await hostelFor(req.user.id); if (!hostel.rowCount) return res.status(404).json({ error: 'Assigned hostel not found' });
      const settings = await pool.query('SELECT mess_info FROM hostels WHERE id=$1', [hostel.rows[0].hostel_id]);
      const menu = await pool.query('SELECT day_of_week,meal_key,menu_text,updated_at FROM hostel_meal_menus WHERE hostel_id=$1 ORDER BY day_of_week,meal_key', [hostel.rows[0].hostel_id]);
      const meals = mealPlan(settings.rows[0]?.mess_info);
      res.json({ meals, menu: menu.rows, mess_available: meals.length > 0 });
    } catch (_) { res.status(500).json({ error: 'Failed to fetch meal timetable' }); }
  });

  app.put('/api/warden/meal-timetable', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const day = Number(req.body?.day_of_week), key = String(req.body?.meal_key || ''), text = String(req.body?.menu_text || '').trim();
      if (!Number.isInteger(day) || day < 1 || day > 7 || !['breakfast','lunch','dinner'].includes(key) || text.length < 2 || text.length > 500) return res.status(400).json({ error: 'Enter a valid day, meal and menu text (2–500 characters)' });
      const hostel = await hostelFor(req.user.id); if (!hostel.rowCount) return res.status(404).json({ error: 'Assigned hostel not found' });
      const settings = await pool.query('SELECT mess_info FROM hostels WHERE id=$1', [hostel.rows[0].hostel_id]);
      if (!mealPlan(settings.rows[0]?.mess_info).some((meal) => meal.key === key)) return res.status(409).json({ error: 'This meal is not offered by this hostel' });
      const saved = await pool.query(`INSERT INTO hostel_meal_menus(hostel_id,day_of_week,meal_key,menu_text,updated_by_warden_id) VALUES($1,$2,$3,$4,$5) ON CONFLICT(hostel_id,day_of_week,meal_key) DO UPDATE SET menu_text=EXCLUDED.menu_text,updated_by_warden_id=EXCLUDED.updated_by_warden_id,updated_at=NOW() RETURNING *`, [hostel.rows[0].hostel_id,day,key,text,req.user.id]);
      res.json({ menu: saved.rows[0] });
    } catch (_) { res.status(500).json({ error: 'Failed to save meal menu' }); }
  });

  app.get('/api/warden/penalties', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const result = await pool.query(`SELECT p.*,u.name AS student_name,a.floor_label,a.room_number,a.bed_number
        FROM warden_penalties p JOIN users u ON u.id=p.student_user_id
        JOIN warden_assignments wa ON wa.hostel_id=p.hostel_id AND wa.warden_user_id=$1
        LEFT JOIN LATERAL(SELECT COALESCE(r.floor_label,'Ground Floor') floor_label,r.room_number,b.bed_number FROM bookings b LEFT JOIN rooms r ON r.id=b.room_id WHERE b.hostel_id=p.hostel_id AND b.user_id=p.student_user_id ORDER BY b.updated_at DESC,b.id DESC LIMIT 1)a ON true
        ORDER BY p.created_at DESC,p.id DESC`, [req.user.id]);
      res.json(result.rows.map(({ receipt_storage_key, receipt_storage_provider, receipt_checksum, ...row }) => row));
    } catch (_) { res.status(500).json({ error: 'Failed to fetch penalties' }); }
  });

  app.get('/api/student/penalties', requireAuth, requireRole('student'), async (req, res) => {
    try {
      await tablesReady;
      const result = await pool.query(`
        SELECT p.id,p.hostel_id,h.name AS hostel_name,p.reason,p.amount,p.penalty_date,
               p.note,p.status,p.created_at,p.paid_at,p.payment_paid_at,p.payment_method,p.payment_submitted_at,
               p.receipt_filename,p.receipt_content_type,p.receipt_byte_size,
               COALESCE(destinations.items,'[]'::json) AS payment_destinations,
               assigned.name AS assigned_by_name,paid_by.name AS paid_by_name
          FROM warden_penalties p
          JOIN hostels h ON h.id=p.hostel_id
          LEFT JOIN users assigned ON assigned.id=p.created_by_warden_id
          LEFT JOIN users paid_by ON paid_by.id=p.paid_by_warden_id
          LEFT JOIN LATERAL (
            SELECT json_agg(json_build_object('id',d.id,'account_holder_name',d.account_holder_name,
              'institution_name',d.institution_name,'account_reference',d.account_reference,'instructions',d.instructions)
              ORDER BY d.approved_at DESC,d.id DESC) AS items
              FROM hostel_payment_destinations d WHERE d.hostel_id=p.hostel_id AND d.status='approved'
          ) destinations ON true
         WHERE p.student_user_id=$1
         ORDER BY p.penalty_date DESC,p.created_at DESC,p.id DESC`,
        [req.user.id],
      );
      res.set('Cache-Control', 'no-store');
      res.json({ penalties: result.rows });
    } catch (_) { res.status(500).json({ error: 'Failed to fetch your penalties' }); }
  });

  app.post('/api/warden/penalties', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const studentId = Number(req.body?.student_id), reason = String(req.body?.reason || '').trim(), amount = Number(req.body?.amount), note = String(req.body?.note || '').trim() || null;
      const penaltyDate = String(req.body?.penalty_date || '').trim();
      const today = new Date().toISOString().slice(0, 10);
      const parsedDate = new Date(`${penaltyDate}T00:00:00.000Z`);
      const validDate = /^\d{4}-\d{2}-\d{2}$/.test(penaltyDate) &&
        !Number.isNaN(parsedDate.getTime()) &&
        parsedDate.toISOString().slice(0, 10) === penaltyDate;
      const validReason = /^[A-Za-z][A-Za-z ,.'()&/-]{2,239}$/.test(reason);
      if (!isValidInt(studentId) || !validReason || !Number.isFinite(amount) || amount <= 0 || amount > 1000000 || !validDate || penaltyDate > today) return res.status(400).json({ error: 'Select a registered resident and provide a valid reason, amount, and date' });
      const hostel = await hostelFor(req.user.id);
      if (!hostel.rowCount) return res.status(404).json({ error: 'Assigned hostel not found' });
      const resident = await pool.query("SELECT 1 FROM bookings WHERE hostel_id=$1 AND user_id=$2 AND status='confirmed'", [hostel.rows[0].hostel_id, studentId]);
      if (!resident.rowCount) return res.status(409).json({ error: 'Resident is not a confirmed resident' });
      const result = await pool.query('INSERT INTO warden_penalties(hostel_id,student_user_id,reason,amount,penalty_date,note,created_by_warden_id) VALUES($1,$2,$3,$4,$5::date,$6,$7) RETURNING *', [hostel.rows[0].hostel_id, studentId, reason, amount, penaltyDate, note, req.user.id]);
      const penalty = result.rows[0];
      const parents = await pool.query(
        `SELECT psl.parent_user_id, u.name AS parent_name
           FROM parent_student_links psl
           JOIN users u ON u.id=psl.parent_user_id
          WHERE psl.student_user_id=$1 AND psl.status='active'`,
        [studentId],
      );
      const student = await pool.query('SELECT name FROM users WHERE id=$1', [studentId]);
      const studentName = student.rows[0]?.name || 'your child';
      const amountLabel = new Intl.NumberFormat('en-PK', {
        maximumFractionDigits: 2,
      }).format(amount);
      for (const parent of parents.rows) {
        await createNotification(
          pool,
          parent.parent_user_id,
          'penalty_assigned',
          `Penalty assigned to ${studentName}`,
          `A penalty of PKR ${amountLabel} was assigned on ${penaltyDate}. Reason: ${reason}.`,
          {
            penalty_id: penalty.id,
            student_id: studentId,
            hostel_id: hostel.rows[0].hostel_id,
            amount: penalty.amount,
            currency: 'PKR',
            reason,
            penalty_date: penalty.penalty_date,
          },
          'communication_updates',
        );
      }
      await createNotification(pool, studentId, 'penalty_assigned', 'Penalty assigned',
        `A penalty of PKR ${amountLabel} was added on ${penaltyDate}. Reason: ${reason}. Open My Penalties to pay or submit proof.`,
        { penalty_id: penalty.id, hostel_id: hostel.rows[0].hostel_id, amount: penalty.amount, currency: 'PKR' }, 'fee_reminders');
      res.status(201).json({ penalty, parent_notifications: parents.rowCount });
    } catch (_) { res.status(500).json({ error: 'Failed to add penalty' }); }
  });

  app.post('/api/student/penalties/:id/payment', requireAuth, requireRole('student'), async (req, res) => {
    let key = null;
    let persisted = false;
    try {
      await tablesReady;
      const id = Number(req.params.id), method = String(req.body?.method || '').toLowerCase();
      if (!isValidInt(id) || !['cash','online'].includes(method)) return res.status(400).json({ error: 'Choose a valid penalty payment method' });
      const penalty = await pool.query("SELECT * FROM warden_penalties WHERE id=$1 AND student_user_id=$2 AND status='unpaid'", [id, req.user.id]);
      if (!penalty.rowCount) return res.status(404).json({ error: 'Unpaid penalty not found' });
      const row = penalty.rows[0];
      let provider = null, storageKey = null, checksum = null, filename = null, contentType = null, byteSize = null, paidAt = null;
      if (method === 'online') {
        const type = req.body?.content_type, base64 = req.body?.content_base64;
        filename = String(req.body?.filename || '');
        if (!filename || filename.length > 255 || !PENALTY_RECEIPT_TYPES.has(type) || !validPenaltyBase64(base64)) return res.status(400).json({ error: 'Upload a JPEG, PNG, or WebP payment evidence image' });
        const bytes = Buffer.from(base64, 'base64');
        if (!bytes.length || bytes.length > PENALTY_RECEIPT_LIMIT) return res.status(413).json({ error: 'Receipt must be 5 MiB or smaller' });
        if (!validPenaltyReceiptSignature(bytes, type)) return res.status(400).json({ error: 'Receipt content does not match its file type' });
        storageKey = documentStorage.createKey('penalty_receipt', id);
        key = storageKey;
        checksum = crypto.createHash('sha256').update(bytes).digest('hex');
        provider = documentStorage.provider; contentType = type; byteSize = bytes.length;
        await documentStorage.save(storageKey, bytes);
      }
      const result = await pool.query(`UPDATE warden_penalties SET status='payment_submitted',payment_method=NULL,payment_submitted_at=NOW(),payment_paid_at=NULL,
          receipt_storage_provider=$2,receipt_storage_key=$3,receipt_checksum=$4,receipt_filename=$5,receipt_content_type=$6,receipt_byte_size=$7
        WHERE id=$1 AND student_user_id=$8 AND status='unpaid' RETURNING id,status,payment_method,payment_paid_at,payment_submitted_at,receipt_filename`,
        [id, provider, storageKey, checksum, filename, contentType, byteSize, req.user.id]);
      if (!result.rowCount) { if (storageKey) await documentStorage.remove(storageKey); return res.status(409).json({ error: 'This penalty already has a payment awaiting review' }); }
      persisted = true;
      const wardens = await pool.query('SELECT warden_user_id FROM warden_assignments WHERE hostel_id=$1', [row.hostel_id]);
      for (const warden of wardens.rows) await createNotification(pool, warden.warden_user_id, 'penalty_payment_submitted', 'Penalty payment needs review', `A resident submitted a ${method} payment for penalty #${id}.`, { penalty_id: id, student_id: req.user.id, payment_method: method }, 'fee_reminders');
      res.status(201).json({ penalty: result.rows[0] });
    } catch (error) {
      if (key && !persisted) await documentStorage.remove(key).catch(() => {});
      res.status(500).json({ error: 'Failed to submit penalty payment' });
    }
  });

  app.get('/api/warden/penalties/:id/receipt', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const id = Number(req.params.id);
      if (!isValidInt(id)) return res.status(400).json({ error: 'Invalid penalty' });
      const result = await pool.query(`SELECT p.receipt_storage_key,p.receipt_content_type,p.receipt_filename
        FROM warden_penalties p JOIN warden_assignments wa ON wa.hostel_id=p.hostel_id AND wa.warden_user_id=$2
        WHERE p.id=$1 AND p.status IN ('payment_submitted','paid') AND p.receipt_storage_key IS NOT NULL`, [id, req.user.id]);
      if (!result.rowCount || !await documentStorage.exists(result.rows[0].receipt_storage_key)) return res.status(404).json({ error: 'Payment receipt not found' });
      const receipt = result.rows[0];
      res.type(receipt.receipt_content_type);
      res.attachment(String(receipt.receipt_filename || 'penalty-receipt').replace(/[\\/\r\n\"]/g, '_'));
      documentStorage.createReadStream(receipt.receipt_storage_key).on('error', () => res.destroy()).pipe(res);
    } catch (_) { res.status(500).json({ error: 'Failed to download penalty receipt' }); }
  });

  app.patch('/api/warden/penalties/:id/paid', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const id = Number(req.params.id); if (!isValidInt(id)) return res.status(400).json({ error: 'Invalid penalty' });
      const method = req.body?.payment_method == null ? null : String(req.body.payment_method);
      if (method != null && !['Cash','Online'].includes(method)) return res.status(400).json({ error: 'Payment method must be Cash or Online' });
      const paidAt = req.body?.paid_at == null ? new Date() : new Date(req.body.paid_at);
      if (Number.isNaN(paidAt.getTime())) return res.status(400).json({ error: 'A valid payment date is required' });
      const result = await pool.query(`UPDATE warden_penalties p SET status='paid',paid_at=NOW(),paid_by_warden_id=$2,payment_method=COALESCE($3,payment_method,'Cash'),payment_paid_at=$4
        WHERE p.id=$1 AND p.status IN ('unpaid','payment_submitted') AND EXISTS(SELECT 1 FROM warden_assignments wa WHERE wa.hostel_id=p.hostel_id AND wa.warden_user_id=$2) RETURNING *`, [id, req.user.id, method, paidAt.toISOString()]);
      if (!result.rowCount) return res.status(404).json({ error: 'Penalty not found' });
      await createNotification(pool, result.rows[0].student_user_id, 'penalty_paid', 'Penalty marked as paid',
        `Your penalty #${id} has been marked as paid.`, { penalty_id: id }, 'fee_reminders');
      res.json({ penalty: result.rows[0] });
    } catch (_) { res.status(500).json({ error: 'Failed to mark penalty paid' }); }
  });

  app.get('/api/warden/cleaning-schedule', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const result = await pool.query(`SELECT c.* FROM cleaning_schedules c JOIN warden_assignments wa ON wa.hostel_id=c.hostel_id WHERE wa.warden_user_id=$1 AND c.scheduled_date=$2::date ORDER BY c.id DESC`, [req.user.id, pakistanToday()]);
      res.json(result.rows);
    } catch (_) { res.status(500).json({ error: 'Failed to fetch cleaning schedule' }); }
  });

  app.get('/api/warden/cleaning-areas', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      const hostel = await hostelFor(req.user.id);
      if (!hostel.rowCount) return res.status(404).json({ error: 'Assigned hostel not found' });
      const result = await pool.query('SELECT facilities,mess_info FROM hostels WHERE id=$1', [hostel.rows[0].hostel_id]);
      const facilities = Array.isArray(result.rows[0]?.facilities) ? result.rows[0].facilities : [];
      // Facilities can contain equipment (CCTV, Wi-Fi, generator, water
      // filter). They are not cleaning locations. Present only real shared
      // spaces, plus the universally cleanable common areas.
      const areas = ['Corridor', 'Bathroom', 'Staircase', 'Reception'];
      for (const facility of facilities.map((item) => String(item || '').trim().toLowerCase())) {
        if (facility.includes('study')) areas.push('Study Room');
        else if (facility.includes('prayer') || facility.includes('namaz')) areas.push('Prayer Room');
        else if (facility.includes('kitchen')) areas.push('Kitchen');
        else if (facility.includes('mess') || facility.includes('dining')) areas.push('Dining / Mess Area');
        else if (facility.includes('laundry')) areas.push('Laundry');
        else if (facility.includes('common') || facility.includes('tv lounge')) areas.push('Common Room');
        else if (facility.includes('reception')) areas.push('Reception');
      }
      const mess = result.rows[0]?.mess_info || {};
      if (mess.mess_included === true) areas.push('Kitchen', 'Dining / Mess Area');
      res.json({ areas: [...new Set(areas)].sort() });
    } catch (_) { res.status(500).json({ error: 'Failed to fetch cleaning areas' }); }
  });

  app.post('/api/warden/cleaning-schedule', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const area = String(req.body?.area || '').trim(), floor = String(req.body?.floor_label || '').trim(), type = String(req.body?.location_type || 'area').trim(), shift = String(req.body?.shift || '').trim();
      if (!area || area.length > 300 || !floor || floor.length > 80 || !['area','room'].includes(type) || !shift || shift.length > 80) return res.status(400).json({ error: 'Floor, location, and time are required' });
      const hostel = await hostelFor(req.user.id);
      if (!hostel.rowCount) return res.status(404).json({ error: 'Assigned hostel not found' });
      const result = await pool.query("INSERT INTO cleaning_schedules(hostel_id,area,floor_label,location_type,scheduled_date,shift,created_by_warden_id) VALUES($1,$2,$3,$4,$5::date,$6,$7) RETURNING *", [hostel.rows[0].hostel_id, area, floor, type, pakistanToday(), shift, req.user.id]);
      // Cleaning announcement: every student living in this hostel is told.
      try {
        const residents = await pool.query("SELECT DISTINCT user_id FROM bookings WHERE hostel_id=$1 AND status IN ('confirmed','checked_in')", [hostel.rows[0].hostel_id]);
        const where = type === 'room' ? `Room ${area}` : area;
        for (const r of residents.rows) {
          await createNotification(pool, r.user_id, 'cleaning_announcement', 'Cleaning today',
            `Cleaning is scheduled today for ${where} (${floor}) — ${shift}.`, { cleaning_id: result.rows[0].id }, 'announcements');
        }
      } catch (error) { console.error('Cleaning announcement failed:', error.message); }
      res.status(201).json({ schedule: result.rows[0] });
    } catch (_) { res.status(500).json({ error: 'Failed to create cleaning schedule' }); }
  });

  app.patch('/api/warden/cleaning-schedule/:id', requireAuth, requireRole('warden'), async (req, res) => {
    try {
      await tablesReady;
      const id = Number(req.params.id), status = String(req.body?.status || '');
      if (!isValidInt(id) || !['pending', 'completed'].includes(status)) return res.status(400).json({ error: 'Valid schedule and status are required' });
      const result = await pool.query(`UPDATE cleaning_schedules c SET status=$2 WHERE c.id=$1 AND EXISTS(SELECT 1 FROM warden_assignments wa WHERE wa.hostel_id=c.hostel_id AND wa.warden_user_id=$3) RETURNING *`, [id, status, req.user.id]);
      if (!result.rowCount) return res.status(404).json({ error: 'Cleaning schedule not found' });
      res.json({ schedule: result.rows[0] });
    } catch (error) { console.error('Cleaning status update failed:', error.message); res.status(500).json({ error: 'Failed to update cleaning schedule' }); }
  });
}

module.exports = { registerWardenOperationsRoutes };
