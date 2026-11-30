function invalid(message, status = 400) {
  return Object.assign(new Error(message), { status });
}

function normalizeRoomPlan(body) {
  const floors = Number(body.floors);
  if (!Number.isInteger(floors) || floors < 1 || floors > 100) throw invalid('Choose between 1 and 100 floors.');
  if (!Array.isArray(body.rooms) || !body.rooms.length || body.rooms.length > 500) throw invalid('Provide between 1 and 500 rooms.');
  const numbers = new Set();
  const ids = new Set();
  const rooms = body.rooms.map(raw => {
    const id = raw.id == null ? null : Number(raw.id);
    const number = String(raw.room_number || '').trim();
    const floor = String(raw.floor_label || '').trim();
    const capacity = Number(raw.capacity);
    const rent = Number(raw.monthly_rent);
    if (id !== null && (!Number.isInteger(id) || id < 1 || ids.has(id))) throw invalid('Each existing room must have a unique valid id.');
    if (id !== null) ids.add(id);
    if (!number || number.length > 20 || !floor || floor.length > 80) throw invalid('Enter a room number (up to 20 characters) and floor name (up to 80 characters).');
    if (numbers.has(number.toLowerCase())) throw invalid(`Room ${number} is repeated.`);
    numbers.add(number.toLowerCase());
    if (!Number.isInteger(capacity) || capacity < 1 || capacity > 1000) throw invalid('Each room needs between 1 and 1000 beds.');
    if (!Number.isInteger(rent) || rent < 0) throw invalid('Enter a valid monthly rent for every room.');
    const beds = Array.isArray(raw.beds) ? raw.beds.map(b => String(b || '').trim()) : [];
    if (beds.length !== capacity || beds.some(b => !b || b.length > 40) || new Set(beds.map(b => b.toLowerCase())).size !== beds.length) throw invalid(`Provide ${capacity} unique bed numbers for Room ${number}.`);
    const amenities = raw.amenities ?? [];
    if (!Array.isArray(amenities) || amenities.some(a => typeof a !== 'string' || a.trim().length > 100)) throw invalid('Room facilities must be names up to 100 characters.');
    return { id, number, floor, capacity, rent, beds, amenities: [...new Set(amenities.map(a => a.trim()).filter(Boolean))] };
  });
  if (new Set(rooms.map(r => r.floor.toLowerCase())).size > floors) throw invalid('The number of floors does not match the room plan.');
  return { floors, rooms };
}

function registerOwnerRoomPlanRoutes(app, { pool, requireAuth, requireRole }) {
  app.put('/api/owner/hostels/:id/room-plan', requireAuth, requireRole('owner'), async (req, res) => {
    let client;
    try {
      const hostelId = Number(req.params.id);
      if (!Number.isInteger(hostelId) || hostelId < 1) throw invalid('Invalid hostel id.');
      const plan = normalizeRoomPlan(req.body);
      client = await pool.connect();
      await client.query('BEGIN');
      const hostelResult = await client.query(`SELECT h.* FROM hostels h
        WHERE h.id=$1 AND EXISTS(SELECT 1 FROM hostel_owners ho WHERE ho.hostel_id=h.id AND ho.owner_user_id=$2)
        FOR UPDATE OF h`, [hostelId, req.user.id]);
      if (!hostelResult.rowCount) throw invalid('Hostel not found.', 404);
      const hostel = hostelResult.rows[0];
      const existing = (await client.query('SELECT * FROM rooms WHERE hostel_id=$1 ORDER BY id FOR UPDATE', [hostelId])).rows;
      const existingById = new Map(existing.map(r => [Number(r.id), r]));
      const suppliedIds = new Set(plan.rooms.filter(r => r.id != null).map(r => r.id));
      if (existing.some(r => !suppliedIds.has(Number(r.id)))) throw invalid('Existing rooms must remain in the plan. Manage removals separately to preserve resident records.', 409);
      if (plan.rooms.some(r => r.id != null && !existingById.has(r.id))) throw invalid('A room does not belong to this hostel.', 404);
      // Existing bed ids and occupied allocations are retained.
      for (const room of plan.rooms) {
        const old = room.id == null ? null : existingById.get(room.id);
        const held = old ? Number(old.capacity) - Number(old.available_capacity) : 0;
        if (room.capacity < held) throw invalid(`Room ${room.number} cannot have fewer beds than its occupied/reserved places.`, 409);
        let roomId = room.id;
        if (old) {
          const currentBeds = (await client.query('SELECT * FROM room_beds WHERE room_id=$1 FOR UPDATE', [room.id])).rows;
          const removed = currentBeds.filter(b => !room.beds.includes(b.bed_number));
          if (removed.some(b => b.status !== 'available') || (removed.length && held > 0)) throw invalid(`Keep existing bed numbers in occupied/reserved Room ${room.number}.`, 409);
          if (removed.length) await client.query('DELETE FROM room_beds WHERE room_id=$1 AND id=ANY($2::bigint[])', [room.id, removed.map(b => b.id)]);
          await client.query(`UPDATE rooms SET room_number=$2,floor_label=$3,capacity=$4,available_capacity=$5,
            room_type=$6,monthly_rent=$7,amenities=$8::jsonb WHERE id=$1`,
            [room.id, room.number, room.floor, room.capacity, room.capacity - held, `${room.capacity} Seater`, room.rent, JSON.stringify(room.amenities)]);
        } else {
          roomId = (await client.query(`INSERT INTO rooms(hostel_id,room_number,floor_label,capacity,available_capacity,room_type,monthly_rent,amenities)
            VALUES($1,$2,$3,$4,$4,$5,$6,$7::jsonb) RETURNING id`, [hostelId, room.number, room.floor, room.capacity, `${room.capacity} Seater`, room.rent, JSON.stringify(room.amenities)])).rows[0].id;
        }
        for (const bed of room.beds) {
          await client.query('INSERT INTO room_beds(room_id,bed_number) VALUES($1,$2) ON CONFLICT(room_id,bed_number) DO NOTHING', [roomId, bed]);
        }
      }
      const previousRoomHeld = existing.reduce((n, r) => n + Number(r.capacity) - Number(r.available_capacity), 0);
      const unassignedHeld = Math.max(0, Number(hostel.total_capacity) - Number(hostel.available_capacity) - previousRoomHeld);
      const totals = (await client.query('SELECT COUNT(*)::int AS rooms,COALESCE(SUM(capacity),0)::int AS capacity,COALESCE(SUM(available_capacity),0)::int AS available FROM rooms WHERE hostel_id=$1', [hostelId])).rows[0];
      const types = plan.rooms.map(r => ({ type: `${r.capacity} Seater`, price: r.rent }));
      const prices = predicate => { const values = plan.rooms.filter(predicate).map(r => r.rent); return values.length ? Math.min(...values) : null; };
      await client.query(`UPDATE hostels SET floors=$2,total_rooms=$3,total_capacity=$4,available_capacity=$5,
        room_types_available=$6::jsonb,single_room_price=$7,double_room_price=$8,dorm_room_price=$9,updated_at=NOW() WHERE id=$1`,
        [hostelId, plan.floors, totals.rooms, totals.capacity, Math.max(0, totals.available - unassignedHeld), JSON.stringify(types), prices(r => r.capacity === 1), prices(r => r.capacity === 2), prices(r => r.capacity >= 3)]);
      await client.query('COMMIT');
      res.json({ success: true, total_rooms: totals.rooms, total_capacity: totals.capacity });
    } catch (error) {
      if (client) await client.query('ROLLBACK').catch(() => {});
      res.status(error.status || (error.code === '23505' ? 409 : 500)).json({ error: error.status ? error.message : error.code === '23505' ? 'A room or bed number is already in use.' : 'Could not save the room plan.' });
    } finally { if (client) client.release(); }
  });
}

module.exports = { normalizeRoomPlan, registerOwnerRoomPlanRoutes };
