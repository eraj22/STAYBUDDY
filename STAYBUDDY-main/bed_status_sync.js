// Round 22: keep room_beds.status in step with bookings.
//
// When a stay ends (leave approved, check-out, cancellation, rejection or
// expiry) the booking changes status, but the bed's own "occupied" flag was
// never set back. The warden's room screen and the student's room picker read
// that flag, so the bed looked taken after the resident had left.
//
// 1. A trigger frees the bed whenever a booking that held it ends, unless
//    another active booking still uses the same bed.
// 2. At startup, beds still marked occupied with no active booking are freed
//    (repairs data left behind before this fix).
const ENDED = "('cancelled','completed','rejected','expired')";

async function syncBedStatus(pool) {
  await pool.query(`
    CREATE OR REPLACE FUNCTION staybuddy_free_bed_on_booking_end() RETURNS trigger AS $$
    BEGIN
      IF NEW.status IN ${ENDED} AND COALESCE(OLD.status,'') NOT IN ${ENDED}
         AND OLD.room_id IS NOT NULL AND NULLIF(TRIM(COALESCE(OLD.bed_number,'')),'') IS NOT NULL THEN
        UPDATE room_beds rb SET status='available'
         WHERE rb.room_id=OLD.room_id AND rb.bed_number=OLD.bed_number AND rb.status='occupied'
           AND NOT EXISTS (SELECT 1 FROM bookings b WHERE b.id<>NEW.id AND b.room_id=OLD.room_id
                             AND b.bed_number=OLD.bed_number AND b.status NOT IN ${ENDED});
      END IF;
      RETURN NEW;
    END $$ LANGUAGE plpgsql`);
  await pool.query("DROP TRIGGER IF EXISTS staybuddy_free_bed_on_booking_end ON bookings");
  await pool.query(`CREATE TRIGGER staybuddy_free_bed_on_booking_end AFTER UPDATE OF status ON bookings
    FOR EACH ROW EXECUTE FUNCTION staybuddy_free_bed_on_booking_end()`);
  const repaired = await pool.query(`
    UPDATE room_beds rb SET status='available'
     WHERE rb.status='occupied'
       AND NOT EXISTS (SELECT 1 FROM bookings b WHERE b.room_id=rb.room_id AND b.bed_number=rb.bed_number
                         AND b.status NOT IN ${ENDED})
     RETURNING rb.room_id`);
  // Room counters follow the beds that were freed.
  for (const roomId of new Set(repaired.rows.map((r) => r.room_id))) {
    await pool.query(`UPDATE rooms r SET available_capacity=LEAST(r.capacity,
        (SELECT COUNT(*)::int FROM room_beds rb WHERE rb.room_id=r.id AND rb.status='available')) WHERE r.id=$1`, [roomId]);
  }
  if (repaired.rowCount) console.log(`Bed status sync: freed ${repaired.rowCount} bed(s) left marked occupied`);
  else console.log("Bed status sync ready");
}

module.exports = { syncBedStatus };
