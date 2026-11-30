BEGIN;

-- Active linked parents receive attendance movement notifications by default.
-- An explicit false permission remains an opt-out; return-watch alerts still
-- require explicit student permission.
ALTER TABLE student_attendance_notification_permissions
  ALTER COLUMN allowed SET DEFAULT TRUE;

COMMIT;
