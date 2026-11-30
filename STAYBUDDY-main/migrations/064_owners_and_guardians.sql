-- Owner self-registration table (previously only defined in code, never created).
CREATE TABLE IF NOT EXISTS owners (
  id          SERIAL PRIMARY KEY,
  full_name   VARCHAR(120) NOT NULL,
  email       VARCHAR(120) NOT NULL UNIQUE,
  cnic        VARCHAR(20)  NOT NULL,
  city        VARCHAR(80)  NOT NULL,
  phone       VARCHAR(20)  NOT NULL,
  is_verified BOOLEAN      NOT NULL DEFAULT false,
  created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- A student can have several guardians (father, mother, other) and a guardian
-- can be linked to several students; the relation is stored per link.
ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS relation VARCHAR(40);
ALTER TABLE parent_student_links ADD COLUMN IF NOT EXISTS is_primary BOOLEAN NOT NULL DEFAULT false;

-- Caste is no longer collected for roommate matching.
DO $$
BEGIN
  IF to_regclass('public.student_room_preferences') IS NOT NULL THEN
    UPDATE student_room_preferences SET caste_preference = NULL WHERE caste_preference IS NOT NULL;
  END IF;
END $$;
