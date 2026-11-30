-- University addition requests submitted by students (UC2).
-- The backend also creates this table at startup if it is missing.
CREATE TABLE IF NOT EXISTS university_addition_requests (
  id BIGSERIAL PRIMARY KEY,
  student_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  university_name VARCHAR(200) NOT NULL,
  city VARCHAR(100),
  note TEXT,
  status VARCHAR(20) NOT NULL DEFAULT 'open' CHECK (status IN ('open','added','declined')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
