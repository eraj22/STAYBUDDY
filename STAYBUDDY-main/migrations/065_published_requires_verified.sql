-- A hostel is shown to students only after admin approval: every published
-- hostel must be verified. Unapproved published rows go back to "submitted".
UPDATE hostels SET publication_status='submitted', updated_at=NOW()
 WHERE publication_status='published' AND verified=false;
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='hostels_published_requires_verified') THEN
    ALTER TABLE hostels ADD CONSTRAINT hostels_published_requires_verified CHECK (publication_status <> 'published' OR verified);
  END IF;
END $$;
