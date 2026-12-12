BEGIN;
CREATE TABLE IF NOT EXISTS account_deletion_requests (
 user_identifier TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending',
 requested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), completed_at TIMESTAMPTZ,
 CHECK (status IN ('pending','processing','completed','failed'))
);
CREATE OR REPLACE FUNCTION omnistream_guard_deleted_account() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE owner_name text;
BEGIN
 IF TG_TABLE_NAME = 'reddit_interactions' THEN
   SELECT reddit_username INTO owner_name FROM users WHERE id = NEW.user_id;
   IF owner_name IS NULL THEN RAISE EXCEPTION 'Account unavailable'; END IF;
 ELSE
   owner_name := to_jsonb(NEW)->>TG_ARGV[0];
 END IF;
 IF owner_name IS NULL THEN RETURN NEW; END IF;
 PERFORM pg_advisory_xact_lock(hashtext('account-delete:' || lower(owner_name)));
 IF EXISTS (SELECT 1 FROM account_deletion_requests WHERE lower(user_identifier)=lower(owner_name)) THEN
   RAISE EXCEPTION 'Account unavailable' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS guard_deleted_account ON interaction_sync_state;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON interaction_sync_state
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON interest_profile_interactions;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON interest_profile_interactions
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON item_mappings;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON item_mappings
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON personalized_recommendations;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON personalized_recommendations
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON processed_interactions;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON processed_interactions
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON recommendation_runs;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON recommendation_runs
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON recommendations;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON recommendations
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON temporal_clusters;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON temporal_clusters
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON user_interest_profiles;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON user_interest_profiles
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON user_oauth_tokens;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON user_oauth_tokens
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON verified_interactions;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON verified_interactions
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON recommendation_schedule_preferences;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON recommendation_schedule_preferences
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
DROP TRIGGER IF EXISTS guard_deleted_account ON users;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON users
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('reddit_username');
DROP TRIGGER IF EXISTS guard_deleted_account ON reddit_interactions;
CREATE TRIGGER guard_deleted_account BEFORE INSERT OR UPDATE ON reddit_interactions
FOR EACH ROW EXECUTE FUNCTION omnistream_guard_deleted_account('user_identifier');
COMMIT;
