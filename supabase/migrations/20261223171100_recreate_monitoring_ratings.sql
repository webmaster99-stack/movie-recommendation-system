-- Keep the production ratings view in sync with the drift report's contract:
-- user_key, movie_id, rating, created_at, and updated_at.
create or replace view monitoring.ratings as
select md5(user_id::text) as user_key, movie_id, rating, created_at, updated_at
from public.ratings;

grant select on monitoring.ratings to monitoring_reader;
