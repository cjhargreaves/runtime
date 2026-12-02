-- Collector v1 tables: metrics, windows, run_records (see Telemetry Design Note.md, "Storage").
-- Apply with: psql postgresql://gitm:gitm_dev@localhost:5432/gitm -f deploy/collector/schema.sql

CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- One row per sample, EAV-shaped. Append-only, so no updated_at. A partitioned
-- table's primary key must include the partition column, hence (id, sample_ts).
CREATE TABLE IF NOT EXISTS metrics (
    id           bigint GENERATED ALWAYS AS IDENTITY,
    window_id    uuid             NOT NULL,
    host_name    text             NOT NULL,
    run_id       text,
    sample_ts    timestamptz      NOT NULL,
    key          text             NOT NULL,
    device_id    integer,
    link_id      integer,
    value        double precision NOT NULL,
    sample_count bigint,
    attributes   jsonb            NOT NULL DEFAULT '{}',
    inserted_at  timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (id, sample_ts)
) PARTITION BY RANGE (sample_ts);

CREATE TABLE IF NOT EXISTS metrics_default PARTITION OF metrics DEFAULT;

CREATE INDEX IF NOT EXISTS metrics_window_key_idx
    ON metrics (window_id, key, device_id, link_id);
CREATE INDEX IF NOT EXISTS metrics_run_key_idx
    ON metrics (run_id, key) WHERE run_id IS NOT NULL;

-- Dimension table anchoring window_id. run_id is filled in after the fact, so
-- rows are updated and carry updated_at. window_id is a uuid the database generates
-- by default; the collector reads it back rather than choosing it. Partitioned by
-- window_start, and a partitioned table's primary key must include the partition column,
-- hence (window_id, window_start).
CREATE TABLE IF NOT EXISTS windows (
    window_id     uuid        NOT NULL DEFAULT gen_random_uuid(),
    host_name     text        NOT NULL,
    -- Where the window's telemetry came from, so no join is needed to tell: the served model
    -- (vLLM's model_name label), the engine (the alias table's name for it) and its /version.
    model_name     text,
    engine_name    text,
    engine_version text,
    window_start  timestamptz NOT NULL,
    window_end    timestamptz NOT NULL,
    run_id        text,
    run_id_source text CHECK (run_id_source IN ('live_tag', 'timestamp_join')),
    -- Coverage of the window's gauge series, set when the window closes (NULL while open).
    ticks_expected  integer,
    ticks_taken     integer,
    ticks_skipped   integer,
    scrape_failures integer,
    batches_dropped integer,
    -- The collector's own cost over the window's ticks, set when the window closes (NULL while open,
    -- and on a window the stale sweep closed): CPU % of one core, memory, threads, tick and stage times.
    self_cpu_percent_mean    double precision,
    self_cpu_percent_max     double precision,
    self_rss_bytes_last      bigint,
    self_rss_bytes_max       bigint,
    self_threads_last        integer,
    self_threads_max         integer,
    self_tick_ms_mean        double precision,
    self_tick_ms_max         double precision,
    self_prom_scrape_ms_mean double precision,
    self_gpu_poll_ms_mean    double precision,
    self_log_read_ms_mean    double precision,
    self_merge_ms_mean       double precision,
    self_emit_ms_mean        double precision,
    self_backlog_rows_max    bigint,
    inserted_at   timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (window_id, window_start),
    CHECK (window_end >= window_start)
) PARTITION BY RANGE (window_start);

CREATE TABLE IF NOT EXISTS windows_default PARTITION OF windows DEFAULT;

-- A database made before the self-cost columns gets them here (CREATE TABLE IF NOT EXISTS skips an
-- existing table). Apply this before starting a collector that writes them.
ALTER TABLE windows
    ADD COLUMN IF NOT EXISTS self_cpu_percent_mean double precision,
    ADD COLUMN IF NOT EXISTS self_cpu_percent_max double precision,
    ADD COLUMN IF NOT EXISTS self_rss_bytes_last bigint,
    ADD COLUMN IF NOT EXISTS self_rss_bytes_max bigint,
    ADD COLUMN IF NOT EXISTS self_threads_last integer,
    ADD COLUMN IF NOT EXISTS self_threads_max integer,
    ADD COLUMN IF NOT EXISTS self_tick_ms_mean double precision,
    ADD COLUMN IF NOT EXISTS self_tick_ms_max double precision,
    ADD COLUMN IF NOT EXISTS self_prom_scrape_ms_mean double precision,
    ADD COLUMN IF NOT EXISTS self_gpu_poll_ms_mean double precision,
    ADD COLUMN IF NOT EXISTS self_log_read_ms_mean double precision,
    ADD COLUMN IF NOT EXISTS self_merge_ms_mean double precision,
    ADD COLUMN IF NOT EXISTS self_emit_ms_mean double precision,
    ADD COLUMN IF NOT EXISTS self_backlog_rows_max bigint;

-- A window is identified by its host and start time. The collector's open_window inserts or finds
-- the row, so a retry after a lost reply (the insert committed, the reply never arrived) cannot
-- leave two rows for one window. A partitioned table's unique index must include the partition column.
CREATE UNIQUE INDEX IF NOT EXISTS windows_host_start_idx ON windows (host_name, window_start);

CREATE OR REPLACE TRIGGER windows_set_updated_at
    BEFORE UPDATE ON windows
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- One row per loop iteration, written once when the trial finishes. The collector
-- never reads or writes this table; the loop writes it and ranking reads it.
CREATE TABLE IF NOT EXISTS run_records (
    run_id                 text             PRIMARY KEY,
    window_ids             uuid[]           NOT NULL,
    lever_id               text,
    knob_values            jsonb,
    canary_instance_id     text,
    control_instance_ids   text[],
    beat_baseline          boolean,
    delta                  double precision,
    iterations             integer,
    wall_time_s            double precision,
    node_healthy_for_window boolean,
    noise_floor            double precision,
    threshold              double precision,
    min_effect             double precision,
    slo_guard              jsonb,
    state                  text             NOT NULL
        CHECK (state IN ('proposed', 'canary', 'promoted', 'rolled_back', 'invalid', 'inconclusive', 'baseline')),
    policy_id              text,
    degradations           jsonb,
    baseline_config        jsonb,
    candidate_config       jsonb,
    driver_version         text,
    cuda_version           text,
    nccl_version           text,
    inserted_at            timestamptz      NOT NULL DEFAULT now()
);
