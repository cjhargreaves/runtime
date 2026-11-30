-- ENG-106: derived ceiling against measured rate, one row per run, phase and
-- measured basis. run_id has no foreign key: a custom capture (ENG-104's job
-- 339) has no run_records row. Load with gitm.telemetry.calibration.

CREATE TABLE IF NOT EXISTS calibration_records (
    run_id                 text             NOT NULL,
    phase                  text             NOT NULL
        CHECK (phase IN ('prefill', 'decode', 'combined')),
    measured_basis         text             NOT NULL
        CHECK (measured_basis IN ('step_span', 'activity_union', 'non_comm', 'engine_decode',
                                  'engine_iteration', 'collector_busy')),
    measured_tok_s         double precision NOT NULL CHECK (measured_tok_s > 0),
    -- Null when no ceiling was derived for this config; the rate alone still shows drift.
    derived_compute_tok_s  double precision CHECK (derived_compute_tok_s > 0),
    derived_hbm_tok_s      double precision CHECK (derived_hbm_tok_s > 0),
    -- The ceiling as derived, which the residual is taken against. It is stored, not
    -- LEAST(compute, hbm): a ceiling summed step by step (the larger floor of each
    -- step, ENG-105) is below both parts, and then binds on neither alone ('mixed').
    derived_ceiling_tok_s  double precision CHECK (derived_ceiling_tok_s > 0),
    binding                text CHECK (binding IN ('compute', 'hbm', 'mixed', 'tie')),
    residual               double precision GENERATED ALWAYS AS (
        measured_tok_s / derived_ceiling_tok_s - 1) STORED,
    ceiling_method         text,
    -- A ceiling comes whole, with its parts, binding and method, or not at all.
    CHECK ((derived_compute_tok_s IS NULL) = (derived_hbm_tok_s IS NULL)),
    CHECK ((derived_compute_tok_s IS NULL) = (derived_ceiling_tok_s IS NULL)),
    CHECK ((derived_ceiling_tok_s IS NULL) = (binding IS NULL)),
    CHECK ((derived_ceiling_tok_s IS NULL) = (ceiling_method IS NULL)),
    -- No higher than either part; the slack is for rounding in the source.
    CHECK (derived_ceiling_tok_s <= LEAST(derived_compute_tok_s, derived_hbm_tok_s) * (1 + 1e-9)),
    config_hash            text             NOT NULL,
    vendor                 text             NOT NULL CHECK (vendor IN ('nvidia', 'amd')),
    chip                   text             NOT NULL,
    gpu_count              integer          NOT NULL CHECK (gpu_count > 0),
    driver_version         text,
    runtime_version        text,            -- CUDA or ROCm
    measured_at            timestamptz,
    inserted_at            timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, phase, measured_basis)
);

-- A table made before a basis was added keeps its old CHECK (CREATE TABLE IF NOT EXISTS
-- skips it), and rejects the new basis's rows. Replace it; reapplying this file is the
-- migration. Every allowed basis is still allowed, so existing rows pass.
ALTER TABLE calibration_records
    DROP CONSTRAINT IF EXISTS calibration_records_measured_basis_check;
ALTER TABLE calibration_records
    ADD CONSTRAINT calibration_records_measured_basis_check
        CHECK (measured_basis IN ('step_span', 'activity_union', 'non_comm', 'engine_decode',
                                  'engine_iteration', 'collector_busy'));

CREATE INDEX IF NOT EXISTS calibration_records_config_idx
    ON calibration_records (config_hash, phase, measured_basis, measured_at);
