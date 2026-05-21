-- MediAI Database Schema
-- Run this once to set up the database

-- ── Users ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMP DEFAULT NOW(),
    email           VARCHAR(255) UNIQUE,
    age             INTEGER,
    sex             VARCHAR(10),
    country         VARCHAR(100) DEFAULT 'NP',
    is_active       BOOLEAN DEFAULT TRUE
);

-- ── Scan Results ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS scans (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID REFERENCES users(id),
    created_at      TIMESTAMP DEFAULT NOW(),
    signal_type     VARCHAR(50) NOT NULL,  -- ecg, ppg, voice, temperature, full
    duration_sec    FLOAT,
    signal_quality  INTEGER,               -- 0-100
    overall_severity VARCHAR(20),          -- none, low, medium, high, critical
    processing_ms   FLOAT,
    raw_result      JSONB,                 -- Full AI output
    model_version   VARCHAR(50) DEFAULT '1.0.0'
);

-- ── Detected Diseases ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS detections (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    scan_id         UUID REFERENCES scans(id) ON DELETE CASCADE,
    disease_code    VARCHAR(50) NOT NULL,
    disease_name    VARCHAR(200) NOT NULL,
    probability     FLOAT NOT NULL,
    severity        VARCHAR(20) NOT NULL,
    signal_type     VARCHAR(50)
);

-- ── Signal Measurements ────────────────────────────────────────
-- Stores extracted features for research and model improvement
CREATE TABLE IF NOT EXISTS measurements (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    scan_id         UUID REFERENCES scans(id) ON DELETE CASCADE,
    feature_name    VARCHAR(100),
    feature_value   FLOAT,
    unit            VARCHAR(50)
);

-- ── Indexes for fast querying ──────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_scans_user_id ON scans(user_id);
CREATE INDEX IF NOT EXISTS idx_scans_created_at ON scans(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_detections_scan_id ON detections(scan_id);
CREATE INDEX IF NOT EXISTS idx_detections_disease_code ON detections(disease_code);

-- ── Analytics view ─────────────────────────────────────────────
-- How often each disease is detected (for research)
CREATE OR REPLACE VIEW disease_frequency AS
SELECT
    disease_code,
    disease_name,
    COUNT(*) as detection_count,
    AVG(probability) as avg_probability,
    MAX(probability) as max_probability
FROM detections
GROUP BY disease_code, disease_name
ORDER BY detection_count DESC;

-- ── Insert test user ───────────────────────────────────────────
INSERT INTO users (email, age, sex, country)
VALUES ('test@mediai.app', 25, 'male', 'NP')
ON CONFLICT DO NOTHING;

SELECT 'MediAI database initialized!' as status;
