from scripts.synthetic_live_meter_sender import synthetic_history_is_complete


def test_synthetic_warmup_requires_all_meters_and_full_valid_history():
    assert synthetic_history_is_complete(
        {
            "synthetic_telemetry_meters": 800,
            "synthetic_meter_min_valid_days": 30,
            "synthetic_meter_min_history_days": 30,
        },
        meter_count=800,
        required_days=30,
    )

    for health in (
        {"synthetic_telemetry_meters": 800, "synthetic_meter_min_valid_days": 5, "synthetic_meter_min_history_days": 57},
        {"synthetic_telemetry_meters": 800, "synthetic_meter_min_valid_days": 30, "synthetic_meter_min_history_days": 29},
        {"synthetic_telemetry_meters": 799, "synthetic_meter_min_valid_days": 30, "synthetic_meter_min_history_days": 30},
        {"synthetic_telemetry_meters": 800},
    ):
        assert not synthetic_history_is_complete(health, meter_count=800, required_days=30)
