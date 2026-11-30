from collections import Counter, defaultdict

from scripts.synthetic_live_meter_sender import meter_profile, synthetic_history_is_complete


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


def test_theft_scenarios_span_five_regions_and_keep_fleet_pole_sizes():
    profiles = [meter_profile(index, 73021) for index in range(1500)]
    theft_profiles = [profile for profile in profiles if profile["theft_pattern"]]
    assert len(theft_profiles) == len({p["region"] for p in theft_profiles}) == 5
    assert len({p["pole_id"] for p in theft_profiles}) == 5
    pole_sizes = Counter(profile["pole_id"] for profile in profiles)
    assert len(pole_sizes) == 250
    assert set(pole_sizes.values()) == {6}
    pole_locations = defaultdict(set)
    for profile in profiles:
        pole_locations[profile["pole_id"]].add((profile["region"], profile["area"]))
    assert all(len(locations) == 1 for locations in pole_locations.values())
