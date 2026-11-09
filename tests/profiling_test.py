# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
from cuarms.profiling import (
    add_wall,
    phase,
    phase_detail_enabled,
    phase_report,
    phase_snapshot,
    record_detail,
    set_phase_detail,
)


def test_phase_report_summarizes_and_resets_timings():
    phase_report()
    add_wall("schedule", 0.05, 1)
    add_wall("build/roadmap", 0.20, 2)
    add_wall("build/validity", 0.05, 1)
    add_wall("preflight", 0.02, 1)
    add_wall("search-init", 0.03, 1)
    add_wall("search", 0.10, 1)
    add_wall("retime", 0.01, 1)

    report = phase_report()

    assert "schedule=0.050s" in report
    assert "build=0.250s (mode-validity=0.050s)" in report
    assert "solve=0.160s" in report
    assert "[preflight=0.020s init=0.030s search=0.100s retime=0.010s]" in report
    assert phase_report() == "no phases recorded"


def test_snapshot_preserves_precision_nesting_and_independent_copy():
    phase_report()
    with phase("search"):
        add_wall("pibt", 0.00001234, 3)
    snapshot = phase_snapshot()
    assert snapshot["phases"]["pibt"] == {"seconds": 0.00001234, "calls": 3}
    assert snapshot["edges"][0]["parent"] == "search"
    assert snapshot["edges"][0]["name"] == "pibt"
    phase_report()
    assert phase_snapshot()["phases"] == {}
    assert snapshot["phases"]["pibt"]["calls"] == 3


def test_diagnostic_records_are_opt_in_copied_and_reset():
    phase_report()
    record_detail("ignored", nodes=[1])
    assert phase_snapshot()["details"] == []
    set_phase_detail(True)
    try:
        nodes = [1, 2]
        record_detail("roadmap", nodes=nodes)
        nodes.append(3)
        snapshot = phase_snapshot()
        assert snapshot["details"] == [{"name": "roadmap", "nodes": [1, 2]}]
        snapshot["details"][0]["nodes"].append(4)
        assert phase_snapshot()["details"][0]["nodes"] == [1, 2]
        phase_report()
        assert phase_snapshot()["details"] == []
    finally:
        set_phase_detail(False)


def test_detailed_phase_report_shows_one_level_and_counts():
    phase_report()
    with phase("build/fk-pools"):
        with phase("fk-pools/edges"):
            with phase("fk/kinematics"):
                pass
        with phase("fk-pools/edges"):
            pass

    report = phase_report(detailed=True)

    assert "phase detail (inclusive host wall)" in report
    assert "\n  build/fk-pools=" in report
    assert "\n    fk-pools/edges=" in report
    assert "fk/kinematics" not in report
    assert " x2" in report


def test_nested_roadmap_work_is_not_reported_as_shared_setup():
    phase_report()
    with phase("build/roadmap"):
        with phase("roadmap/sample-validity"):
            pass

    report = phase_report()

    assert "build=" in report
    assert "roadmap-base=" not in report


def test_explicit_shared_roadmap_base_has_its_own_compact_phase():
    phase_report()
    add_wall("build/roadmap-base", 0.25, 4)

    assert phase_report() == "roadmap-base=0.250s"


def test_process_phase_detail_setting_controls_default_report():
    phase_report()
    set_phase_detail(True)
    assert phase_detail_enabled()
    add_wall("search", 0.1, 1)
    try:
        assert "phase detail (inclusive host wall)" in phase_report()
    finally:
        set_phase_detail(False)
    assert not phase_detail_enabled()
