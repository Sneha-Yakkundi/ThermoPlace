
from types import SimpleNamespace

import pandas as pd

from src import run_azure_simulation as azure_simulation
from src.infrastructure import InfrastructureConfig


def test_build_infrastructure_matches_default_configuration():
    racks = azure_simulation.build_infrastructure()
    config = azure_simulation.INFRASTRUCTURE_CONFIG

    servers = [
        server
        for rack in racks
        for server in rack.servers
    ]

    assert len(racks) == config.rack_count
    assert len(servers) == config.server_count

    assert [len(rack.servers) for rack in racks] == list(
        config.servers_per_rack
    )

    assert sum(server.total_vcpus for server in servers) == (
        config.total_vcpu_capacity
    )

    assert sum(server.total_memory_gb for server in servers) == (
        config.total_memory_capacity_gb
    )


def test_build_infrastructure_uses_custom_configuration(monkeypatch):
    config = InfrastructureConfig(
        servers_per_rack=(2, 3, 1),
        server_vcpus=48,
        server_memory_gb=192.0,
        rack_ambient_temperatures_c=(24.0, 27.0, 29.0),
        rack_inlet_temperatures_c=(25.0, 28.0, 30.0),
    )

    monkeypatch.setattr(
        azure_simulation,
        "INFRASTRUCTURE_CONFIG",
        config,
    )

    racks = azure_simulation.build_infrastructure()
    servers = [
        server
        for rack in racks
        for server in rack.servers
    ]

    assert len(racks) == 3
    assert [len(rack.servers) for rack in racks] == [2, 3, 1]
    assert len(servers) == 6

    assert all(server.total_vcpus == 48 for server in servers)
    assert all(server.total_memory_gb == 192.0 for server in servers)

    assert [rack.ambient_temperature_c for rack in racks] == [
        24.0, 27.0, 29.0
    ]


def test_main_uses_earliest_timestamp_and_one_row_per_vm(
    monkeypatch,
):
    data = pd.DataFrame(
        [
            {"timestamp": 300, "vm id": "vm-1"},
            {"timestamp": 0, "vm id": "vm-1"},
            {"timestamp": 0, "vm id": "vm-1"},
            {"timestamp": 0, "vm id": "vm-2"},
            {"timestamp": 300, "vm id": "vm-2"},
        ]
    )

    overflow = pd.DataFrame([{"vm id": "overflow-vm"}])

    monkeypatch.setattr(
        azure_simulation,
        "load_azure_workload",
        lambda max_vms: (data, overflow),
    )

    monkeypatch.setattr(
        azure_simulation,
        "row_to_vm",
        lambda row: row["vm id"],
    )

    monkeypatch.setattr(
        azure_simulation,
        "print_infrastructure_summary",
        lambda config: None,
    )

    captured = {}

    class FakeSimulator:
        def __init__(
            self,
            racks,
            hotspot_threshold_c,
            infrastructure_config,
        ):
            captured["racks"] = racks
            captured["hotspot_threshold_c"] = hotspot_threshold_c
            captured["config"] = infrastructure_config

        def run(self, vms):
            captured["vms"] = vms

            return SimpleNamespace(
                total_vms=len(vms),
                placed_vms=len(vms),
                rejected_vm_ids=[],
                server_count=sum(
                    len(rack.servers)
                    for rack in captured["racks"]
                ),
                average_temperature_c=26.0,
                hottest_server_temperature_c=28.0,
                hotspot_count=0,
                server_utilization_percent={},
            )

    monkeypatch.setattr(
        azure_simulation,
        "ThermoPlaceSimulator",
        FakeSimulator,
    )

    azure_simulation.main()

    assert captured["vms"] == ["vm-1", "vm-2"]
    assert captured["hotspot_threshold_c"] == (
        azure_simulation.INFRASTRUCTURE_CONFIG.hotspot_threshold_c
    )
    assert captured["config"] is azure_simulation.INFRASTRUCTURE_CONFIG
    assert len(captured["racks"]) == (
        azure_simulation.INFRASTRUCTURE_CONFIG.rack_count
    )
