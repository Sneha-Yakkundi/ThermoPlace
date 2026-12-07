
import pytest
from src.models import Rack, Server, VM
from src.q_learning_scheduler import QLearningScheduler
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler


def make_servers():
    rack = Rack("rack-1")

    rack.add_server(
        Server(
            server_id="server-1",
            rack_id="rack-1",
            total_vcpus=8,
            total_memory_gb=32,
        )
    )

    rack.add_server(
        Server(
            server_id="server-2",
            rack_id="rack-1",
            total_vcpus=8,
            total_memory_gb=32,
        )
    )

    return rack.servers


def test_scheduler_selects_a_feasible_server():
    servers = make_servers()
    scheduler = QLearningScheduler(seed=1)

    vm = VM("vm-1", vcpus=2, memory_gb=4, cpu_utilization=20)

    selected = scheduler.choose_server(vm, servers, explore=False)

    assert selected in servers
    assert selected.can_host(vm)


def test_scheduler_returns_none_when_no_server_fits():
    servers = make_servers()
    scheduler = QLearningScheduler()

    vm = VM(
        "large-vm",
        vcpus=16,
        memory_gb=64,
        cpu_utilization=20,
    )

    assert scheduler.choose_server(vm, servers) is None


def test_q_table_update_changes_value():
    scheduler = QLearningScheduler()
    state = (1, 1, 0, 0, 0)

    scheduler.update(
        state=state,
        action="server-1",
        reward=1.0,
        next_state=None,
        terminal=True,
    )

    assert scheduler.q_table[state]["server-1"] > 0


def test_different_vm_requirements_produce_different_states():
    servers = make_servers()
    scheduler = QLearningScheduler()

    small_vm = VM(
        "small-vm",
        vcpus=1,
        memory_gb=4,
        cpu_utilization=100,
    )

    large_vm = VM(
        "large-vm",
        vcpus=4,
        memory_gb=16,
        cpu_utilization=100,
    )

    small_state = scheduler.state(small_vm, servers)
    large_state = scheduler.state(large_vm, servers)

    assert len(small_state) == 14
    assert small_state != large_state

def test_hotter_server_receives_worse_reward():
    scheduler = QLearningScheduler()

    cool_server = Server(
        server_id="cool-server",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    hot_server = Server(
        server_id="hot-server",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    hot_server.temperature_c = 35.0

    assert scheduler.reward(hot_server) < scheduler.reward(cool_server)


def test_higher_cpu_utilization_receives_worse_reward():
    scheduler = QLearningScheduler()

    empty_server = Server(
        server_id="empty-server",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    busy_server = Server(
        server_id="busy-server",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    vm = VM(
        "vm-1",
        vcpus=4,
        memory_gb=4,
        cpu_utilization=100,
    )

    assert busy_server.place_vm(vm)

    empty_reward = scheduler.reward(empty_server)
    busy_reward = scheduler.reward(busy_server)

    assert busy_server.cpu_utilization > empty_server.cpu_utilization
    assert busy_reward < empty_reward


def test_repeated_q_updates_increase_value_for_positive_reward():
    scheduler = QLearningScheduler()
    state = (1, 1, 0, 0, 0)

    scheduler.update(
        state=state,
        action="server-1",
        reward=1.0,
        next_state=None,
        terminal=True,
    )

    first_value = scheduler.q_table[state]["server-1"]

    scheduler.update(
        state=state,
        action="server-1",
        reward=1.0,
        next_state=None,
        terminal=True,
    )

    second_value = scheduler.q_table[state]["server-1"]

    assert second_value > first_value


def test_empty_server_pool_is_rejected():
    scheduler = QLearningScheduler()

    vm = VM("vm-1", vcpus=1, memory_gb=2, cpu_utilization=20)

    try:
        scheduler.state(vm, [])
        assert False, "Expected ValueError for an empty server pool"
    except ValueError:
        pass



def test_q_update_uses_only_feasible_next_actions():
    scheduler = QLearningScheduler()

    next_state = (1, 1, 1, 1, 0)

    scheduler.q_table[next_state] = {
        "server-1": 10.0,
        "server-2": 2.0,
    }

    scheduler.update(
        state=(0, 0, 0, 0, 0),
        action="server-1",
        reward=1.0,
        next_state=next_state,
        next_actions=["server-2"],
    )

    updated_value = scheduler.q_table[
        (0, 0, 0, 0, 0)
    ]["server-1"]

    expected_value = 0.15 * (1.0 + 0.90 * 2.0)

    assert abs(updated_value - expected_value) < 1e-9

def test_different_rack_temperatures_produce_different_states():
    scheduler = QLearningScheduler()

    cool_rack = Rack(
        "rack-cool",
        ambient_temperature_c=25.0,
        inlet_temperature_c=25.0,
    )

    warm_rack = Rack(
        "rack-warm",
        ambient_temperature_c=25.0,
        inlet_temperature_c=33.0,
    )

    cool_server = Server(
        server_id="cool-server",
        rack_id="rack-cool",
        total_vcpus=8,
        total_memory_gb=32,
    )

    warm_server = Server(
        server_id="warm-server",
        rack_id="rack-warm",
        total_vcpus=8,
        total_memory_gb=32,
    )

    cool_rack.add_server(cool_server)
    warm_rack.add_server(warm_server)

    vm = VM("vm-1", vcpus=2, memory_gb=4)

    cool_state = scheduler.state(
        vm,
        [cool_server],
        [cool_rack],
        candidate_server=cool_server,
    )

    warm_state = scheduler.state(
        vm,
        [warm_server],
        [warm_rack],
        candidate_server=warm_server,
    )

    assert cool_state != warm_state
    assert cool_state[8] == 0
    assert warm_state[8] == 4


def test_hotter_rack_receives_worse_reward():
    scheduler = QLearningScheduler()

    cool_rack = Rack(
        "rack-cool",
        ambient_temperature_c=25.0,
        inlet_temperature_c=25.0,
    )

    hot_rack = Rack(
        "rack-hot",
        ambient_temperature_c=25.0,
        inlet_temperature_c=35.0,
    )

    server = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    cool_reward = scheduler.reward(server, cool_rack)
    hot_reward = scheduler.reward(server, hot_rack)

    assert hot_reward < cool_reward


def test_equal_temperature_rise_at_different_absolute_temperatures():
    scheduler = QLearningScheduler()

    rack_a = Rack(
        "rack-a",
        ambient_temperature_c=24.0,
        inlet_temperature_c=28.0,
    )

    rack_b = Rack(
        "rack-b",
        ambient_temperature_c=30.0,
        inlet_temperature_c=34.0,
    )

    server_a = Server(
        server_id="server-a",
        rack_id="rack-a",
        total_vcpus=8,
        total_memory_gb=32,
        ambient_temperature_c=24.0,
        temperature_c=28.0,
    )

    server_b = Server(
        server_id="server-b",
        rack_id="rack-b",
        total_vcpus=8,
        total_memory_gb=32,
        ambient_temperature_c=30.0,
        temperature_c=34.0,
    )

    rack_a.add_server(server_a)
    rack_b.add_server(server_b)

    vm = VM("vm-test", vcpus=2, memory_gb=4)

    state_a = scheduler.state(
        vm,
        [server_a],
        [rack_a],
        candidate_server=server_a,
    )

    state_b = scheduler.state(
        vm,
        [server_b],
        [rack_b],
        candidate_server=server_b,
    )

    reward_a = scheduler.reward(server_a, rack_a)
    reward_b = scheduler.reward(server_b, rack_b)

    assert state_a != state_b
    assert state_a[6] != state_b[6]
    assert state_a[7] != state_b[7]

    # Absolute temperature affects reward even when temperature rise is equal.
    assert reward_a > reward_b

def test_different_candidate_server_temperatures_produce_different_states():
    scheduler = QLearningScheduler()

    rack = Rack(
        "rack-1",
        ambient_temperature_c=25.0,
        inlet_temperature_c=30.0,
    )

    cool_server = Server(
        server_id="cool-server",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
        ambient_temperature_c=25.0,
        temperature_c=29.0,
    )

    hot_server = Server(
        server_id="hot-server",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
        ambient_temperature_c=25.0,
        temperature_c=34.0,
    )

    rack.add_server(cool_server)
    rack.add_server(hot_server)

    vm = VM("vm-test", vcpus=2, memory_gb=4)

    cool_state = scheduler.state(
        vm,
        rack.servers,
        [rack],
        candidate_server=cool_server,
    )

    hot_state = scheduler.state(
        vm,
        rack.servers,
        [rack],
        candidate_server=hot_server,
    )

    assert cool_state != hot_state

def test_candidate_server_allocation_changes_state():
    scheduler = QLearningScheduler()

    empty_server = Server(
        server_id="empty",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    allocated_server = Server(
        server_id="allocated",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    vm = VM("vm-test", vcpus=2, memory_gb=4)

    allocated_server.place_vm(
        VM("existing-vm", vcpus=4, memory_gb=16)
    )

    empty_state = scheduler.state(
        vm, [empty_server], candidate_server=empty_server
    )

    allocated_state = scheduler.state(
        vm, [allocated_server], candidate_server=allocated_server
    )

    assert len(empty_state) == 14
    assert len(allocated_state) == 14
    assert empty_state != allocated_state
    assert empty_state[11] == 0
    assert empty_state[12] == 0
    assert allocated_state[11] == 2
    assert allocated_state[12] == 2


def test_candidate_allocation_buckets_support_different_capacities():
    scheduler = QLearningScheduler()

    server = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=16,
        total_memory_gb=64,
    )

    server.place_vm(
        VM("existing-vm", vcpus=12, memory_gb=48)
    )

    vm = VM("new-vm", vcpus=2, memory_gb=4)

    state = scheduler.state(
        vm,
        [server],
        candidate_server=server,
    )

    assert state[11] == 3
    assert state[12] == 3

def test_balanced_remaining_capacity_receives_better_reward():
    scheduler = QLearningScheduler(
        config=QLearningConfig(
            temperature_weight=0.0,
            utilization_weight=0.0,
            balance_weight=0.0,
            fragmentation_weight=1.0,
        )
    )

    balanced_server = Server(
        server_id="balanced",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    imbalanced_server = Server(
        server_id="imbalanced",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    balanced_server.place_vm(
        VM("balanced-vm", vcpus=4, memory_gb=16)
    )

    imbalanced_server.place_vm(
        VM("imbalanced-vm", vcpus=4, memory_gb=8)
    )

    balanced_reward = scheduler.reward(balanced_server)
    imbalanced_reward = scheduler.reward(imbalanced_server)

    assert balanced_reward == 0.0
    assert imbalanced_reward == -0.25
    assert balanced_reward > imbalanced_reward


def test_fragmentation_weight_can_be_disabled():
    scheduler = QLearningScheduler(
        config=QLearningConfig(
            temperature_weight=0.0,
            utilization_weight=0.0,
            balance_weight=0.0,
            fragmentation_weight=0.0,
        )
    )

    server = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    server.place_vm(
        VM("vm-1", vcpus=4, memory_gb=8)
    )

    assert scheduler.reward(server) == 0.0


def test_negative_fragmentation_weight_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        QLearningConfig(fragmentation_weight=-0.1)




@pytest.mark.parametrize(
    "field,value",
    [
        ("learning_rate", -0.1),
        ("learning_rate", 0),
        ("learning_rate", 1.1),
        ("discount_factor", -0.1),
        ("discount_factor", 1.1),
        ("epsilon", -0.1),
        ("epsilon", 1.1),
        ("temperature_weight", -0.1),
        ("utilization_weight", -0.1),
        ("balance_weight", -0.1),
        ("fragmentation_weight", -0.1),
        ("consolidation_weight", -0.1),
    ],
)
def test_rejects_invalid_q_learning_parameters(field, value):
    with pytest.raises(ValueError):
        QLearningConfig(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("discount_factor", float("-inf")),
        ("epsilon", float("nan")),
        ("temperature_weight", float("inf")),
        ("utilization_weight", float("nan")),
        ("balance_weight", float("-inf")),
        ("fragmentation_weight", float("inf")),
        ("consolidation_weight", float("inf")),
    ],
)
def test_rejects_non_finite_q_learning_parameters(field, value):
    with pytest.raises(ValueError):
        QLearningConfig(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("warm_temperature_c", float("nan")),
        ("hot_temperature_c", float("inf")),
        ("hotspot_temperature_c", float("-inf")),
    ],
)
def test_rejects_non_finite_temperature_thresholds(field, value):
    with pytest.raises(ValueError):
        QLearningConfig(**{field: value})


def test_consolidation_weight_defaults_to_zero():
    assert QLearningConfig().consolidation_weight == 0.0


def test_scheduler_prefers_active_server_when_thermal_conditions_tie():
    servers = make_servers()
    scheduler = QLearningScheduler(seed=42)

    existing_vm = VM(
        "existing-vm",
        vcpus=2,
        memory_gb=4,
        cpu_utilization=20,
    )
    assert servers[0].place_vm(existing_vm)

    new_vm = VM(
        "new-vm",
        vcpus=2,
        memory_gb=4,
        cpu_utilization=20,
    )

    selected = scheduler.choose_server(
        new_vm,
        servers,
        explore=False,
    )

    assert selected is servers[0]


def test_scheduler_prefers_cooler_server_over_active_server():
    servers = make_servers()
    scheduler = QLearningScheduler(seed=42)

    hot_server = servers[0]
    cool_server = servers[1]

    hot_server.temperature_c = 34.0
    cool_server.temperature_c = 29.0

    existing_vm = VM(
        "existing-vm",
        vcpus=2,
        memory_gb=4,
        cpu_utilization=20,
    )
    assert hot_server.place_vm(existing_vm)

    new_vm = VM(
        "new-vm",
        vcpus=2,
        memory_gb=4,
        cpu_utilization=20,
    )

    selected = scheduler.choose_server(
        new_vm,
        servers,
        explore=False,
    )

    assert selected is cool_server


def test_state_tracks_candidate_server_active_status():
    scheduler = QLearningScheduler()
    servers = make_servers()
    vm = VM("state-vm", vcpus=2, memory_gb=4)

    # No candidate server: feature defaults to zero.
    state_without_candidate = scheduler.state(vm, servers)
    assert state_without_candidate[13] == 0

    # An empty candidate server produces zero.
    empty_candidate_state = scheduler.state(
        vm,
        servers,
        candidate_server=servers[0],
    )
    assert empty_candidate_state[13] == 0

    # An active candidate server produces one.
    assert servers[0].place_vm(
        VM("existing-1", vcpus=2, memory_gb=4)
    )

    active_candidate_state = scheduler.state(
        vm,
        servers,
        candidate_server=servers[0],
    )
    assert active_candidate_state[13] == 1

    # A different, empty candidate still produces zero.
    other_candidate_state = scheduler.state(
        vm,
        servers,
        candidate_server=servers[1],
    )
    assert other_candidate_state[13] == 0


def test_candidate_active_feature_is_independent_of_other_servers():
    scheduler = QLearningScheduler()
    servers = make_servers()
    vm = VM("state-vm", vcpus=2, memory_gb=4)

    assert servers[0].place_vm(
        VM("existing-1", vcpus=2, memory_gb=4)
    )

    # Server 1 is empty, even though server 0 is active.
    empty_candidate_state = scheduler.state(
        vm,
        servers,
        candidate_server=servers[1],
    )
    assert empty_candidate_state[13] == 0

    assert servers[1].place_vm(
        VM("existing-2", vcpus=2, memory_gb=4)
    )

    active_candidate_state = scheduler.state(
        vm,
        servers,
        candidate_server=servers[1],
    )
    assert active_candidate_state[13] == 1