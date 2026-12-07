
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from src.dashboard_runner import run_experiment



# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="ThermoPlace | Thermal-Aware VM Scheduling",
    page_icon="🌡️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "outputs" / "dashboard_run"


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 750;
        margin-bottom: 0;
    }
    .subtitle {
        color: #9CA3AF;
        margin-top: 0.25rem;
        margin-bottom: 1.5rem;
    }
    .rack-title {
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .server-card {
        border: 1px solid rgba(128,128,128,0.35);
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# ---------------------------------------------------------
# Experiment configuration and execution
# ---------------------------------------------------------

st.divider()
st.header("Run a New Experiment")

st.write(
    "Configure the workload, data-centre infrastructure, "
    "thermal model, Q-Learning parameters, and energy assumptions."
)

with st.form("experiment_configuration"):

    st.subheader("1. Workload")

    c1, c2, c3 = st.columns(3)

    with c1:
        vms = st.number_input(
            "Maximum VMs",
            min_value=1,
            max_value=500,
            value=100,
            step=1,
            help="The processed Azure workload currently contains 500 VMs.",
        )

    with c2:
        start_timestamp = st.number_input(
            "Start timestamp (seconds)",
            min_value=0,
            value=0,
            step=300,
        )

    with c3:
        end_timestamp = st.number_input(
            "End timestamp (seconds)",
            min_value=300,
            value=12900,
            step=300,
        )

    st.subheader("2. Infrastructure")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        racks = st.number_input(
            "Number of racks",
            min_value=2,
            max_value=50,
            value=2,
            step=1,
        )

    with c2:
        servers = st.number_input(
            "Total servers",
            min_value=2,
            max_value=500,
            value=10,
            step=1,
        )

    with c3:
        server_vcpus = st.number_input(
            "Server vCPUs",
            min_value=1,
            value=32,
            step=1,
        )

    with c4:
        server_memory = st.number_input(
            "Server memory (GB)",
            min_value=1.0,
            value=128.0,
            step=1.0,
        )

    st.caption(
        "Enter one comma-separated temperature per rack, "
        "in rack order."
    )

    c1, c2 = st.columns(2)

    with c1:
        ambient_text = st.text_input(
            "Rack ambient temperatures (°C)",
            value="24,30",
        )

    with c2:
        inlet_text = st.text_input(
            "Rack inlet temperatures (°C)",
            value="25,32",
        )

    st.subheader("3. Thermal model")

    c1, c2, c3 = st.columns(3)

    with c1:
        warm_threshold = st.number_input(
            "Warm threshold (°C)",
            value=28.0,
            step=0.5,
        )

    with c2:
        hot_threshold = st.number_input(
            "Hot threshold (°C)",
            value=32.0,
            step=0.5,
        )

    with c3:
        hotspot_threshold = st.number_input(
            "Hotspot threshold (°C)",
            value=35.0,
            step=0.5,
        )

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        server_heat_gain = st.number_input(
            "Server heat gain",
            min_value=0.0,
            value=0.12,
            step=0.01,
        )

    with c2:
        server_cooling_rate = st.number_input(
            "Server cooling rate",
            min_value=0.0,
            value=0.08,
            step=0.01,
        )

    with c3:
        rack_heat_gain = st.number_input(
            "Rack heat gain",
            min_value=0.0,
            value=0.02,
            step=0.01,
        )

    with c4:
        rack_cooling_rate = st.number_input(
            "Rack cooling rate",
            min_value=0.0,
            value=0.08,
            step=0.01,
        )

    with c5:
        thermal_step_minutes = st.number_input(
            "Thermal step (minutes)",
            min_value=1,
            value=5,
            step=1,
        )

    st.subheader("4. Q-Learning")

    c1, c2, c3 = st.columns(3)

    with c1:
        episodes = st.number_input(
            "Training episodes",
            min_value=1,
            value=20,
            step=1,
        )

    with c2:
        learning_rate = st.number_input(
            "Learning rate",
            min_value=0.001,
            max_value=1.0,
            value=0.15,
            step=0.01,
        )

    with c3:
        discount_factor = st.number_input(
            "Discount factor",
            min_value=0.0,
            max_value=1.0,
            value=0.90,
            step=0.01,
        )

    c1, c2, c3 = st.columns(3)

    with c1:
        epsilon = st.number_input(
            "Initial epsilon",
            min_value=0.0,
            max_value=1.0,
            value=0.20,
            step=0.01,
        )

    with c2:
        min_epsilon = st.number_input(
            "Minimum epsilon",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.01,
        )

    with c3:
        epsilon_decay = st.number_input(
            "Epsilon decay",
            min_value=0.0,
            max_value=1.0,
            value=0.95,
            step=0.01,
        )

    st.subheader("5. Energy and reproducibility")

    c1, c2 = st.columns(2)

    with c1:
        pue = st.number_input(
            "Power Usage Effectiveness (PUE)",
            min_value=1.0,
            value=1.5,
            step=0.1,
        )

    with c2:
        seed = st.number_input(
            "Random seed",
            value=42,
            step=1,
        )

    submitted = st.form_submit_button(
        "Run simulation",
        type="primary",
        width="stretch",
    )


if submitted:
    try:
        ambient_temperatures = [
            float(value.strip())
            for value in ambient_text.split(",")
        ]

        inlet_temperatures = [
            float(value.strip())
            for value in inlet_text.split(",")
        ]

        if len(ambient_temperatures) != racks:
            raise ValueError(
                f"Enter exactly {racks} ambient temperatures."
            )

        if len(inlet_temperatures) != racks:
            raise ValueError(
                f"Enter exactly {racks} inlet temperatures."
            )

        if servers < racks:
            raise ValueError(
                "Total servers must be at least the number of racks."
            )

        if start_timestamp >= end_timestamp:
            raise ValueError(
                "End timestamp must be greater than start timestamp."
            )

        if (end_timestamp - start_timestamp) % 300 != 0:
            raise ValueError(
                "Timestamp range must align with 300-second snapshots."
            )

        if not (
            warm_threshold < hot_threshold < hotspot_threshold
        ):
            raise ValueError(
                "Temperature thresholds must be strictly increasing."
            )

        if min_epsilon > epsilon:
            raise ValueError(
                "Minimum epsilon cannot exceed initial epsilon."
            )

        settings = {
            "vms": int(vms),
            "start_timestamp": int(start_timestamp),
            "end_timestamp": int(end_timestamp),
            "servers": int(servers),
            "racks": int(racks),
            "server_vcpus": int(server_vcpus),
            "server_memory": float(server_memory),
            "ambient_temperatures": ambient_temperatures,
            "inlet_temperatures": inlet_temperatures,
            "warm_threshold": float(warm_threshold),
            "hot_threshold": float(hot_threshold),
            "hotspot_threshold": float(hotspot_threshold),
            "server_heat_gain": float(server_heat_gain),
            "server_cooling_rate": float(server_cooling_rate),
            "rack_heat_gain": float(rack_heat_gain),
            "rack_cooling_rate": float(rack_cooling_rate),
            "thermal_step_minutes": int(thermal_step_minutes),
            "episodes": int(episodes),
            "learning_rate": float(learning_rate),
            "discount_factor": float(discount_factor),
            "epsilon": float(epsilon),
            "min_epsilon": float(min_epsilon),
            "epsilon_decay": float(epsilon_decay),
            "pue": float(pue),
            "seed": int(seed),
        }

        with st.spinner(
            "Training Q-Learning and comparing both schedulers. "
            "Please wait..."
        ):
            result = run_experiment(settings)

        st.session_state.active_run_dir = str(result["run_dir"])
        st.session_state.timeline_index = 0

        st.success("Experiment completed successfully.")

        with st.expander("Training output"):
            st.text(result["training_output"])

        with st.expander("Comparison output"):
            st.text(result["comparison_output"])

        st.rerun()

    except Exception as error:
        st.error(f"Experiment failed: {error}")


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

if "active_run_dir" in st.session_state:
    DATA_DIR = Path(st.session_state.active_run_dir)
else:
    DATA_DIR = DEFAULT_DATA_DIR

DETAILS_FILE = DATA_DIR / "scheduler_metrics_details.json"
METRICS_FILE = DATA_DIR / "scheduler_metrics.csv"
COMPARISON_FILE = DATA_DIR / "scheduler_comparison.csv"


@st.cache_data
def load_data(details_path, metrics_path, comparison_path):
    required = [
        Path(details_path),
        Path(metrics_path),
        Path(comparison_path),
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required dashboard files are missing:\n"
            + "\n".join(missing)
        )

    with Path(details_path).open("r", encoding="utf-8") as file:
        snapshots = json.load(file)

    metrics = pd.read_csv(metrics_path)
    comparison = pd.read_csv(comparison_path)

    return snapshots, metrics, comparison


try:
    snapshots, metrics, comparison = load_data(
        str(DETAILS_FILE),
        str(METRICS_FILE),
        str(COMPARISON_FILE),
    )
except Exception as error:
    st.error(f"Could not load dashboard data: {error}")
    st.stop()

# ---------------------------------------------------------
# Available schedulers
# ---------------------------------------------------------

if "scheduler" not in metrics.columns:
    st.error("The metrics file does not contain a scheduler column.")
    st.stop()

schedulers = sorted(
    metrics["scheduler"].dropna().unique().tolist()
)

# ---------------------------------------------------------
# Available simulation timestamps
# ---------------------------------------------------------

if "timestamp_seconds" not in metrics.columns:
    st.error("The metrics file does not contain timestamp_seconds.")
    st.stop()

timestamps = sorted(
    metrics["timestamp_seconds"].dropna().unique().tolist()
)

if not timestamps:
    st.error("No simulation timestamps are available.")
    st.stop()

if not schedulers:
    st.error("No scheduler results are available.")
    st.stop()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">🌡️ ThermoPlace</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Thermal-Aware Virtual Machine Scheduling Simulator'
    '</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Azure Public Dataset V2 workload | "
    "First-Fit vs Tabular Q-Learning | "
    "Simulation-based thermal and energy estimates"
)


# ---------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------

st.sidebar.title("Dashboard Controls")

selected_scheduler = st.sidebar.selectbox(
    "Select scheduler",
    schedulers,
)


# ---------------------------------------------------------
# Timeline playback controls
# ---------------------------------------------------------

if "timeline_index" not in st.session_state:
    st.session_state.timeline_index = 0

play_timeline = st.sidebar.checkbox(
    "▶ Play timeline",
    value=False,
)

if play_timeline:
    speed_label = st.sidebar.selectbox(
        "Playback speed",
        options=[
            "Slow (2 seconds)",
            "Normal (1 second)",
            "Fast (0.5 seconds)",
        ],
        index=1,
    )

    playback_speed = {
        "Slow (2 seconds)": 2000,
        "Normal (1 second)": 1000,
        "Fast (0.5 seconds)": 500,
    }[speed_label]


    refresh_count = st_autorefresh(
        interval=playback_speed,
        key="thermoplace_timeline_refresh",
    )

    st.session_state.timeline_index = (
        refresh_count % len(timestamps)
    )

    selected_timestamp = timestamps[
        st.session_state.timeline_index
    ]

    st.sidebar.info(
        f"Playing snapshot "
        f"{st.session_state.timeline_index + 1} "
        f"of {len(timestamps)}"
    )

else:
    selected_timestamp = st.sidebar.select_slider(
        "Simulation timestamp (seconds)",
        options=timestamps,
        value=timestamps[
            st.session_state.timeline_index
        ],
        format_func=lambda value: f"{int(value):,} sec",
    )

    st.session_state.timeline_index = timestamps.index(
        selected_timestamp
    )

show_vm_details = st.sidebar.checkbox(
    "Show VM details",
    value=True,
)

show_comparison = st.sidebar.checkbox(
    "Show scheduler comparison",
    value=True,
)


# ---------------------------------------------------------
# Snapshot selection
# ---------------------------------------------------------

selected_row = metrics[
    (metrics["scheduler"] == selected_scheduler)
    & (metrics["timestamp_seconds"] == selected_timestamp)
]

if selected_row.empty:
    st.error("No metrics found for the selected scheduler and timestamp.")
    st.stop()

row = selected_row.iloc[0]

selected_snapshot = next(
    (
        item
        for item in snapshots
        if item.get("scheduler") == selected_scheduler
        and item.get("timestamp_seconds") == selected_timestamp
    ),
    None,
)

if selected_snapshot is None:
    st.error("Detailed rack snapshot not found.")
    st.stop()


# ---------------------------------------------------------
# KPI metrics
# ---------------------------------------------------------

st.subheader("Simulation Overview")

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Active VMs",
    f"{int(row['active_vms']):,}",
)

k2.metric(
    "Placed VMs",
    f"{int(row['placed_vms_cumulative']):,}",
)

k3.metric(
    "Average Temperature",
    f"{row['average_temperature_c']:.2f} °C",
)

k4.metric(
    "Maximum Temperature",
    f"{row['maximum_temperature_c']:.2f} °C",
)

k5.metric(
    "Used Servers",
    f"{int(row['used_servers'])}",
)

k6, k7, k8, k9 = st.columns(4)

k6.metric(
    "Average CPU",
    f"{row['average_cpu_utilization_percent']:.2f}%",
)

k7.metric(
    "Average Memory",
    f"{row['average_memory_utilization_percent']:.2f}%",
)

k8.metric(
    "IT Energy",
    f"{row['interval_it_energy_kwh']:.4f} kWh",
)

k9.metric(
    "Facility Energy",
    f"{row['interval_facility_energy_kwh']:.4f} kWh",
)


# ---------------------------------------------------------
# Rack and server visualization
# ---------------------------------------------------------

st.divider()
st.subheader("Data Centre Rack Visualization")

rack_states = selected_snapshot["rack_states"]

for rack_index in range(0, len(rack_states), 2):
    rack_columns = st.columns(
        min(2, len(rack_states) - rack_index)
    )

    for column_index, rack in enumerate(
        rack_states[rack_index:rack_index + 2]
    ):
        with rack_columns[column_index]:
            st.markdown(
                f"### 🗄️ {rack['rack_id']}"
            )

            st.caption(
                f"Ambient: {rack['ambient_temperature_c']:.1f} °C | "
                f"Inlet: {rack['inlet_temperature_c']:.1f} °C"
            )

            for server in rack["servers"]:
                temperature = server["temperature_c"]
                zone = server["thermal_zone"].upper()

                if zone == "HOT":
                    color = "#DC2626"
                elif zone == "WARM":
                    color = "#D97706"
                else:
                    color = "#16A34A"

                with st.container(border=True):
                    st.markdown(
                        f"**{server['server_id']}** "
                        f"— <span style='color:{color};font-weight:700'>"
                        f"{zone}</span>",
                        unsafe_allow_html=True,
                    )

                    st.metric(
                        "Temperature",
                        f"{temperature:.2f} °C",
                    )

                    cpu_col, memory_col = st.columns(2)

                    cpu_col.metric(
                        "CPU",
                        f"{server['cpu_utilization_percent']:.1f}%",
                    )

                    memory_col.metric(
                        "Memory",
                        f"{server['memory_utilization_percent']:.1f}%",
                    )

                    st.progress(
                        min(
                            max(
                                server["cpu_utilization_percent"] / 100,
                                0.0,
                            ),
                            1.0,
                        ),
                        text="CPU utilization",
                    )

                    st.progress(
                        min(
                            max(
                                server["memory_utilization_percent"] / 100,
                                0.0,
                            ),
                            1.0,
                        ),
                        text="Memory utilization",
                    )

                    st.caption(
                        f"Power: {server['power_state']} | "
                        f"vCPU: {server['allocated_vcpus']}/"
                        f"{server['total_vcpus']} | "
                        f"Memory: {server['allocated_memory_gb']}/"
                        f"{server['total_memory_gb']} GB"
                    )

                    vm_list = server.get("vms", [])

                    if show_vm_details:
                        with st.expander(
                            f"VM details ({len(vm_list)})"
                        ):
                            if vm_list:
                                vm_df = pd.DataFrame(vm_list)
                                st.dataframe(
                                    vm_df,
                                    width="stretch",
                                    hide_index=True,
                                )
                            else:
                                st.write("No VMs assigned to this server.")


# ---------------------------------------------------------
# Temperature distribution
# ---------------------------------------------------------

st.divider()
st.subheader("Server Temperature Distribution")

temperature_records = []

for rack in rack_states:
    for server in rack["servers"]:
        temperature_records.append(
            {
                "Rack": rack["rack_id"],
                "Server": server["server_id"],
                "Temperature (°C)": server["temperature_c"],
                "Thermal Zone": server["thermal_zone"],
            }
        )

temperature_df = pd.DataFrame(temperature_records)

if not temperature_df.empty:
    fig = px.bar(
        temperature_df,
        x="Server",
        y="Temperature (°C)",
        color="Thermal Zone",
        hover_data=["Rack"],
        title="Temperature of Individual Servers",
    )

    fig.update_layout(
        xaxis_title="Server",
        yaxis_title="Temperature (°C)",
    )

    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------
# Timeline analysis
# ---------------------------------------------------------

st.divider()
st.subheader("Scheduler Timeline")

scheduler_history = metrics[
    metrics["scheduler"] == selected_scheduler
].sort_values("timestamp_seconds")

left, right = st.columns(2)

with left:
    fig = px.line(
        scheduler_history,
        x="timestamp_seconds",
        y="average_temperature_c",
        title="Average Server Temperature",
        markers=True,
    )
    fig.update_layout(
        xaxis_title="Timestamp (seconds)",
        yaxis_title="Temperature (°C)",
    )
    st.plotly_chart(fig, width="stretch")

with right:
    fig = px.line(
        scheduler_history,
        x="timestamp_seconds",
        y="interval_facility_energy_kwh",
        title="Facility Energy per Interval",
        markers=True,
    )
    fig.update_layout(
        xaxis_title="Timestamp (seconds)",
        yaxis_title="Energy (kWh)",
    )
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------
# Scheduler comparison
# ---------------------------------------------------------

if show_comparison:
    st.divider()
    st.subheader("First-Fit vs Q-Learning Comparison")

    comparison_metrics = [
        (
            "average_temperature_c",
            "Average Temperature (°C)",
        ),
        (
            "maximum_temperature_c",
            "Maximum Temperature (°C)",
        ),
        (
            "average_cpu_utilization_percent",
            "Average CPU Utilization (%)",
        ),
        (
            "average_memory_utilization_percent",
            "Average Memory Utilization (%)",
        ),
        (
            "interval_facility_energy_kwh",
            "Facility Energy per Interval (kWh)",
        ),
    ]

    available = [
        (column, label)
        for column, label in comparison_metrics
        if column in metrics.columns
    ]

    for column, label in available:
        fig = px.line(
            metrics.sort_values("timestamp_seconds"),
            x="timestamp_seconds",
            y=column,
            color="scheduler",
            title=label,
            markers=True,
        )

        fig.update_layout(
            xaxis_title="Timestamp (seconds)",
            yaxis_title=label,
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Overall comparison")

    if not comparison.empty:
        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("The overall comparison file contains no rows.")


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "ThermoPlace | Results are from a controlled simulation. "
    "Thermal behavior and facility energy are estimates, not "
    "measurements from physical Azure data-centre servers."
)
