import os
from pathlib import Path

from utils.benchmark_utils import (configure_environment, load_market_series, load_means,
                                   plot_grid, process_outputs)


def activate_virtualenv():
    venv_path = os.path.join(os.getcwd(), "venv")
    if os.path.exists(venv_path):
        activate_script = os.path.join(venv_path, "bin", "activate_this.py")
        with open(activate_script) as f:
            exec(f.read(), {"__file__": activate_script})


def run_simulation(config_json_file="config.json", parallel_runs=None, seed=None):
    """Runs the simulation. The runs of each scenario are executed in
    parallel_runs processes (1: serial), with the same observation files as
    the serial execution with the same seed. parallel_runs and seed None:
    the "parallel_runs" and "seed" of the simulation_parameters in
    models/model.json. Without a seed, ABMEcoSim draws one and prints it."""
    import ABMEcoSim

    print("Current directory:", os.getcwd())
    app_dir = os.getcwd()
    benchmark_sim = ABMEcoSim.Simulation(
        app_dir,
        config_json_file,
        clean_run=True,
        seed=seed,
    )
    benchmark_sim.execute_simulation(parallel_runs=parallel_runs)
    return benchmark_sim


def main():
    input_dir = Path("runs")
    output_dir = Path("results")

    configure_environment()
    activate_virtualenv()
    benchmark_sim = run_simulation()
    process_outputs(input_dir, output_dir, sim=benchmark_sim)
    for agent_type, agent_means in load_means(output_dir).items():
        plot_grid(agent_means, agent_type, ncol=4)
    for space_name, series in load_market_series(output_dir).items():
        plot_grid(series, space_name, ncol=4)


if __name__ == "__main__":
    main()