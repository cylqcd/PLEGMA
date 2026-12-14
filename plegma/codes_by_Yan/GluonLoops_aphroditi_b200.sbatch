#!/usr/bin/env bash
#SBATCH --account=qcd
#SBATCH --partition=b200
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

# Compute gluon loops on Aphroditi B200. See GluonLoops.cu for build instructions.

# 1. Set the ensemble and gauge directory. Adjust the other settings as needed.
ensemble=B64                             # Job label and output folder
gauge_dir="/nvme/scratch/cy22yl1/b64_gluon_766"

# Measurements
max_n2=64                                # Cut on nx^2 + ny^2 + nz^2 (one of each +/- pair)
rho=0.129                                # 4D stout smearing coefficient
stout_steps=5,7,10,13,15,20,25,30        # Measure after these cumulative steps

# Each configuration is split in time across all GPUs in its job.
gpus_per_job=1                           # Total GPUs per configuration
nodes_per_job=1                          # Split GPUs evenly (up to 8 per Aphroditi node)
configs_per_job=40                       # Sequential gauges per production job

# Aphroditi paths. Change only for a different output layout or build.
run_dir="/onyx/qdata/$USER/run/09_gravitationalFFs/$ensemble/gluon_loops"
config_list="$run_dir/configs.txt"
executable="/nvme/h/cy22yl1/code/PLEGMA/build/plegma-hip_compile_Yan-b200/plegma/codes_by_Yan/GluonLoops"

# 2. List one gauge file per line in $run_dir/configs.txt.
# Use paths relative to gauge_dir, e.g. rep0/conf.0500.
# All gauges in a job must have the same dimensions and be visible on every node.

# 3. Choose one command from this directory.
#   bash GluonLoops_aphroditi_b200.sbatch --test      # First gauge only, with the same measurements
#   bash GluonLoops_aphroditi_b200.sbatch --submit    # Full list, with concurrency managed by Slurm
#
# The full run includes the first gauge again. Test files stay separate.
# --submit stops before scheduling if any listed output already exists.
# Keep configs.txt fixed while jobs run. For retries, check partial files
# and list only the gauges still to run.
#
# Output under run_dir (10 clover EMT components, 1055 momenta for B64 at max_n2=64)
#   data/rep0/conf.0500.h5              mirrors each path in configs.txt
#   logs/slurm-<array ID>_<task ID>.log  one log per job
# Each --test creates test.YYYY-MM-DD_HH-MM-SS.sss/ with its own data/ and logs/.
# The timestamp uses Aphroditi local time at submission, including milliseconds.
# From the run directory, count unique completed configurations with
#   awk '/^FINISHED / {print $2}' logs/slurm-*.log | sort -u | wc -l

# ---- Job submission and execution -------------------------------------------

set -eo pipefail

if ((nodes_per_job < 1 || gpus_per_job < 1 || gpus_per_job % nodes_per_job != 0)); then
    echo "Choose a positive GPU count divisible by the number of nodes." >&2
    exit 1
fi
gpus_per_node=$((gpus_per_job / nodes_per_job))
if ((gpus_per_node > 8)); then
    echo "Aphroditi has 8 B200s per node. Request more nodes or fewer GPUs." >&2
    exit 1
fi

if [[ ! -x "$executable" ]]; then
    printf 'Build GluonLoops first. Executable not found at %s\n' "$executable" >&2
    exit 1
fi
mapfile -t configs < "$config_list"
if ((${#configs[@]} == 0)); then
    printf 'The configuration list is empty: %s\n' "$config_list" >&2
    exit 1
fi

# Submit once. Pass the output directory and batch size to each array task.
if [[ -z ${SLURM_ARRAY_TASK_ID:-} ]]; then
    case "$*" in
        --test)
            configs_per_job=1
            last_task=0
            run_dir="$run_dir/test.$(date +%Y-%m-%d_%H-%M-%S.%3N)"
            mkdir -m 700 "$run_dir"
            echo "Test output in $run_dir"
            ;;
        --submit)
            existing=()
            for gauge in "${configs[@]}"; do
                output="$run_dir/data/$gauge.h5"
                if [[ -e "$output" || -L "$output" ]]; then
                    existing+=("$gauge.h5")
                fi
            done
            if ((${#existing[@]})); then
                printf 'Found %d existing outputs under %s/data\n' "${#existing[@]}" "$run_dir" >&2
                printf '    %s\n' "${existing[@]}" >&2
                echo "Submission cancelled. Check $config_list and the existing files." >&2
                exit 1
            fi
            last_task=$(((${#configs[@]} - 1) / configs_per_job))
            ;;
        *)
            echo "Usage: bash GluonLoops_aphroditi_b200.sbatch --test | --submit" >&2
            exit 1
            ;;
    esac
    mkdir -p "$run_dir/logs"
    # Aphroditi requires at least 48 GiB of host memory per GPU on each node.
    exec sbatch --job-name="$ensemble-GluonLoops" --array="0-$last_task" \
        --nodes="$nodes_per_job" --ntasks="$gpus_per_job" \
        --ntasks-per-node="$gpus_per_node" --gres="gpu:$gpus_per_node" --mem="$((48 * gpus_per_node))G" \
        --output="$run_dir/logs/slurm-%A_%a.log" "$0" "$run_dir" "$configs_per_job"
fi

run_dir=${1:?Missing output directory}
configs_per_job=${2:?Missing configuration count}

# All ranks process the same list, one configuration at a time.
first=$((SLURM_ARRAY_TASK_ID * configs_per_job))
files=()
for gauge in "${configs[@]:first:configs_per_job}"; do
    input="$gauge_dir/$gauge"
    output="$run_dir/data/$gauge.h5"
    if [[ -z "$gauge" || ! -f "$input" || ! -r "$input" ]]; then
        printf 'Gauge file is missing or unreadable: %s\n' "$input" >&2
        exit 1
    fi
    # An output may have appeared while this task was queued.
    if [[ -e "$output" || -L "$output" ]]; then
        printf 'Output already exists: %s\n' "$output" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$output")"
    files+=("$gauge" "$output")
done

if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module load GCC/11.3.0 CUDA/12.9.1 OpenMPI/4.1.4-GCC-11.3.0 HDF5/1.12.2-gompi-2022a
# Use the same relative gauge names in configs.txt and the FINISHED lines.
echo "Gauge directory $gauge_dir"
cd "$gauge_dir"
exec mpirun -np "$gpus_per_job" --map-by "ppr:$gpus_per_node:node:PE=$SLURM_CPUS_PER_TASK" \
    --bind-to core "$executable" "$max_n2" "$rho" "$stout_steps" "${files[@]}"
