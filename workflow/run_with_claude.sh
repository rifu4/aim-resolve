#!/bin/bash
# Run the aim-resolve pipeline with `base_detect.method: manual` and let headless Claude Code
# answer each detection task: snakemake runs until a detect step stops for its submission,
# then one short `claude -p` call reviews agent/<it>_task/ and writes agent/<it>_submission.json
# (the Claude process ends afterwards), and snakemake is started again. Repeats until done.
#
# usage (from anywhere; best inside tmux/screen so it survives logging out):
#   workflow/run_with_claude.sh <config.yml> <cuda_device>
#   e.g. tmux new -s agent 'workflow/run_with_claude.sh config/fast_sf.yml 0'
#
# environment (optional):
#   CLAUDE_BIN       path of the claude executable (default: `claude` on PATH, else the one
#                    shipped with the VS Code extension)
#   CLAUDE_TIMEOUT   seconds per detection task (default 3600)
#   CLAUDE_MODEL     model for the detection tasks (default: your Claude Code default)
#   THREADS          CPU threads of the pre-fit/reconstruction steps (default 16, snakemake --cores)
#   TARGET           snakemake target file(s), e.g. runs/<run>/files/6_mdl.yml to stop after a step
#                    (default: the whole run, rule all)
#
# Claude runs with --permission-mode dontAsk: it may only read files, run the detection tools
# (python -m aim_resolve.agent_detect ...) and write the one submission file. Usage counts
# against your Claude plan; if a call fails (limit, timeout, invalid submission) the wrapper
# stops and the run waits at the detect step.
set -uo pipefail

CFG=${1:?usage: $0 <config.yml> <cuda_device>}
GPU=${2:?usage: $0 <config.yml> <cuda_device>}
STEERING=$(cd "$(dirname "$0")" && pwd)
cd "$STEERING"

PIXI=~/.pixi/bin/pixi
PY=$(cd .. && pwd)/.pixi/envs/default/bin/python
CLAUDE_BIN=${CLAUDE_BIN:-$(command -v claude || ls -d ~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude 2>/dev/null | sort -V | tail -1)}
CLAUDE_TIMEOUT=${CLAUDE_TIMEOUT:-3600}
THREADS=${THREADS:-16}
MODEL_OPT=()
[ -n "${CLAUDE_MODEL:-}" ] && MODEL_OPT=(--model "$CLAUDE_MODEL")

[ -x "$CLAUDE_BIN" ] || { echo "claude executable not found, set CLAUDE_BIN" >&2; exit 1; }
ODIR=$(cd "$STEERING" && "$PY" -c "from aim_resolve import yaml_load; print(yaml_load('$CFG')['odir'])" 2>/dev/null)
[ -n "$ODIR" ] || { echo "could not read odir from $CFG" >&2; exit 1; }
ODIR_ABS=$STEERING/$ODIR
LOG=${ODIR_ABS}_snakemake.log

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

for round in $(seq 1 50); do
    say "starting snakemake (round $round): $CFG on GPU $GPU"
    # --nolock: several runs (each with its own odir) share this working directory, and the
    # directory lock of one Snakemake process would otherwise stop the others;
    # --rerun-triggers mtime: rerun steps only for newer inputs, not for changed params or code
    # (another config file name would otherwise rerun the whole run from iteration 0)
    if "$PIXI" run snakemake --nolock --rerun-triggers mtime --cores "$THREADS" ${TARGET:-} --config file="$CFG" cuda_device="$GPU" threads="$THREADS" >> "$LOG" 2>&1; then
        say "pipeline finished"
        exit 0
    fi

    # find the detection task waiting for the agent. Detection over several iterations (base_agent.history,
    # task.md asks for {it}_submission_blind.json): phase 1 writes the blind submission; if the detect step
    # then finds disagreements with the previous iterations it writes diff.md, and phase 2 (same Claude
    # session, --resume) writes the final submission. Otherwise one phase writes the final submission.
    pending=""
    for t in "$ODIR_ABS"/agent/*_task; do
        [ -f "$t/task.md" ] || continue
        it=$(basename "$t" _task)
        [ -f "$ODIR_ABS/agent/${it}_submission.json" ] && continue
        blind=$ODIR_ABS/agent/${it}_submission_blind.json
        if grep -q "${it}_submission_blind.json" "$t/task.md"; then
            if [ ! -f "$blind" ]; then
                pending=$it; task_dir=$t; phase=1; SUB=$blind
            elif [ -f "$t/diff.md" ] && [ "$t/diff.md" -nt "$blind" ]; then
                pending=$it; task_dir=$t; phase=2; SUB=$ODIR_ABS/agent/${it}_submission.json
            fi
        else
            pending=$it; task_dir=$t; phase=0; SUB=$ODIR_ABS/agent/${it}_submission.json
        fi
    done
    if [ -z "$pending" ]; then
        say "snakemake failed and no detection task is waiting: see $LOG (stopping)"
        exit 1
    fi

    REC=$ODIR_ABS/files/$((pending - 1))_rec.pkl
    COMP=$ODIR_ABS/files/$((pending - 2))_rec_components.npz
    CLOG=$task_dir/claude.log
    say "detection task $pending waiting (phase $phase): running claude -p (log: $CLOG)"

    TOOLS="Tools: run them exactly in this form (the full python path is required), and write all images
into $task_dir/:
  $PY -m aim_resolve.agent_detect sheet $REC --ids ID ID ... --out $task_dir/sheet_N.png
  $PY -m aim_resolve.agent_detect view $REC --box I0 I1 J0 J1 [--scale residual] --out $task_dir/zoom_N.png
  $PY -m aim_resolve.agent_detect peaks $REC --box I0 I1 J0 J1 --min-rel-flux 0.001 [--peak-contrast C] [--n-max N]
  $PY -m aim_resolve.agent_detect stats $REC --box I0 I1 J0 J1
  $PY -m aim_resolve.agent_detect components $COMP [--prefix PREFIX ...] --out $task_dir/comp_N.png
(components: the fitted components of the previous reconstruction, if that file exists)
Keep all options of the commands in task.md exactly as given there (--n-orders, --min-contrast, --merge-dist and,
if present, --faint-contrast, --residual and --residual-sigma: without them the candidate ids do not match). No pipes,
redirections or other commands: they are not permitted (filter with --peak-contrast and --n-max instead)."

    if [ "$phase" = 2 ]; then
        PROMPT="Phase 2 of the detection of iteration $pending: your blind submission
($ODIR_ABS/agent/${pending}_submission_blind.json) was compared with the previous iterations.
Read $task_dir/diff.md and look at every image in $task_dir/diff/ with the Read tool. Decide every
disagreement from the evidence (zoom in with the tools where needed): keep the blind decision, take
the previous one, or something new; if the evidence is unclear, keep the blind decision. Follow the
instructions in diff.md.

$TOOLS

Write the final submission (all fields of the blind one, changed where you decided so, plus
'changes' with one entry per disagreement and optionally 'keep_type') as JSON with the Write tool to:
  $SUB
That file is the only file you may write. End with a short summary of your decisions."
    else
        PROMPT="You are the source detection agent of the aim-resolve pipeline. Work fully autonomously,
nobody can answer questions.

Read the task description $task_dir/task.md and the overview image $task_dir/overview.png
(the reconstruction is $REC). Follow the instructions in task.md exactly: decide the extended
objects (bounding boxes), review ALL compact candidates (accept/reject), decide the lobe groups,
scan the whole field for missed compact sources with peaks, and add the ones you see.

$TOOLS
Review the candidates with contact sheets of up to 40 ids each, then look at the images with the
Read tool.

Finally write the submission as JSON (schema in task.md, fields objects, groups, compact_ids,
extra_compact and the further fields of the schema, if any, with short notes) with the Write tool to:
  $SUB
That file is the only file you may write. End with a short summary of your decisions
(objects, number of accepted/rejected candidates, groups, borderline cases)."
    fi

    # phase 2 continues the session of phase 1 (it still has the images it looked at)
    RESUME=()
    if [ "$phase" = 2 ] && [ -s "$task_dir/session_id" ]; then
        RESUME=(--resume "$(cat "$task_dir/session_id")")
    fi
    OUT=$task_dir/claude_phase${phase}.json

    # run claude without the environment of an outer Claude Code session (if any)
    unset_vars=$(env | grep -oE '^CLAUDE[A-Z_]*' | sed 's/^/-u /' | tr '\n' ' ')
    run_claude() {
        # shellcheck disable=SC2086
        # the detection tools only render images: on the CPU (JAX would reserve 75 % of a GPU per call)
        env $unset_vars JAX_PLATFORMS=cpu timeout "$CLAUDE_TIMEOUT" "$CLAUDE_BIN" -p "$PROMPT" "${MODEL_OPT[@]}" \
            "$@" --output-format json \
            --permission-mode dontAsk \
            --add-dir "$ODIR_ABS" \
            --allowedTools "Read" "Glob" "Grep" \
                "Bash($PY -m aim_resolve.agent_detect *)" \
                "Edit(/$SUB)" \
            > "$OUT" 2>&1 < /dev/null
    }
    run_claude "${RESUME[@]}"
    rc=$?
    if [ "$phase" = 2 ] && [ ${#RESUME[@]} -gt 0 ] && { [ $rc -ne 0 ] || [ ! -f "$SUB" ]; }; then
        say "phase 2 could not resume the session of phase 1 (exit code $rc): new session"
        PROMPT="$PROMPT

You did not see this task before: first read $task_dir/task.md and your blind submission."
        run_claude
        rc=$?
    fi
    # the summary of the agent to claude.log, the session id for phase 2
    "$PY" - "$OUT" "$CLOG" "$task_dir/session_id" "$phase" <<'EOF'
import json, sys
out, log, sid, phase = sys.argv[1:]
txt = open(out).read()
try:
    res = json.loads(txt)
    text, session = res.get("result", ""), res.get("session_id", "")
except json.JSONDecodeError:
    text, session = txt, ""
with open(log, "a" if phase == "2" else "w") as f:
    f.write(f"--- phase {phase} ---\n{text}\n")
if session and phase != "2":
    open(sid, "w").write(session)
EOF
    say "claude finished with exit code $rc"
    if [ $rc -ne 0 ] || [ ! -f "$SUB" ]; then
        say "no submission written for task $pending, phase $phase (see $CLOG, $OUT); stopping, the run waits at detect step $pending"
        exit 1
    fi
done
say "too many rounds, stopping"
exit 1
