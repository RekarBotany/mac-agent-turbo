#!/bin/zsh
# usage: explore_bench.sh ROUNDS LABEL=LAUNCHER [LABEL=LAUNCHER ...]
# REPO: a copy of the oMLX source with this repo's patches applied (the installer's checkout without .venv);
# the answers below live in it. Example: explore_bench.sh 2 all-glimmer=$HOME/claude-glimmer-all split=$HOME/.local/bin/claude-glimmer
# Five read-only codebase questions on a copy of the oMLX source, each asking Claude Code to search with
# Explore subagents. Launchers alternate per task (order flips each round). Prints seconds, a keyword
# check of the answer, and which models served the requests (from the oMLX log).
REPO=${REPO:-$HOME/bench/explore/omlx-src}
LOG=$HOME/.omlx/logs/server.log
OUT=${OUT:-$HOME/bench/explore/results.tsv}
ROUNDS=$1; shift
typeset -a labels launchers
for kv in "$@"; do labels+=(${kv%%=*}); launchers+=(${kv#*=}); done
typeset -A Q K
Q[t1]="Is a DFlash draft model quantized when it is loaded, and what is the default? Name the setting and the file that decides it."
K[t1]="model_settings"
Q[t2]="How does the Muse Glimmer output parser handle a tool call whose name contains a dot, such as Read.Read? Name the function and file."
K[t2]="_resolve_tool_name"
Q[t3]="How much memory does each memory_guard_tier (safe, balanced, aggressive) leave free for other apps? Name the function and file."
K[t3]="tier_reserve_bytes"
Q[t4]="On the Anthropic /v1/messages endpoint, when is enable_thinking set to false for the chat template? Name the file."
K[t4]="server.py"
Q[t5]="Which function loads a DFlash drafter and attaches it to the target model? Name the function and file."
K[t5]="load_dflash_drafter"
pre="Use the Explore agent (the Agent tool with subagent_type Explore) to search this codebase; do not search it yourself. Then answer briefly, citing file paths. Question: "
: >> $OUT
for (( r = 1; r <= ROUNDS; r++ )); do
  for t in t1 t2 t3 t4 t5; do
    idx=({1..${#labels}}); (( r % 2 == 0 )) && idx=(${(Oa)idx})
    for i in $idx; do
      cd $REPO
      n0=$(wc -l < $LOG)
      s=$(date +%s); perl -e 'alarm shift; exec @ARGV' 600 ${launchers[$i]} -p "$pre${Q[$t]}" --dangerously-skip-permissions < /dev/null > ${TMPDIR:-/tmp}/explore-$$.out 2>&1; e=$(( $(date +%s) - s ))
      ok=FAIL; grep -q -- "${K[$t]}" ${TMPDIR:-/tmp}/explore-$$.out && ok=PASS
      models=$(tail -n +$((n0 + 1)) $LOG | grep -o "Anthropic message: model=[^,]*" | sed 's/.*model=//' | sort | uniq -c | awk '{printf "%s:%s ", $2, $1}')
      printf "r%d\t%s\t%s\t%d\t%s\t%s\n" $r $t ${labels[$i]} $e $ok "$models" | tee -a $OUT
    done
  done
done
