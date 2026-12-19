#!/bin/zsh
# usage: polyglot_bench.sh LAUNCHER LABEL [exercise ...]
# Aider polyglot benchmark, Python exercises, solved by Claude Code as an agent task; judged with the pristine tests.
setopt nullglob
SRC=$HOME/bench/polyglot/src/python/exercises/practice
LAUNCHER=$1; LABEL=$2; shift 2
OUT=$HOME/bench/polyglot/results-$LABEL.tsv
WORK=$HOME/bench/polyglot/work/$LABEL
LIMIT=${LIMIT:-900}
exercises=("$@"); (( ${#exercises} )) || exercises=($(ls $SRC))
mkdir -p $WORK; : > $OUT
pass=0; tot=0; n=0
for ex in $exercises; do
  W=$WORK/$ex; rm -rf $W; mkdir -p $W
  cp -R $SRC/$ex/. $W/; rm -rf $W/.meta
  sol=$(python3 -c "import json;print(' '.join(json.load(open('$SRC/$ex/.meta/config.json'))['files']['solution']))")
  tests=$(python3 -c "import json;print(' '.join(json.load(open('$SRC/$ex/.meta/config.json'))['files']['test']))")
  docs=".docs/instructions.md"; [ -f $W/.docs/instructions.append.md ] && docs="$docs and .docs/instructions.append.md"
  P="Solve this exercise: read $docs, then implement it in $sol so that the tests in $tests pass. Do not change the tests. Run 'python3 -m pytest -q' to check your work, and fix failures until all tests pass."
  cd $W
  s=$(date +%s); perl -e 'alarm shift; exec @ARGV' $LIMIT $LAUNCHER -p "$P" --dangerously-skip-permissions < /dev/null > agent.log 2>&1; e=$(( $(date +%s) - s ))
  for t in ${=tests}; do cp $SRC/$ex/$t $W/$t; done
  if perl -e 'alarm shift; exec @ARGV' 120 python3 -m pytest -q -x $W > judge.log 2>&1; then r=PASS; pass=$((pass+1)); else r=FAIL; fi
  tot=$((tot+e)); n=$((n+1))
  printf "%s\t%s\t%d\n" $ex $r $e >> $OUT
done
echo "$LABEL: $pass/$n passed, ${tot}s total"
