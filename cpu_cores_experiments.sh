
#!/bin/bash

set -u

echo "========================================"
echo "GRN CPU WORKER EXPERIMENTS"
echo "Started: $(date)"
echo "========================================"

echo ""
echo "=== 1 Core ==="
python3 src/cli.py --workers 1 --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates NONE  --no-refine 

echo ""
echo "=== 2 Core ==="
python3 src/cli.py --workers 2 --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates NONE  --no-refine 


echo ""
echo "=== 4 Core ==="
python3 src/cli.py --workers 4 --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates NONE  --no-refine 


echo ""
echo "=== 6 Core ==="
python3 src/cli.py --workers 6 --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates NONE  --no-refine 


echo ""
echo "=== 8 Core ==="
python3 src/cli.py --workers 8 --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates NONE  --no-refine 

echo ""
echo "========================================"
echo "ALL Tests done TIMING RUNS COMPLETE"
echo "Finished: $(date)"
echo "========================================"
