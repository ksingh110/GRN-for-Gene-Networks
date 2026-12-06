#!/bin/bash

set -u

echo "========================================"
echo "GRN OSCILLATOR EXPERIMENTS"
echo "Started: $(date)"
echo "========================================"

echo ""
echo "=== 1/7: ALL GATES ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR

echo ""
echo "=== 2/7: EXCLUDE EQ ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates EQ

echo ""
echo "=== 3/7: EXCLUDE NOR ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates NOR

echo ""
echo "=== 4/7: EXCLUDE XOR ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates XOR

echo ""
echo "=== 5/7: EXCLUDE AND ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates AND

echo ""
echo "=== 6/7: EXCLUDE OR ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates OR

echo ""
echo "=== 7/7: SINGLE-INPUT ONLY ==="
python src/cli.py --trials 100 --target-pattern OSCILLATOR --exclude-logic-gates AND OR NOR NAND XOR EQ

echo ""
echo "========================================"
echo "ALL 700 TRIALS COMPLETE"
echo "Finished: $(date)"
echo "========================================"


