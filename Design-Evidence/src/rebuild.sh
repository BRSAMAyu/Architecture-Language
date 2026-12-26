#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p results
for step in gundlach compose extract xl controls check mechanism align archive verify
do
  echo "Running $step"
  python "src/$step.py"
done
