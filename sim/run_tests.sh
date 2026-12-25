#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 tools/make_fixture.py
iverilog -g2012 -s tb_memories -o /tmp/bnn_mem_tb rtl/bram_sdp.v rtl/input_buffer.v sim/tb_memories.sv
vvp /tmp/bnn_mem_tb
iverilog -g2012 -s tb_bnn_accel_top -o /tmp/bnn_accel_tb rtl/bnn_accel_top.sv sim/tb_bnn_accel_top.sv
vvp /tmp/bnn_accel_tb
