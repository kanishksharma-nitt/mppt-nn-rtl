# Targets: run (default), build, lint, weights, clean. Run from sim/.
.DEFAULT_GOAL := run

TOP = tb_mppt_nn_controller
VVP = sim.vvp

build:
	iverilog -g2012 -Wall -s $(TOP) -o $(VVP) -f files.f

run: build
	@out=$$(vvp $(VVP)); \
	echo "$$out"; \
	echo "$$out" | grep -q "TEST PASSED"

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSED \
	  --top-module mppt_nn_controller \
	  ../rtl/dense_layer.v ../rtl/relu.v ../rtl/pwm_generator.v \
	  ../rtl/mppt_nn_controller.v

# retrain + regenerate weights/*.mem and test/vectors.mem (python3, stdlib only)
weights:
	cd .. && python3 scripts/gen_weights.py

clean:
	rm -f $(VVP) *.vcd
