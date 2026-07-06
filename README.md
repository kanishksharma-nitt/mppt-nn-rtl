# Neural-network MPPT controller (RTL)

A fixed-point neural network in synthesizable Verilog that does maximum power
point tracking for a PV system. It maps temperature and irradiance readings to
the duty cycle of a boost converter through a small dense/ReLU network and
drives a PWM output. CI checks it against bit-exact golden vectors.

![CI](https://github.com/kanishksharma-nitt/mppt-nn-rtl/actions/workflows/ci.yml/badge.svg)

## Demo

The bit-exact duty + PWM regression, the train/quantize pipeline (3.26 LSB worst-case
vs the reference model), and Verilator lint.

![runs](assets/MPPT_1.png)

Combinational inference in GTKWave: `duty` follows the temp/irrad steps in the same
cycle, and `pwm_out` tracks duty/256.

![waves](assets/MPPT_2.png)

## How it works

```
temp[9:0]  ─┐                ┌────────┐   ┌──────┐   ┌────────┐   ┌──────┐   ┌────────┐  duty   ┌─────┐
            ├─ normalize ──▶ │ dense  │──▶│ ReLU │──▶│ dense  │──▶│ ReLU │──▶│ dense  │────────▶│ PWM │──▶ pwm_out
irrad[9:0] ─┘   (>>2)        │ 2 -> 4 │   └──────┘   │ 4 -> 4 │   └──────┘   │ 4 -> 1 │  clamp  └─────┘
                             └────────┘              └────────┘              └────────┘
```

Fixed point: everything is signed 10-bit Q2.8 (8 fraction bits, range −2.0 to
+1.996). Dense layers accumulate in Q4.16 (24-bit), shift back with `>>> 8`,
and saturate to 10 bits.

Inputs: `temp` (sensor counts, 0-600 = 0-60.0 °C) and `irrad` (0-1000 W/m²).
`raw >> 2` is the Q2.8 input pattern, and the training script uses the same
normalization.

Inference is combinational, so the duty cycle follows an input change within
the same cycle. Only the PWM stage is clocked (8-bit counter compare,
`duty`/256 high time).

Weights live in `weights/*.mem`, loaded with `$readmemh`. The output layer is
the same `dense_layer` with `N_OUT=1`.

## Weights

`scripts/gen_weights.py` (python3, stdlib only) fits the 2-4-4-1 network to a
reference PV model (`duty = 1 − Vmpp(T, G)/Vout` for a boost converter, with
`Vmpp` varying linearly in temperature and logarithmically in irradiance),
then quantizes to Q2.8 and writes the `.mem` files. The quantized network
matches the reference model within 3.3 LSB (about 1.3% duty) worst-case over
the full input grid, and sub-LSB on average.

The script also emits `test/vectors.mem`: golden input/output pairs computed
with the same integer arithmetic as the RTL, so the testbench comparison is
bit-exact.

## Layout

```
mppt-nn-rtl/
├── rtl/
│   ├── mppt_nn_controller.v   # top: normalize -> network -> clamp -> PWM
│   ├── dense_layer.v          # parameterized fully-connected layer
│   ├── relu.v
│   └── pwm_generator.v
├── weights/*.mem              # quantized weights/biases (Q2.8)
├── test/vectors.mem           # golden vectors {temp, irrad, duty}
├── tb/tb_mppt_nn_controller.v # self-checking testbench
├── scripts/gen_weights.py     # PV model + training + quantization
└── sim/Makefile
```

## Running it

```bash
cd sim
make            # build + run, expects "TEST PASSED"
make lint       # Verilator lint
make weights    # retrain + regenerate weights and golden vectors
```

## Verification

The testbench drives every golden vector and compares the controller's duty
output bit-for-bit against the integer reference model, then holds one vector
and counts PWM high cycles over a full counter period to confirm the output
duty. Verilator (`-Wall`) lints all RTL.
