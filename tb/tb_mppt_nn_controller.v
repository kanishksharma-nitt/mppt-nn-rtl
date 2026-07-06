// Self-checking testbench. Golden vectors ({temp[9:0], irrad[9:0], duty[7:0]}
// per line, from scripts/gen_weights.py) are checked bit-exactly against the
// controller's duty output; the PWM duty is then verified by cycle counting.
`default_nettype none
`timescale 1ns/1ps
module tb_mppt_nn_controller;
  reg        clk = 0, rst_n = 0;
  reg  [9:0] temp, irrad;
  wire       pwm_out;

  mppt_nn_controller dut (
    .clk(clk), .rst_n(rst_n), .temp(temp), .irrad(irrad), .pwm_out(pwm_out)
  );

  always #5 clk = ~clk;

  reg [31:0] vec [0:255];
  integer n, i, errors, count;
  reg [7:0] exp_duty;

  initial begin
    $dumpfile("tb_mppt_nn_controller.vcd");
    $dumpvars(0, tb_mppt_nn_controller);

    $readmemh("../test/vectors.mem", vec);
    n = 0;
    while (n < 256 && vec[n] !== 32'bx) n = n + 1;
    if (n == 0) begin
      $display("FATAL: no test vectors loaded");
      $finish;
    end

    errors = 0;
    temp = 0; irrad = 0;
    repeat (4) @(posedge clk);
    rst_n = 1;

    // duty check, bit-exact against the golden integer model
    for (i = 0; i < n; i = i + 1) begin
      temp     = vec[i][27:18];
      irrad    = vec[i][17:8];
      exp_duty = vec[i][7:0];
      #1;
      if (dut.duty !== exp_duty) begin
        errors = errors + 1;
        $display("FAIL vec %0d: temp=%0d irrad=%0d duty exp=%0d got=%0d",
                 i, temp, irrad, exp_duty, dut.duty);
      end
    end
    $display("checked %0d vectors, %0d error(s)", n, errors);

    // PWM check: with duty held constant, any 256-cycle window has exactly
    // `duty` high cycles
    temp     = vec[n-1][27:18];
    irrad    = vec[n-1][17:8];
    exp_duty = vec[n-1][7:0];
    repeat (2) @(posedge clk);
    count = 0;
    repeat (256) begin
      @(negedge clk);
      count = count + pwm_out;
    end
    if (count !== {24'b0, exp_duty}) begin
      errors = errors + 1;
      $display("FAIL pwm: expected %0d high cycles per 256, got %0d",
               exp_duty, count);
    end else begin
      $display("pwm duty verified: %0d/256 high cycles", count);
    end

    if (errors == 0) $display("TEST PASSED");
    else             $display("TEST FAILED (%0d error(s))", errors);
    $finish;
  end
endmodule
`default_nettype wire
