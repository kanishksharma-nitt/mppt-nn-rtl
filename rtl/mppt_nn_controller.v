// MPPT neural controller: temperature + irradiance -> duty cycle -> PWM.
// Network: 2 -> 4 (ReLU) -> 4 (ReLU) -> 1, all Q2.8 fixed point, combinational.
`default_nettype none
module mppt_nn_controller #(
    parameter W1 = "../weights/weights1.mem",
    parameter B1 = "../weights/biases1.mem",
    parameter W2 = "../weights/weights2.mem",
    parameter B2 = "../weights/biases2.mem",
    parameter W3 = "../weights/weights3.mem",
    parameter B3 = "../weights/biases3.mem"
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [9:0] temp,    // sensor counts, 0-600 = 0-60.0 C
    input  wire [9:0] irrad,   // W/m^2, 0-1000
    output wire       pwm_out
);
  // raw>>2 is the Q2.8 input pattern
  wire [9:0] tn = {2'b00, temp[9:2]};
  wire [9:0] gn = {2'b00, irrad[9:2]};

  wire [39:0] l1, r1, l2, r2;
  wire [9:0]  y;

  dense_layer #(.N_IN(2), .N_OUT(4), .WFILE(W1), .BFILE(B1))
    u_l1 (.in_flat({gn, tn}), .out_flat(l1));
  relu #(.N(4)) u_r1 (.in_flat(l1), .out_flat(r1));

  dense_layer #(.N_IN(4), .N_OUT(4), .WFILE(W2), .BFILE(B2))
    u_l2 (.in_flat(r1), .out_flat(l2));
  relu #(.N(4)) u_r2 (.in_flat(l2), .out_flat(r2));

  dense_layer #(.N_IN(4), .N_OUT(1), .WFILE(W3), .BFILE(B3))
    u_l3 (.in_flat(r2), .out_flat(y));

  // clamp duty to [0, 255/256]
  wire [7:0] duty = y[9] ? 8'd0 : ($signed(y) > 10'sd255) ? 8'd255 : y[7:0];

  pwm_generator u_pwm (.clk(clk), .rst_n(rst_n), .duty(duty), .pwm_out(pwm_out));
endmodule
`default_nettype wire
