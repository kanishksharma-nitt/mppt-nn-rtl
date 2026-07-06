// Fully-connected layer, Q2.8 in/out. Weights row-major in WFILE, biases in
// BFILE ($readmemh). acc is Q4.16; result is >>>8 with saturation to 10 bits.
`default_nettype none
module dense_layer #(
    parameter N_IN  = 2,
    parameter N_OUT = 4,
    parameter WFILE = "weights.mem",
    parameter BFILE = "biases.mem"
) (
    input  wire [N_IN*10-1:0]  in_flat,
    output reg  [N_OUT*10-1:0] out_flat
);
  reg signed [9:0] w [0:N_OUT*N_IN-1];
  reg signed [9:0] b [0:N_OUT-1];
  initial begin
    $readmemh(WFILE, w);
    $readmemh(BFILE, b);
  end

  integer i, j;
  reg signed [19:0] prod;
  reg signed [23:0] acc;
  reg signed [23:0] shifted;
  always @* begin
    for (i = 0; i < N_OUT; i = i + 1) begin
      acc = {{6{b[i][9]}}, b[i], 8'b0};
      for (j = 0; j < N_IN; j = j + 1) begin
        prod = $signed(in_flat[j*10 +: 10]) * w[i*N_IN + j];
        acc  = acc + {{4{prod[19]}}, prod};
      end
      shifted = acc >>> 8;
      if (shifted > 24'sd511)
        out_flat[i*10 +: 10] = 10'b01_1111_1111;
      else if (shifted < -24'sd512)
        out_flat[i*10 +: 10] = 10'b10_0000_0000;
      else
        out_flat[i*10 +: 10] = shifted[9:0];
    end
  end
endmodule
`default_nettype wire
