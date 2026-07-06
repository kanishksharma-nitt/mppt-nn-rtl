// ReLU: zero out negative Q2.8 values.
`default_nettype none
module relu #(
    parameter N = 4
) (
    input  wire [N*10-1:0] in_flat,
    output reg  [N*10-1:0] out_flat
);
  integer i;
  always @* begin
    for (i = 0; i < N; i = i + 1)
      out_flat[i*10 +: 10] = in_flat[i*10 + 9] ? 10'b0 : in_flat[i*10 +: 10];
  end
endmodule
`default_nettype wire
