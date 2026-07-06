// PWM: free-running counter compare; duty/256 high time.
`default_nettype none
module pwm_generator (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] duty,
    output reg        pwm_out
);
  reg [7:0] counter;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      counter <= 8'd0;
      pwm_out <= 1'b0;
    end else begin
      counter <= counter + 8'd1;
      pwm_out <= (counter < duty);
    end
  end
endmodule
`default_nettype wire
