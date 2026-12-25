`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company:
// Engineer:
//
// Create Date: 29.06.2026 17:56:08
// Design Name:
// Module Name: input_buffer
// Project Name:
// Target Devices:
// Tool Versions:
// Description:
//
// Dependencies:
//
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
//
//////////////////////////////////////////////////////////////////////////////////

module input_buffer
#(
    parameter DATA_WIDTH = 8,
    parameter DEPTH = 25664
)
(
    input wire clk,
    input wire we,
    input wire [$clog2(DEPTH)-1:0] addr,
    input wire signed [DATA_WIDTH-1:0] din,
    output reg signed [DATA_WIDTH-1:0] dout
);

reg signed [DATA_WIDTH-1:0] mem [0:DEPTH-1];

always @(posedge clk)
begin

    if(we)
        mem[addr] <= din;

    dout <= mem[addr];

end

endmodule
