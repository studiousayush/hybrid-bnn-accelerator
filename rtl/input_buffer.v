`timescale 1ns/1ps
// Synchronous single-port input feature buffer. Read and write share an address;
// when both are asserted for one address, dout receives the old stored value.
module input_buffer #(
    parameter DATA_WIDTH = 16,
    parameter DEPTH = 25664,
    parameter ADDR_WIDTH = (DEPTH <= 1) ? 1 : $clog2(DEPTH)
) (
    input wire clk,
    input wire we,
    input wire [ADDR_WIDTH-1:0] addr,
    input wire signed [DATA_WIDTH-1:0] din,
    output reg signed [DATA_WIDTH-1:0] dout
);
    reg signed [DATA_WIDTH-1:0] mem [0:DEPTH-1];
    integer i;

    initial begin
        dout = 0;
        for (i=0; i<DEPTH; i=i+1) mem[i] = 0;
    end

    always @(posedge clk) begin
        if (addr < DEPTH) begin
            if (we) mem[addr] <= din;
            dout <= mem[addr];
        end else begin
            dout <= 0;
        end
    end
endmodule
