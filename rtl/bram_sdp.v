`timescale 1ns/1ps
// Synchronous simple-dual-port RAM with write-first behavior only on the
// separate write port and registered, read-first data on the read port.
module bram_sdp #(
    parameter DATA_W = 16,
    parameter DEPTH = 1024,
    parameter ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH),
    parameter INIT_FILE = ""
) (
    input wire clk,
    input wire wr_en,
    input wire [ADDR_W-1:0] wr_addr,
    input wire [DATA_W-1:0] wr_data,
    input wire rd_en,
    input wire [ADDR_W-1:0] rd_addr,
    output reg [DATA_W-1:0] rd_data
);
    reg [DATA_W-1:0] mem [0:DEPTH-1];
    integer i;

    initial begin
        if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
        else for (i=0; i<DEPTH; i=i+1) mem[i] = {DATA_W{1'b0}};
    end

    always @(posedge clk) begin
        if (wr_en && wr_addr < DEPTH) mem[wr_addr] <= wr_data;
        if (rd_en && rd_addr < DEPTH) rd_data <= mem[rd_addr];
    end
endmodule
