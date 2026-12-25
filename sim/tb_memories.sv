`timescale 1ns/1ps
module tb_memories;
    reg clk=0; always #5 clk=~clk;
    reg wr_en=0, rd_en=0;
    reg [2:0] wr_addr=0, rd_addr=0;
    reg [7:0] wr_data=0;
    wire [7:0] rd_data;
    bram_sdp #(.DATA_W(8),.DEPTH(5),.ADDR_W(3)) dut (
        .clk(clk),.wr_en(wr_en),.wr_addr(wr_addr),.wr_data(wr_data),
        .rd_en(rd_en),.rd_addr(rd_addr),.rd_data(rd_data)
    );

    reg ib_we=0;
    reg [2:0] ib_addr=0;
    reg signed [15:0] ib_din=0;
    wire signed [15:0] ib_dout;
    input_buffer #(.DATA_WIDTH(16),.DEPTH(5),.ADDR_WIDTH(3)) ib (
        .clk(clk),.we(ib_we),.addr(ib_addr),.din(ib_din),.dout(ib_dout)
    );

    initial begin
        @(negedge clk); wr_en=1; wr_addr=3; wr_data=8'hA5;
        ib_we=1; ib_addr=3; ib_din=-16'sd1234;
        @(negedge clk); wr_en=0; rd_en=1; rd_addr=3; ib_we=0;
        @(negedge clk);
        if (rd_data !== 8'hA5) $fatal(1,"RAM readback failed: %h",rd_data);
        if (ib_dout !== -16'sd1234) $fatal(1,"input buffer readback failed: %0d",ib_dout);
        rd_addr=7; ib_addr=7;
        @(negedge clk);
        if (rd_data !== 8'hA5) $fatal(1,"RAM should hold output when read disabled");
        if (ib_dout !== 0) $fatal(1,"input buffer should return zero out of range");
        $display("PASS: synchronous RAM and input buffer");
        $finish;
    end
endmodule
