//=============================================================================
// bram_sdp.v
// Generic simple-dual-port synchronous RAM. Infers Block RAM on
// Xilinx/Intel/Lattice flows. Used for:
//   - input/output feature-map storage between layers
//   - weight / bias / BN-fold coefficient ROMs (loaded via port A, read port B)
//=============================================================================
module bram_sdp #(
    parameter DATA_W  = 16,
    parameter DEPTH   = 1024,
    parameter ADDR_W  = 10,
    parameter INIT_FILE = ""          // optional $readmemh file (weights)
)(
    input                       clk,

    // write port
    input                       wr_en,
    input      [ADDR_W-1:0]     wr_addr,
    input      [DATA_W-1:0]     wr_data,

    // read port
    input                       rd_en,
    input      [ADDR_W-1:0]     rd_addr,
    output reg [DATA_W-1:0]     rd_data
);

    reg [DATA_W-1:0] mem [0:DEPTH-1];

    generate
        if (INIT_FILE != "") begin : init_rom
            initial $readmemh(INIT_FILE, mem);
        end
    endgenerate

    always @(posedge clk) begin
        if (wr_en)
            mem[wr_addr] <= wr_data;
    end

    always @(posedge clk) begin
        if (rd_en)
            rd_data <= mem[rd_addr];
    end

endmodule