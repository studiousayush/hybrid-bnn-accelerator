`timescale 1ns/1ps

// Functional fixed-point reference for the notebook's HybridBNN inference graph.
// One output feature-map element is retired per cycle. Each element's full channel
// and 3x3 reduction is parallel combinational logic; see README for tradeoffs.
module bnn_accel_top #(
    parameter integer IN_H = 64,
    parameter integer IN_W = 401,
    parameter integer ADDR_W = (IN_H*IN_W <= 1) ? 1 : $clog2(IN_H*IN_W),
    parameter CONV1_W_FILE = "",
    parameter CONV1_B_FILE = "",
    parameter CONV2_S_FILE = "",
    parameter CONV2_C_FILE = "",
    parameter CONV2_B_FILE = "",
    parameter CONV3_S_FILE = "",
    parameter CONV3_C_FILE = "",
    parameter CONV3_B_FILE = "",
    parameter CONV4_S_FILE = "",
    parameter CONV4_C_FILE = "",
    parameter CONV4_B_FILE = "",
    parameter FC_W_FILE = "",
    parameter FC_B_FILE = ""
) (
    input wire clk,
    input wire rst_n,
    input wire in_we,
    input wire [ADDR_W-1:0] in_addr,
    input wire signed [15:0] in_data,
    input wire start,
    output reg busy,
    output reg done,
    output reg [2:0] predicted_class,
    output reg signed [15:0] logit0,
    output reg signed [15:0] logit1,
    output reg signed [15:0] logit2,
    output reg signed [15:0] logit3,
    output reg signed [15:0] logit4,
    output reg signed [15:0] logit5,
    output reg signed [15:0] logit6
);
    localparam integer H2 = IN_H / 2;
    localparam integer W2 = IN_W / 2;
    localparam integer H4 = H2 / 2;
    localparam integer W4 = W2 / 2;
    localparam integer P0 = IN_H * IN_W;
    localparam integer P1 = H2 * W2;
    localparam integer P2 = H4 * W4;
    localparam integer C1 = 32;
    localparam integer C2 = 32;
    localparam integer C3 = 64;
    localparam integer C4 = 64;
    localparam integer S_IDLE=0, S_C1=1, S_C2=2, S_P1=3,
                       S_C3=4, S_C4=5, S_P2=6, S_GAP=7, S_FC=8, S_DONE=9;

    reg signed [15:0] input_mem [0:P0-1];
    reg signed [15:0] fmap1 [0:C1*P0-1];
    reg signed [15:0] fmap2 [0:C2*P0-1];
    reg signed [15:0] pool1 [0:C2*P1-1];
    reg signed [15:0] fmap3 [0:C3*P1-1];
    reg signed [15:0] fmap4 [0:C4*P1-1];
    reg signed [15:0] pool2 [0:C4*P2-1];
    reg signed [15:0] gap [0:C4-1];

    // Full precision layer and classifier coefficients are signed Q12.
    reg signed [23:0] conv1_w [0:C1*9-1];
    reg signed [23:0] conv1_b [0:C1-1];
    reg conv2_sign [0:C2*C1*9-1];
    reg signed [23:0] conv2_coeff [0:C2-1];
    reg signed [23:0] conv2_bias [0:C2-1];
    reg conv3_sign [0:C3*C2*9-1];
    reg signed [23:0] conv3_coeff [0:C3-1];
    reg signed [23:0] conv3_bias [0:C3-1];
    reg conv4_sign [0:C4*C3*9-1];
    reg signed [23:0] conv4_coeff [0:C4-1];
    reg signed [23:0] conv4_bias [0:C4-1];
    reg signed [15:0] fc_w [0:7*C4-1];
    reg signed [15:0] fc_b [0:6];

    integer i;
    initial begin
        if (IN_H < 4 || IN_W < 4) $error("IN_H and IN_W must be at least 4");
        for (i=0; i<C1*9; i=i+1) conv1_w[i] = 0;
        for (i=0; i<C1; i=i+1) conv1_b[i] = 0;
        for (i=0; i<C2*C1*9; i=i+1) conv2_sign[i] = 1'b1;
        for (i=0; i<C2; i=i+1) begin conv2_coeff[i]=0; conv2_bias[i]=0; end
        for (i=0; i<C3*C2*9; i=i+1) conv3_sign[i] = 1'b1;
        for (i=0; i<C3; i=i+1) begin conv3_coeff[i]=0; conv3_bias[i]=0; end
        for (i=0; i<C4*C3*9; i=i+1) conv4_sign[i] = 1'b1;
        for (i=0; i<C4; i=i+1) begin conv4_coeff[i]=0; conv4_bias[i]=0; end
        for (i=0; i<7*C4; i=i+1) fc_w[i] = 0;
        for (i=0; i<7; i=i+1) fc_b[i] = 0;
        if (CONV1_W_FILE != "") $readmemh(CONV1_W_FILE, conv1_w);
        if (CONV1_B_FILE != "") $readmemh(CONV1_B_FILE, conv1_b);
        if (CONV2_S_FILE != "") $readmemh(CONV2_S_FILE, conv2_sign);
        if (CONV2_C_FILE != "") $readmemh(CONV2_C_FILE, conv2_coeff);
        if (CONV2_B_FILE != "") $readmemh(CONV2_B_FILE, conv2_bias);
        if (CONV3_S_FILE != "") $readmemh(CONV3_S_FILE, conv3_sign);
        if (CONV3_C_FILE != "") $readmemh(CONV3_C_FILE, conv3_coeff);
        if (CONV3_B_FILE != "") $readmemh(CONV3_B_FILE, conv3_bias);
        if (CONV4_S_FILE != "") $readmemh(CONV4_S_FILE, conv4_sign);
        if (CONV4_C_FILE != "") $readmemh(CONV4_C_FILE, conv4_coeff);
        if (CONV4_B_FILE != "") $readmemh(CONV4_B_FILE, conv4_bias);
        if (FC_W_FILE != "") $readmemh(FC_W_FILE, fc_w);
        if (FC_B_FILE != "") $readmemh(FC_B_FILE, fc_b);
    end

    function automatic signed [15:0] q12_round_sat(input signed [63:0] value_q24);
        reg signed [63:0] rounded;
        reg signed [63:0] shifted;
        begin
            // Round to nearest, ties away from zero, then saturate to signed 16-bit.
            if (value_q24 >= 0) rounded = value_q24 + 64'sd2048;
            else                rounded = value_q24 - 64'sd2048;
            shifted = rounded >>> 12;
            if (shifted > 32767) q12_round_sat = 16'sh7fff;
            else if (shifted < -32768) q12_round_sat = 16'sh8000;
            else q12_round_sat = shifted[15:0];
        end
    endfunction

    function automatic signed [63:0] conv1_dot(input integer oc, input integer y, input integer x);
        integer ky, kx, yy, xx, wi;
        reg signed [63:0] acc, a_ext, w_ext, product;
        begin
            acc = 0;
            for (ky=0; ky<3; ky=ky+1) begin
                for (kx=0; kx<3; kx=kx+1) begin
                    yy = y + ky - 1;
                    xx = x + kx - 1;
                    if (yy>=0 && yy<IN_H && xx>=0 && xx<IN_W) begin
                        wi = oc*9 + ky*3 + kx;
                        a_ext = input_mem[yy*IN_W+xx];
                        w_ext = conv1_w[wi];
                        product = a_ext * w_ext;
                        acc = acc + product;
                    end
                end
            end
            acc = acc + ({{40{conv1_b[oc][23]}},conv1_b[oc]} <<< 12);
            conv1_dot = acc;
        end
    endfunction

    function automatic signed [15:0] binary_conv_q12(
        input integer layer, input integer oc, input integer y, input integer x
    );
        integer ic, ky, kx, yy, xx, wi, source_w, source_h, source_ch;
        reg signed [63:0] dot_q12, a_ext, coeff_ext, product, bias_ext, total_q24;
        reg sign_positive;
        begin
            if (layer == 2) begin source_w=IN_W; source_h=IN_H; source_ch=C1; end
            else if (layer == 3) begin source_w=W2; source_h=H2; source_ch=C2; end
            else begin source_w=W2; source_h=H2; source_ch=C3; end
            dot_q12 = 0;
            for (ic=0; ic<source_ch; ic=ic+1) begin
                for (ky=0; ky<3; ky=ky+1) begin
                    for (kx=0; kx<3; kx=kx+1) begin
                        yy=y+ky-1;
                        xx=x+kx-1;
                        if (yy>=0 && yy<source_h && xx>=0 && xx<source_w) begin
                            wi=oc*source_ch*9+ic*9+ky*3+kx;
                            if (layer == 2) begin
                                a_ext=fmap1[ic*P0+yy*IN_W+xx];
                                sign_positive=conv2_sign[wi];
                            end else if (layer == 3) begin
                                a_ext=pool1[ic*P1+yy*W2+xx];
                                sign_positive=conv3_sign[wi];
                            end else begin
                                a_ext=fmap3[ic*P1+yy*W2+xx];
                                sign_positive=conv4_sign[wi];
                            end
                            if (sign_positive) dot_q12=dot_q12+a_ext;
                            else dot_q12=dot_q12-a_ext;
                        end
                    end
                end
            end
            if (layer == 2) begin coeff_ext=conv2_coeff[oc]; bias_ext=conv2_bias[oc]; end
            else if (layer == 3) begin coeff_ext=conv3_coeff[oc]; bias_ext=conv3_bias[oc]; end
            else begin coeff_ext=conv4_coeff[oc]; bias_ext=conv4_bias[oc]; end
            product=dot_q12*coeff_ext;
            total_q24=product+(bias_ext <<< 12);
            binary_conv_q12=q12_round_sat(total_q24);
        end
    endfunction

    function automatic signed [15:0] sign_q12(input signed [15:0] value);
        begin
            if (value > 0) sign_q12=16'sd4096;
            else if (value < 0) sign_q12=-16'sd4096;
            else sign_q12=16'sd0;
        end
    endfunction

    reg [3:0] state;
    integer idx, oc, y, x, p, q;
    integer dy, dx, ch, cls;
    reg signed [15:0] qvalue, max_value, candidate;
    reg signed [63:0] sum_q12, acc_q24, a_ext, w_ext, product, bias_ext;

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            predicted_class <= 0;
            logit0<=0; logit1<=0; logit2<=0; logit3<=0;
            logit4<=0; logit5<=0; logit6<=0;
            idx <= 0;
            max_value <= -16'sh8000;
        end else begin
            done <= 1'b0;
            if (in_we && !busy) input_mem[in_addr] <= in_data;
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        idx <= 0;
                        state <= S_C1;
                    end
                end
                S_C1: begin
                    oc=idx/P0; p=idx%P0; y=p/IN_W; x=p%IN_W;
                    qvalue=q12_round_sat(conv1_dot(oc,y,x));
                    if (qvalue < 0) qvalue=0;
                    fmap1[idx] <= qvalue;
                    if (idx == C1*P0-1) begin idx<=0; state<=S_C2; end
                    else idx<=idx+1;
                end
                S_C2: begin
                    oc=idx/P0; p=idx%P0; y=p/IN_W; x=p%IN_W;
                    fmap2[idx] <= sign_q12(binary_conv_q12(2,oc,y,x));
                    if (idx == C2*P0-1) begin idx<=0; state<=S_P1; end
                    else idx<=idx+1;
                end
                S_P1: begin
                    oc=idx/P1; p=idx%P1; y=p/W2; x=p%W2;
                    qvalue=-16'sh8000;
                    for (dy=0; dy<2; dy=dy+1)
                        for (dx=0; dx<2; dx=dx+1) begin
                            candidate=fmap2[oc*P0+(2*y+dy)*IN_W+(2*x+dx)];
                            if (candidate>qvalue) qvalue=candidate;
                        end
                    pool1[idx]<=qvalue;
                    if (idx == C2*P1-1) begin idx<=0; state<=S_C3; end
                    else idx<=idx+1;
                end
                S_C3: begin
                    oc=idx/P1; p=idx%P1; y=p/W2; x=p%W2;
                    fmap3[idx] <= sign_q12(binary_conv_q12(3,oc,y,x));
                    if (idx == C3*P1-1) begin idx<=0; state<=S_C4; end
                    else idx<=idx+1;
                end
                S_C4: begin
                    oc=idx/P1; p=idx%P1; y=p/W2; x=p%W2;
                    fmap4[idx] <= sign_q12(binary_conv_q12(4,oc,y,x));
                    if (idx == C4*P1-1) begin idx<=0; state<=S_P2; end
                    else idx<=idx+1;
                end
                S_P2: begin
                    oc=idx/P2; p=idx%P2; y=p/W4; x=p%W4;
                    qvalue=-16'sh8000;
                    for (dy=0; dy<2; dy=dy+1)
                        for (dx=0; dx<2; dx=dx+1) begin
                            candidate=fmap4[oc*P1+(2*y+dy)*W2+(2*x+dx)];
                            if (candidate>qvalue) qvalue=candidate;
                        end
                    pool2[idx]<=qvalue;
                    if (idx == C4*P2-1) begin idx<=0; state<=S_GAP; end
                    else idx<=idx+1;
                end
                S_GAP: begin
                    sum_q12=0;
                    for (p=0; p<P2; p=p+1) sum_q12=sum_q12+pool2[idx*P2+p];
                    if (sum_q12>=0) qvalue=(sum_q12+(P2/2))/P2;
                    else qvalue=(sum_q12-(P2/2))/P2;
                    gap[idx]<=qvalue;
                    if (idx == C4-1) begin idx<=0; state<=S_FC; end
                    else idx<=idx+1;
                end
                S_FC: begin
                    cls=idx;
                    acc_q24=0;
                    bias_ext=fc_b[cls];
                    acc_q24=(bias_ext <<< 12);
                    for (ch=0; ch<C4; ch=ch+1) begin
                        a_ext=gap[ch]; w_ext=fc_w[cls*C4+ch];
                        product=a_ext*w_ext;
                        acc_q24=acc_q24+product;
                    end
                    qvalue=q12_round_sat(acc_q24);
                    case (cls)
                        0: logit0<=qvalue; 1: logit1<=qvalue; 2: logit2<=qvalue;
                        3: logit3<=qvalue; 4: logit4<=qvalue; 5: logit5<=qvalue;
                        6: logit6<=qvalue;
                    endcase
                    if (cls==0) begin max_value<=qvalue; predicted_class<=0; end
                    else if (qvalue>max_value) begin max_value<=qvalue; predicted_class<=cls[2:0]; end
                    if (idx==6) begin idx<=0; state<=S_DONE; end
                    else idx<=idx+1;
                end
                S_DONE: begin
                    busy<=1'b0;
                    done<=1'b1;
                    state<=S_IDLE;
                end
                default: begin state<=S_IDLE; busy<=1'b0; end
            endcase
        end
    end
endmodule
