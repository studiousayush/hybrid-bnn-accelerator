`timescale 1ns/1ps
module tb_bnn_accel_top;
    localparam integer H=8, W=9, N=H*W;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0, in_we=0, start=0;
    reg [$clog2(N)-1:0] in_addr=0;
    reg signed [15:0] in_data=0;
    wire busy, done;
    wire [2:0] predicted_class;
    wire signed [15:0] logit0,logit1,logit2,logit3,logit4,logit5,logit6;
    reg [15:0] image [0:N-1];
    reg [15:0] expected [0:6];
    integer i, timeout_count, expected_class;
    integer class_file;

    bnn_accel_top #(
        .IN_H(H), .IN_W(W),
        .CONV1_W_FILE("sim/fixtures/conv1_w.hex"),
        .CONV1_B_FILE("sim/fixtures/conv1_b.hex"),
        .CONV2_S_FILE("sim/fixtures/conv2_sign.hex"),
        .CONV2_C_FILE("sim/fixtures/conv2_coeff.hex"),
        .CONV2_B_FILE("sim/fixtures/conv2_bias.hex"),
        .CONV3_S_FILE("sim/fixtures/conv3_sign.hex"),
        .CONV3_C_FILE("sim/fixtures/conv3_coeff.hex"),
        .CONV3_B_FILE("sim/fixtures/conv3_bias.hex"),
        .CONV4_S_FILE("sim/fixtures/conv4_sign.hex"),
        .CONV4_C_FILE("sim/fixtures/conv4_coeff.hex"),
        .CONV4_B_FILE("sim/fixtures/conv4_bias.hex"),
        .FC_W_FILE("sim/fixtures/fc_w.hex"),
        .FC_B_FILE("sim/fixtures/fc_b.hex")
    ) dut (
        .clk(clk), .rst_n(rst_n), .in_we(in_we), .in_addr(in_addr), .in_data(in_data),
        .start(start), .busy(busy), .done(done), .predicted_class(predicted_class),
        .logit0(logit0), .logit1(logit1), .logit2(logit2), .logit3(logit3),
        .logit4(logit4), .logit5(logit5), .logit6(logit6)
    );

    initial begin
        $readmemh("sim/fixtures/input_8x9.hex", image);
        $readmemh("sim/fixtures/expected_logits_8x9.hex", expected);
        class_file=$fopen("sim/fixtures/expected_class_8x9.txt", "r");
        if (class_file==0) $fatal(1,"cannot open expected class");
        if ($fscanf(class_file,"%d",expected_class)!=1) $fatal(1,"cannot read expected class");
        $fclose(class_file);
        repeat (3) @(negedge clk);
        rst_n=1;
        for (i=0; i<N; i=i+1) begin
            @(negedge clk);
            in_we=1;
            in_addr=i;
            in_data=$signed(image[i]);
        end
        @(negedge clk); in_we=0;
        start=1;
        @(negedge clk); start=0;
        timeout_count=0;
        while (!done && timeout_count<200000) begin
            @(negedge clk);
            timeout_count=timeout_count+1;
        end
        if (!done) $fatal(1, "timeout after %0d cycles", timeout_count);
        $display("RTL logits Q12: %0d %0d %0d %0d %0d %0d %0d",
                 logit0,logit1,logit2,logit3,logit4,logit5,logit6);
        if (logit0 !== expected[0] || logit1 !== expected[1] ||
            logit2 !== expected[2] || logit3 !== expected[3] ||
            logit4 !== expected[4] || logit5 !== expected[5] || logit6 !== expected[6])
            $fatal(1, "logit mismatch against fixed_reference.py");
        if (predicted_class !== expected_class[2:0])
            $fatal(1, "prediction mismatch: expected %0d, got %0d", expected_class, predicted_class);
        $display("PASS: full fixed-point inference agrees with Python reference (%0d cycles)", timeout_count);
        $finish;
    end
endmodule
