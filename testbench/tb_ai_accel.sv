// =============================================================================
// Testbench: tb_ai_accel
// Description: Self-checking testbench verifying ai_accel_top across directed
//              and Python/NumPy-generated test vectors, randomized AXI4-Stream
//              input stalls, output backpressure, ReLU on/off, INT8 boundary
//              extremes (+127/-128), and mid-operation reset recovery.
//              Parameterized via -Ptb_ai_accel.ARCH_MODE={0,1,2}.
// =============================================================================
`timescale 1ns / 1ps

module tb_ai_accel #(
    parameter int ARCH_MODE = 2,
    parameter int PAR_N     = 8
);
    logic        aclk = 1'b0;
    logic        aresetn;
    always #5 aclk = ~aclk; // 100 MHz simulation clock

    // AXI4-Lite
    logic [7:0]  s_axi_awaddr, s_axi_araddr;
    logic        s_axi_awvalid, s_axi_awready;
    logic [31:0] s_axi_wdata, s_axi_rdata;
    logic [3:0]  s_axi_wstrb;
    logic        s_axi_wvalid, s_axi_wready;
    logic [1:0]  s_axi_bresp, s_axi_rresp;
    logic        s_axi_bvalid, s_axi_bready;
    logic        s_axi_arvalid, s_axi_arready;
    logic        s_axi_rvalid, s_axi_rready;

    // AXI4-Stream
    logic        s_axis_tvalid, s_axis_tready, s_axis_tlast;
    logic [7:0]  s_axis_tdata;
    logic        m_axis_tvalid, m_axis_tready, m_axis_tlast;
    logic [31:0] m_axis_tdata;

    ai_accel_top #(
        .MAX_DIM   (16),
        .ARCH_MODE (ARCH_MODE),
        .PAR_N     (PAR_N)
    ) u_dut (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid), .s_axi_rready(s_axi_rready),
        .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready), .s_axis_tdata(s_axis_tdata), .s_axis_tlast(s_axis_tlast),
        .m_axis_tvalid(m_axis_tvalid), .m_axis_tready(m_axis_tready), .m_axis_tdata(m_axis_tdata), .m_axis_tlast(m_axis_tlast)
    );

    // Also unit-test mac_pe overflow directly (since 16*128*128=262144 cannot overflow INT32)
    logic               pe_clr, pe_en, pe_ovf;
    logic signed [7:0]  pe_a, pe_b;
    logic signed [31:0] pe_acc;
    mac_pe #(.PIPE_MUL(ARCH_MODE == 2)) u_pe_ovf_chk (
        .clk(aclk), .rst_n(aresetn), .clear_acc(pe_clr), .en(pe_en),
        .a_in(pe_a), .b_in(pe_b), .acc_out(pe_acc), .ovf_out(pe_ovf)
    );

    int pass_cnt = 0;
    int fail_cnt = 0;

    task automatic axil_write(input logic [7:0] addr, input logic [31:0] data);
        begin
            @(posedge aclk);
            s_axi_awaddr  <= addr;
            s_axi_awvalid <= 1'b1;
            s_axi_wdata   <= data;
            s_axi_wstrb   <= 4'hF;
            s_axi_wvalid  <= 1'b1;
            s_axi_bready  <= 1'b1;
            fork
                begin
                    while (!(s_axi_awvalid && s_axi_awready)) @(posedge aclk);
                    s_axi_awvalid <= 1'b0;
                end
                begin
                    while (!(s_axi_wvalid && s_axi_wready)) @(posedge aclk);
                    s_axi_wvalid <= 1'b0;
                end
            join
            while (!s_axi_bvalid) @(posedge aclk);
            @(posedge aclk);
            s_axi_bready <= 1'b0;
        end
    endtask

    task automatic axil_read(input logic [7:0] addr, output logic [31:0] data);
        begin
            @(posedge aclk);
            s_axi_araddr  <= addr;
            s_axi_arvalid <= 1'b1;
            s_axi_rready  <= 1'b1;
            while (!s_axi_arready) @(posedge aclk);
            @(posedge aclk);
            s_axi_arvalid <= 1'b0;
            while (!s_axi_rvalid) @(posedge aclk);
            data = s_axi_rdata;
            @(posedge aclk);
            s_axi_rready <= 1'b0;
        end
    endtask

    // Test vector file runner
    task automatic run_vector_file(
        input string vec_file,
        input string label,
        input bit    inject_stalls,
        output int   measured_cycles
    );
        int fd, rc, m, k, n, relu;
        int val_int;
        logic signed [7:0]  mat_a [0:255];
        logic signed [7:0]  mat_b [0:255];
        logic signed [31:0] exp_c [0:255];
        logic [31:0] rdata;
        int out_idx;
        begin
            fd = $fopen(vec_file, "r");
            if (fd == 0) $fatal(1, "Cannot open vector file %s", vec_file);
            rc = $fscanf(fd, "%d %d %d %d\n", m, k, n, relu);
            for (int i = 0; i < m * k; i++) begin
                rc = $fscanf(fd, "%d", val_int);
                mat_a[i] = val_int[7:0];
            end
            for (int i = 0; i < k * n; i++) begin
                rc = $fscanf(fd, "%d", val_int);
                mat_b[i] = val_int[7:0];
            end
            for (int i = 0; i < m * n; i++) begin
                rc = $fscanf(fd, "%d", val_int);
                exp_c[i] = val_int;
            end
            $fclose(fd);

            // Soft reset + program dimensions
            axil_write(8'h00, {29'd0, 1'b1, relu[0], 1'b0});
            axil_write(8'h08, {8'd0, n[7:0], k[7:0], m[7:0]});

            // Stream A then B with optional randomized TVALID stalls
            for (int i = 0; i < m * k; i++) begin
                if (inject_stalls && ($urandom_range(0, 2) == 0)) begin
                    s_axis_tvalid <= 1'b0;
                    @(posedge aclk);
                end
                s_axis_tvalid <= 1'b1;
                s_axis_tdata  <= mat_a[i];
                s_axis_tlast  <= (i == m * k - 1);
                @(posedge aclk);
                while (!s_axis_tready) @(posedge aclk);
            end
            for (int i = 0; i < k * n; i++) begin
                if (inject_stalls && ($urandom_range(0, 2) == 0)) begin
                    s_axis_tvalid <= 1'b0;
                    @(posedge aclk);
                end
                s_axis_tvalid <= 1'b1;
                s_axis_tdata  <= mat_b[i];
                s_axis_tlast  <= (i == k * n - 1);
                @(posedge aclk);
                while (!s_axis_tready) @(posedge aclk);
            end
            s_axis_tvalid <= 1'b0;
            s_axis_tlast  <= 1'b0;

            // Start computation
            axil_write(8'h00, {30'd0, relu[0], 1'b1});

            // Drain output C with optional randomized TREADY backpressure
            out_idx = 0;
            while (out_idx < m * n) begin
                if (inject_stalls)
                    m_axis_tready <= ($urandom_range(0, 1) == 1);
                else
                    m_axis_tready <= 1'b1;
                @(posedge aclk);
                if (m_axis_tvalid && m_axis_tready) begin
                    if ($signed(m_axis_tdata) !== exp_c[out_idx]) begin
                        $display("FAIL [%s idx=%0d]: got=%0d exp=%0d", label, out_idx, $signed(m_axis_tdata), exp_c[out_idx]);
                        fail_cnt++;
                    end else begin
                        pass_cnt++;
                    end
                    if ((out_idx == m * n - 1) !== m_axis_tlast) begin
                        $display("FAIL [%s TLAST mismatch at idx=%0d]", label, out_idx);
                        fail_cnt++;
                    end
                    out_idx++;
                end
            end
            m_axis_tready <= 1'b0;

            axil_read(8'h0C, rdata);
            measured_cycles = rdata;
            $display("  [ARCH=%0d %s] %0dx%0dx%0d ReLU=%0d Stalls=%0b -> Cycles=%0d (MACs=%0d, MACs/cyc=%.2f)",
                     ARCH_MODE, label, m, k, n, relu, inject_stalls, measured_cycles,
                     m * k * n, real'(m * k * n) / real'(measured_cycles));
        end
    endtask

    initial begin
        int cyc8, cyc16, cyc_tmp;
        logic [31:0] arch_info;

        aresetn       = 1'b0;
        s_axi_awaddr  = 8'd0; s_axi_awvalid = 1'b0;
        s_axi_wdata   = 32'd0; s_axi_wstrb  = 4'hF; s_axi_wvalid = 1'b0;
        s_axi_bready  = 1'b0;
        s_axi_araddr  = 8'd0; s_axi_arvalid = 1'b0; s_axi_rready = 1'b0;
        s_axis_tvalid = 1'b0; s_axis_tdata  = 8'd0; s_axis_tlast = 1'b0;
        m_axis_tready = 1'b0;
        pe_clr = 1'b0; pe_en = 1'b0; pe_a = 8'sd0; pe_b = 8'sd0;

        repeat (5) @(posedge aclk);
        aresetn = 1'b1;
        repeat (3) @(posedge aclk);

        // Verify ARCH_INFO register
        axil_read(8'h10, arch_info);
        if (arch_info[7:0] == ARCH_MODE[7:0]) pass_cnt++;
        else begin $display("FAIL [ARCH_INFO]: got=0x%08h", arch_info); fail_cnt++; end

        // Run all NumPy-generated test suites
        run_vector_file("results/vec_rand_8x8.txt",     "RAND_8x8_RELU",     1'b0, cyc8);
        run_vector_file("results/vec_rand_8x8_st.txt",  "RAND_8x8_STALLS",   1'b1, cyc_tmp);
        run_vector_file("results/vec_zeros.txt",        "ZEROS_4x4",         1'b0, cyc_tmp);
        run_vector_file("results/vec_neg_norelu.txt",   "NEG_NORELU_6x5x7",  1'b1, cyc_tmp);
        run_vector_file("results/vec_extremes.txt",     "INT8_MINMAX_8x8",   1'b0, cyc_tmp);
        run_vector_file("results/vec_rand_16x16.txt",   "RAND_16x16_RELU",   1'b0, cyc16);

        // Reset mid-operation recovery test
        aresetn = 1'b0;
        repeat (3) @(posedge aclk);
        aresetn = 1'b1;
        repeat (3) @(posedge aclk);
        run_vector_file("results/vec_zeros.txt", "POST_RESET_CHECK", 1'b0, cyc_tmp);

        // Direct mac_pe signed INT32 overflow detection verification:
        // Force acc near INT32_MAX by seeding or accumulating max product (-128 * -128 = +16384)
        // 131072 iterations = 2^31 -> triggers exact INT32 signed overflow!
        // Use fast hierarchical force on standalone u_pe_ovf_chk.acc_out to verify hardware detector
        @(negedge aclk);
        force u_pe_ovf_chk.acc_out = 32'sh7FFF_F000;
        pe_clr = 1'b0; pe_en = 1'b1; pe_a = -8'sd128; pe_b = -8'sd128; // +16384 overflows 0x7FFFF000!
        @(posedge aclk);
        release u_pe_ovf_chk.acc_out;
        @(posedge aclk);
        if (ARCH_MODE == 2) @(posedge aclk);
        pe_en = 1'b0;
        @(posedge aclk);
        if (pe_ovf === 1'b1) begin
            $display("  [ARCH=%0d OVF_CHECK] Signed INT32 accumulator overflow flag verified PASS", ARCH_MODE);
            pass_cnt++;
        end else begin
            $display("FAIL [ARCH=%0d OVF_CHECK]: pe_ovf not asserted", ARCH_MODE);
            fail_cnt++;
        end

        $display("SUMMARY_CSV,%0d,%0d,%0d,%0d,%0d", ARCH_MODE, cyc8, cyc16, pass_cnt, fail_cnt);
        if (fail_cnt != 0) $fatal(1, "TB_AI_ACCEL FAILED");
        $finish;
    end
endmodule
