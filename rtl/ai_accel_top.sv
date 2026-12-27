// =============================================================================
// Module: ai_accel_top
// Description: Top-level Quantized INT8 Matrix Multiplication AI Accelerator
//              integrating AXI4-Lite control registers, AXI4-Stream input
//              loader (Matrix A followed by Matrix B, 1 INT8 element per beat),
//              selectable GEMM compute engine (SEQ / PAR / PIPE_PAR), and
//              AXI4-Stream output drainer (INT32 elements with backpressure).
// =============================================================================
`timescale 1ns / 1ps

module ai_accel_top #(
    parameter int MAX_DIM   = 16,
    parameter int ARCH_MODE = 2, // 0=SEQ, 1=PAR, 2=PIPE_PAR
    parameter int PAR_N     = 8
) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Lite Control Interface
    input  logic [7:0]  s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [7:0]  s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // AXI4-Stream Slave Input (INT8 matrices A then B, row-major)
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic [7:0]  s_axis_tdata,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic        s_axis_tlast,
    /* verilator lint_on UNUSEDSIGNAL */

    // AXI4-Stream Master Output (INT32 result matrix C, row-major)
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic [31:0] m_axis_tdata,
    output logic        m_axis_tlast
);
    // AXI4-Lite control/status wires
    logic        ctrl_start, ctrl_relu_en, ctrl_soft_rst;
    logic [7:0]  cfg_m, cfg_k, cfg_n;
    logic        eng_busy, eng_done, eng_ovf;
    logic [31:0] compute_cycles;

    // Input loader FSM (streams Matrix A [M*K] then Matrix B [K*N])
    typedef enum logic [1:0] {
        LD_A    = 2'd0,
        LD_B    = 2'd1,
        LD_DONE = 2'd2
    } ld_state_t;

    ld_state_t   ld_state;
    logic [3:0]  ld_row, ld_col;
    logic        a_loaded, b_loaded;

    wire a_wr_en = (ld_state == LD_A) && s_axis_tvalid && s_axis_tready;
    wire b_wr_en = (ld_state == LD_B) && s_axis_tvalid && s_axis_tready;
    assign s_axis_tready = !eng_busy && (ld_state != LD_DONE);

    // Output drainer FSM (streams Matrix C [M*N] out on m_axis with backpressure)
    typedef enum logic [1:0] {
        DR_IDLE = 2'd0,
        DR_SEND = 2'd1
    } dr_state_t;

    dr_state_t          dr_state;
    logic [3:0]         dr_row, dr_col;
    logic signed [31:0] c_rd_data;
    logic               eng_done_d;
    wire                eng_done_rise = eng_done && !eng_done_d;

    wire is_last_c = ({4'd0, dr_row} == (cfg_m - 8'd1)) && ({4'd0, dr_col} == (cfg_n - 8'd1));

    assign m_axis_tvalid = (dr_state == DR_SEND);
    assign m_axis_tdata  = c_rd_data;
    assign m_axis_tlast  = (dr_state == DR_SEND) && is_last_c;

    // Loader & Drainer sequential control
    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            ld_state   <= LD_A;
            ld_row     <= 4'd0;
            ld_col     <= 4'd0;
            a_loaded   <= 1'b0;
            b_loaded   <= 1'b0;
            dr_state   <= DR_IDLE;
            dr_row     <= 4'd0;
            dr_col     <= 4'd0;
            eng_done_d <= 1'b0;
        end else begin
            eng_done_d <= eng_done;

            if (ctrl_soft_rst) begin
                ld_state <= LD_A;
                ld_row   <= 4'd0;
                ld_col   <= 4'd0;
                a_loaded <= 1'b0;
                b_loaded <= 1'b0;
                dr_state <= DR_IDLE;
                dr_row   <= 4'd0;
                dr_col   <= 4'd0;
            end else begin
                // Input stream loader
                if (s_axis_tvalid && s_axis_tready) begin
                    if (ld_state == LD_A) begin
                        if ({4'd0, ld_col} == (cfg_k - 8'd1)) begin
                            ld_col <= 4'd0;
                            if ({4'd0, ld_row} == (cfg_m - 8'd1)) begin
                                ld_row   <= 4'd0;
                                a_loaded <= 1'b1;
                                ld_state <= LD_B;
                            end else begin
                                ld_row <= ld_row + 4'd1;
                            end
                        end else begin
                            ld_col <= ld_col + 4'd1;
                        end
                    end else if (ld_state == LD_B) begin
                        if ({4'd0, ld_col} == (cfg_n - 8'd1)) begin
                            ld_col <= 4'd0;
                            if ({4'd0, ld_row} == (cfg_k - 8'd1)) begin
                                ld_row   <= 4'd0;
                                b_loaded <= 1'b1;
                                ld_state <= LD_DONE;
                            end else begin
                                ld_row <= ld_row + 4'd1;
                            end
                        end else begin
                            ld_col <= ld_col + 4'd1;
                        end
                    end
                end

                // Output stream drainer
                if (eng_done_rise) begin
                    dr_state <= DR_SEND;
                    dr_row   <= 4'd0;
                    dr_col   <= 4'd0;
                end else if (dr_state == DR_SEND && m_axis_tready) begin
                    if (is_last_c) begin
                        dr_state <= DR_IDLE;
                        // Ready to accept next matrix pair automatically
                        ld_state <= LD_A;
                        a_loaded <= 1'b0;
                        b_loaded <= 1'b0;
                    end else if ({4'd0, dr_col} == (cfg_n - 8'd1)) begin
                        dr_col <= 4'd0;
                        dr_row <= dr_row + 4'd1;
                    end else begin
                        dr_col <= dr_col + 4'd1;
                    end
                end
            end
        end
    end

    axi4_lite_ctrl #(
        .ARCH_MODE   (ARCH_MODE),
        .PAR_N       (PAR_N),
        .DEFAULT_DIM (8)
    ) u_axi_ctrl (
        .aclk           (aclk),
        .aresetn        (aresetn),
        .s_axi_awaddr   (s_axi_awaddr),
        .s_axi_awvalid  (s_axi_awvalid),
        .s_axi_awready  (s_axi_awready),
        .s_axi_wdata    (s_axi_wdata),
        .s_axi_wstrb    (s_axi_wstrb),
        .s_axi_wvalid   (s_axi_wvalid),
        .s_axi_wready   (s_axi_wready),
        .s_axi_bresp    (s_axi_bresp),
        .s_axi_bvalid   (s_axi_bvalid),
        .s_axi_bready   (s_axi_bready),
        .s_axi_araddr   (s_axi_araddr),
        .s_axi_arvalid  (s_axi_arvalid),
        .s_axi_arready  (s_axi_arready),
        .s_axi_rdata    (s_axi_rdata),
        .s_axi_rresp    (s_axi_rresp),
        .s_axi_rvalid   (s_axi_rvalid),
        .s_axi_rready   (s_axi_rready),
        .ctrl_start     (ctrl_start),
        .ctrl_relu_en   (ctrl_relu_en),
        .ctrl_soft_rst  (ctrl_soft_rst),
        .cfg_m          (cfg_m),
        .cfg_k          (cfg_k),
        .cfg_n          (cfg_n),
        .stat_busy      (eng_busy || (dr_state == DR_SEND)),
        .stat_done      (eng_done && (dr_state == DR_IDLE)),
        .stat_ovf       (eng_ovf),
        .stat_a_loaded  (a_loaded),
        .stat_b_loaded  (b_loaded),
        .stat_cycle_cnt (compute_cycles)
    );

    wire signed [7:0] s_axis_tdata_s = $signed(s_axis_tdata);

    gemm_engine #(
        .MAX_DIM   (MAX_DIM),
        .ARCH_MODE (ARCH_MODE),
        .PAR_N     (PAR_N)
    ) u_gemm (
        .clk            (aclk),
        .rst_n          (aresetn),
        .soft_rst       (ctrl_soft_rst),
        .start          (ctrl_start),
        .relu_en        (ctrl_relu_en),
        .dim_m          (cfg_m),
        .dim_k          (cfg_k),
        .dim_n          (cfg_n),
        .busy           (eng_busy),
        .done           (eng_done),
        .ovf_flag       (eng_ovf),
        .compute_cycles (compute_cycles),
        .a_wr_en        (a_wr_en),
        .a_wr_row       (ld_row),
        .a_wr_col       (ld_col),
        .a_wr_data      (s_axis_tdata_s),
        .b_wr_en        (b_wr_en),
        .b_wr_row       (ld_row),
        .b_wr_col       (ld_col),
        .b_wr_data      (s_axis_tdata_s),
        .c_rd_row       (dr_row),
        .c_rd_col       (dr_col),
        .c_rd_data      (c_rd_data)
    );

endmodule
