// =============================================================================
// Module: gemm_engine
// Description: Parameterized INT8 x INT8 -> INT32 Matrix Multiplication Core
//              supporting three selectable microarchitectures for direct
//              throughput, resource, and Fmax benchmarking:
//                ARCH_MODE = 0 : Sequential Single-MAC Baseline (1 MAC/cycle)
//                ARCH_MODE = 1 : Parallel Vector PE Array (PAR_N MACs/cycle)
//                ARCH_MODE = 2 : Pipelined Parallel PE Array (PAR_N MACs/cycle,
//                                2-stage registered multiplier + accumulator)
//              Uses 2D banked [row][col] scratchpads to eliminate address
//              multipliers and enable single-cycle parallel tile writeback.
// =============================================================================
`timescale 1ns / 1ps

module gemm_engine #(
    parameter int MAX_DIM   = 16,
    parameter int ARCH_MODE = 2, // 0=SEQ, 1=PAR, 2=PIPE_PAR
    parameter int PAR_N     = 8  // Active parallel PEs when ARCH_MODE >= 1
) (
    input  logic        clk,
    input  logic        rst_n,

    // Control & dimensions (1..MAX_DIM)
    input  logic        soft_rst,
    input  logic        start,
    input  logic        relu_en,
    input  logic [7:0]  dim_m,
    input  logic [7:0]  dim_k,
    input  logic [7:0]  dim_n,
    output logic        busy,
    output logic        done,
    output logic        ovf_flag,
    output logic [31:0] compute_cycles,

    // Input Buffer A write port
    input  logic              a_wr_en,
    input  logic [3:0]        a_wr_row,
    input  logic [3:0]        a_wr_col,
    input  logic signed [7:0] a_wr_data,

    // Weight Buffer B write port
    input  logic              b_wr_en,
    input  logic [3:0]        b_wr_row,
    input  logic [3:0]        b_wr_col,
    input  logic signed [7:0] b_wr_data,

    // Output Buffer C read port
    input  logic [3:0]         c_rd_row,
    input  logic [3:0]         c_rd_col,
    output logic signed [31:0] c_rd_data
);
    localparam int NUM_PE   = (ARCH_MODE == 0) ? 1 : PAR_N;
    localparam bit PIPE_MUL = (ARCH_MODE == 2) ? 1'b1 : 1'b0;

    // On-chip 2D scratchpad memories (MAX_DIM x MAX_DIM)
    logic signed [7:0]  mem_a [0:MAX_DIM-1][0:MAX_DIM-1];
    logic signed [7:0]  mem_b [0:MAX_DIM-1][0:MAX_DIM-1];
    logic signed [31:0] mem_c [0:MAX_DIM-1][0:MAX_DIM-1];

    always_ff @(posedge clk) begin
        if (a_wr_en) mem_a[a_wr_row][a_wr_col] <= a_wr_data;
        if (b_wr_en) mem_b[b_wr_row][b_wr_col] <= b_wr_data;
    end

    assign c_rd_data = mem_c[c_rd_row][c_rd_col];

    // Control FSM
    typedef enum logic [2:0] {
        ST_IDLE    = 3'd0,
        ST_COMPUTE = 3'd1,
        ST_DRAIN   = 3'd2,
        ST_WRITE   = 3'd3,
        ST_DONE    = 3'd4
    } state_t;

    state_t      state;
    logic [7:0]  row_i;
    logic [7:0]  col_tile;
    logic [7:0]  inner_k;
    logic [7:0]  eff_m, eff_k, eff_n;
    logic        lat_relu;

    // PE array signals
    logic               pe_clear;
    logic               pe_en;
    logic signed [7:0]  pe_a;
    logic signed [7:0]  pe_b   [0:NUM_PE-1];
    logic signed [31:0] pe_acc [0:NUM_PE-1];
    logic               pe_ovf [0:NUM_PE-1];

    genvar p;
    generate
        for (p = 0; p < NUM_PE; p++) begin : gen_pes
            mac_pe #(.PIPE_MUL(PIPE_MUL)) u_pe (
                .clk       (clk),
                .rst_n     (rst_n),
                .clear_acc (pe_clear),
                .en        (pe_en),
                .a_in      (pe_a),
                .b_in      (pe_b[p]),
                .acc_out   (pe_acc[p]),
                .ovf_out   (pe_ovf[p])
            );
        end
    endgenerate

    // Operand broadcast A[i][k] and parallel B[k][col_tile + lane]
    always_comb begin
        pe_a = mem_a[row_i[3:0]][inner_k[3:0]];
        for (int lane = 0; lane < NUM_PE; lane++) begin
            logic [7:0] col_j;
            col_j = col_tile + lane[7:0];
            if (col_j < eff_n)
                pe_b[lane] = mem_b[inner_k[3:0]][col_j[3:0]];
            else
                pe_b[lane] = 8'sd0;
        end
    end

    // Reduction OR of active PE overflow flags
    logic any_pe_ovf;
    always_comb begin
        any_pe_ovf = 1'b0;
        for (int lane = 0; lane < NUM_PE; lane++) begin
            if ((col_tile + lane[7:0]) < eff_n)
                any_pe_ovf |= pe_ovf[lane];
        end
    end

    assign pe_en    = (state == ST_COMPUTE);
    assign pe_clear = (state == ST_COMPUTE) && (inner_k == 8'd0);
    assign busy     = (state != ST_IDLE) && (state != ST_DONE);
    assign done     = (state == ST_DONE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            row_i          <= 8'd0;
            col_tile       <= 8'd0;
            inner_k        <= 8'd0;
            eff_m          <= 8'd8;
            eff_k          <= 8'd8;
            eff_n          <= 8'd8;
            lat_relu       <= 1'b1;
            ovf_flag       <= 1'b0;
            compute_cycles <= 32'd0;
        end else if (soft_rst) begin
            state          <= ST_IDLE;
            row_i          <= 8'd0;
            col_tile       <= 8'd0;
            inner_k        <= 8'd0;
            ovf_flag       <= 1'b0;
            compute_cycles <= 32'd0;
        end else begin
            if (busy) begin
                compute_cycles <= compute_cycles + 32'd1;
            end

            case (state)
                ST_IDLE, ST_DONE: begin
                    if (start) begin
                        eff_m          <= (dim_m == 8'd0) ? 8'd1 : dim_m;
                        eff_k          <= (dim_k == 8'd0) ? 8'd1 : dim_k;
                        eff_n          <= (dim_n == 8'd0) ? 8'd1 : dim_n;
                        lat_relu       <= relu_en;
                        row_i          <= 8'd0;
                        col_tile       <= 8'd0;
                        inner_k        <= 8'd0;
                        ovf_flag       <= 1'b0;
                        compute_cycles <= 32'd0;
                        state          <= ST_COMPUTE;
                    end
                end

                ST_COMPUTE: begin
                    if (inner_k == (eff_k - 8'd1)) begin
                        inner_k <= 8'd0;
                        if (PIPE_MUL)
                            state <= ST_DRAIN;
                        else
                            state <= ST_WRITE;
                    end else begin
                        inner_k <= inner_k + 8'd1;
                    end
                end

                ST_DRAIN: begin
                    state <= ST_WRITE;
                end

                ST_WRITE: begin
                    if (any_pe_ovf) ovf_flag <= 1'b1;

                    // Single-cycle parallel writeback with optional ReLU
                    for (int lane = 0; lane < NUM_PE; lane++) begin
                        if ((col_tile + lane[7:0]) < eff_n) begin
                            mem_c[row_i[3:0]][col_tile[3:0] + lane[3:0]] <=
                                (lat_relu && pe_acc[lane][31]) ? 32'sd0 : pe_acc[lane];
                        end
                    end

                    if ((col_tile + NUM_PE[7:0]) < eff_n) begin
                        col_tile <= col_tile + NUM_PE[7:0];
                        state    <= ST_COMPUTE;
                    end else if ((row_i + 8'd1) < eff_m) begin
                        col_tile <= 8'd0;
                        row_i    <= row_i + 8'd1;
                        state    <= ST_COMPUTE;
                    end else begin
                        state <= ST_DONE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
