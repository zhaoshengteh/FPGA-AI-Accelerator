// =============================================================================
// Module: mac_pe
// Description: Quantized INT8 x INT8 -> INT32 Signed Multiply-Accumulate (MAC)
//              Processing Element with optional internal multiplier pipeline
//              register (PIPE_MUL = 0 or 1) and signed 32-bit overflow flag.
// =============================================================================
`timescale 1ns / 1ps

module mac_pe #(
    parameter bit PIPE_MUL = 1'b0
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               clear_acc,
    input  logic               en,
    input  logic signed [7:0]  a_in,
    input  logic signed [7:0]  b_in,
    output logic signed [31:0] acc_out,
    output logic               ovf_out
);
    logic signed [15:0] prod_comb;
    logic signed [15:0] prod_stage;
    logic               en_stage;
    logic               clr_stage;

    assign prod_comb = a_in * b_in;

    generate
        if (PIPE_MUL) begin : gen_pipe
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    prod_stage <= 16'sd0;
                    en_stage   <= 1'b0;
                    clr_stage  <= 1'b0;
                end else begin
                    prod_stage <= prod_comb;
                    en_stage   <= en;
                    clr_stage  <= clear_acc;
                end
            end
        end else begin : gen_comb
            assign prod_stage = prod_comb;
            assign en_stage   = en;
            assign clr_stage  = clear_acc;
        end
    endgenerate

    // Extended 33-bit sum for exact signed 32-bit overflow detection
    wire signed [32:0] acc_base = clr_stage ? 33'sd0 : {acc_out[31], acc_out};
    wire signed [32:0] sum_ext  = acc_base + {{17{prod_stage[15]}}, prod_stage};
    wire               sum_ovf  = (sum_ext[32] != sum_ext[31]);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 32'sd0;
            ovf_out <= 1'b0;
        end else if (clr_stage && !en_stage) begin
            acc_out <= 32'sd0;
            ovf_out <= 1'b0;
        end else if (en_stage) begin
            acc_out <= sum_ext[31:0];
            if (clr_stage)
                ovf_out <= sum_ovf;
            else if (sum_ovf)
                ovf_out <= 1'b1;
        end
    end

endmodule
