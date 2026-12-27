// =============================================================================
// Module: axi4_lite_ctrl
// Description: Compliant AXI4-Lite Slave Control & Status Register Interface
//              for the FPGA AI Hardware Accelerator.
//
// Register Map:
//   0x00 CTRL      : [0] start (W1P), [1] relu_en, [2] soft_rst (W1P)
//   0x04 STATUS    : [0] busy, [1] done, [2] ovf_flag, [3] a_ready, [4] b_ready
//   0x08 DIMS      : [7:0] M, [15:8] K, [23:16] N
//   0x0C CYCLE_CNT : 32-bit hardware compute latency counter (cycles)
//   0x10 ARCH_INFO : [7:0] ARCH_MODE (0=SEQ, 1=PAR, 2=PIPE_PAR), [15:8] PAR_N
// =============================================================================
`timescale 1ns / 1ps

module axi4_lite_ctrl #(
    parameter int ARCH_MODE   = 2,
    parameter int PAR_N       = 8,
    parameter int DEFAULT_DIM = 8
) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Lite Write Address Channel
    input  logic [7:0]  s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,

    // AXI4-Lite Write Data Channel
    input  logic [31:0] s_axi_wdata,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [3:0]  s_axi_wstrb,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,

    // AXI4-Lite Write Response Channel
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,

    // AXI4-Lite Read Address Channel
    input  logic [7:0]  s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,

    // AXI4-Lite Read Data Channel
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // Accelerator control outputs
    output logic        ctrl_start,
    output logic        ctrl_relu_en,
    output logic        ctrl_soft_rst,
    output logic [7:0]  cfg_m,
    output logic [7:0]  cfg_k,
    output logic [7:0]  cfg_n,

    // Accelerator status inputs
    input  logic        stat_busy,
    input  logic        stat_done,
    input  logic        stat_ovf,
    input  logic        stat_a_loaded,
    input  logic        stat_b_loaded,
    input  logic [31:0] stat_cycle_cnt
);
    logic       aw_captured, w_captured;
    logic [7:0] aw_addr_reg;
    logic [31:0] w_data_reg;

    assign s_axi_bresp = 2'b00; // OKAY
    assign s_axi_rresp = 2'b00; // OKAY

    assign s_axi_awready = !aw_captured && !s_axi_bvalid;
    assign s_axi_wready  = !w_captured  && !s_axi_bvalid;
    assign s_axi_arready = !s_axi_rvalid;

    wire do_write = (aw_captured || s_axi_awvalid) && (w_captured || s_axi_wvalid) && !s_axi_bvalid;
    wire [7:0]  eff_awaddr = aw_captured ? aw_addr_reg : s_axi_awaddr;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] eff_wdata  = w_captured  ? w_data_reg  : s_axi_wdata;
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            aw_captured   <= 1'b0;
            w_captured    <= 1'b0;
            aw_addr_reg   <= 8'd0;
            w_data_reg    <= 32'd0;
            s_axi_bvalid  <= 1'b0;
            s_axi_rvalid  <= 1'b0;
            s_axi_rdata   <= 32'd0;
            ctrl_start    <= 1'b0;
            ctrl_relu_en  <= 1'b1;
            ctrl_soft_rst <= 1'b0;
            cfg_m         <= DEFAULT_DIM[7:0];
            cfg_k         <= DEFAULT_DIM[7:0];
            cfg_n         <= DEFAULT_DIM[7:0];
        end else begin
            ctrl_start    <= 1'b0;
            ctrl_soft_rst <= 1'b0;

            // Write response handshake
            if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            // Capture independent AW/W arrivals
            if (do_write) begin
                aw_captured  <= 1'b0;
                w_captured   <= 1'b0;
                s_axi_bvalid <= 1'b1;
                case (eff_awaddr)
                    8'h00: begin
                        ctrl_start    <= eff_wdata[0];
                        ctrl_relu_en  <= eff_wdata[1];
                        ctrl_soft_rst <= eff_wdata[2];
                    end
                    8'h08: begin
                        cfg_m <= eff_wdata[7:0];
                        cfg_k <= eff_wdata[15:8];
                        cfg_n <= eff_wdata[23:16];
                    end
                    default: ;
                endcase
            end else begin
                if (s_axi_awvalid && s_axi_awready) begin
                    aw_captured <= 1'b1;
                    aw_addr_reg <= s_axi_awaddr;
                end
                if (s_axi_wvalid && s_axi_wready) begin
                    w_captured <= 1'b1;
                    w_data_reg <= s_axi_wdata;
                end
            end

            // Read channel
            if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end else if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1'b1;
                case (s_axi_araddr)
                    8'h00: s_axi_rdata <= {30'd0, ctrl_relu_en, 1'b0};
                    8'h04: s_axi_rdata <= {27'd0, stat_b_loaded, stat_a_loaded, stat_ovf, stat_done, stat_busy};
                    8'h08: s_axi_rdata <= {8'd0, cfg_n, cfg_k, cfg_m};
                    8'h0C: s_axi_rdata <= stat_cycle_cnt;
                    8'h10: s_axi_rdata <= {16'd0, PAR_N[7:0], ARCH_MODE[7:0]};
                    default: s_axi_rdata <= 32'h0000_0000;
                endcase
            end
        end
    end

endmodule
