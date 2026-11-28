// approx_mul_mask.sv -- 8x8 unsigned Dadda multiplier with an arbitrary set of
// dropped partial products and an optional constant correction.
//
// This is a generalisation of approx_mul.sv, used only by the Phase 3
// publication study (study/). approx_mul.sv itself is unchanged.
//
//   KEEP  64-bit mask. Bit i*8+j = 1 keeps the partial product
//         pp(i, j) = a[j] & b[i] (worth 2^(i+j)); 0 replaces it by a constant 0.
//   C     16-bit constant added to the result (0 = no correction). A constant
//         close to the average dropped value cancels the bias of truncation.
//   ZG    zero gating: 1 = add C only when both a and b are non-zero. Without it,
//         0 * x gives C instead of 0, which hurts workloads with many zero
//         operands (post-ReLU CNN activations, zero filter taps).
//
// Families built from it (study/pool.py writes one small wrapper per design):
//   column truncation   KEEP = (i + j >= N)                   (same as approx_mul)
//   BAM-style mask      KEEP = (i >= HBL) and (i + j >= VBL)   (rows and columns)
//   row perforation     KEEP = (i not in the dropped rows)
//   operand truncation  KEEP = (i >= k) and (j >= k)
//   bias-compensated    column truncation plus C (optionally zero-gated)
//
// The tree is the same verified dadda8_reduce for every design; synthesis
// removes the adders whose inputs are constant 0 (constant propagation).
// The constant is added with a behavioral "+" next to the final addition;
// synthesis folds it into the adder. The result wraps modulo 2^16 like any
// 16-bit output (study/pool.py checks that no design in the pool overflows).

module approx_mul_mask #(
    parameter logic [63:0] KEEP = 64'hFFFF_FFFF_FFFF_FFFF,  // which partial products to keep
    parameter logic [15:0] C    = 16'd0,                    // constant correction
    parameter bit          ZG   = 1'b0,                     // 1: no correction if a or b is 0
    parameter int          N    = 0                         // unused; uniform interface only
) (
    input  logic [7:0]  a,
    input  logic [7:0]  b,
    output logic [15:0] p
);
    logic [63:0] pp;

    genvar i, j;
    generate
        for (i = 0; i < 8; i++) begin : g_row          // i = bit of b
            for (j = 0; j < 8; j++) begin : g_col      // j = bit of a
                if (KEEP[i*8 + j]) begin : g_keep
                    assign pp[i*8 + j] = a[j] & b[i];
                end else begin : g_drop
                    assign pp[i*8 + j] = 1'b0;
                end
            end
        end
    endgenerate

    logic [15:0] row0, row1;
    dadda8_reduce u_tree (
        .pp   (pp),
        .row0 (row0),
        .row1 (row1)
    );

    // Correction: C, or 0 when zero gating is on and an operand is zero.
    logic [15:0] corr;
    assign corr = (ZG && (a == 8'd0 || b == 8'd0)) ? 16'd0 : C;

    assign p = row0 + row1 + corr;
endmodule
