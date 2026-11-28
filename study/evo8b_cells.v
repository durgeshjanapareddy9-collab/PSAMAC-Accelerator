// study/evo8b_cells.v -- behavioural models of the generic cells used by the
// EvoApprox8b "_pdk45.v" netlists (build/evoapprox8b/multipliers_8/source_v/).
//
// Why: the plain EvoApprox8b .v files at the pinned commit are corrupted (a
// text replacement was applied twice, giving undefined cell names such as
// NPDKGEPDKGENNAND2X1 in 408 of 500 files). The _pdk45.v copies are clean but
// leave the cells undefined. The functions below are copied from the
// PDKGEN<cell> definitions inside the upstream files themselves.
// study/verify.py checks every resulting netlist against the library's own C
// model on all 65,536 input pairs, so a wrong cell function cannot go unnoticed.

module AND2X1  (input A, input B, output Y);          assign Y = A & B;              endmodule
module NAND2X1 (input A, input B, output Y);          assign Y = ~(A & B);           endmodule
module OR2X1   (input A, input B, output Y);          assign Y = A | B;              endmodule
module NOR2X1  (input A, input B, output Y);          assign Y = ~(A | B);           endmodule
module XOR2X1  (input A, input B, output Y);          assign Y = A ^ B;              endmodule
module XNOR2X1 (input A, input B, output Y);          assign Y = ~(A ^ B);           endmodule
module NAND3X1 (input A, input B, input C, output Y); assign Y = ~((A & B) & C);     endmodule
module NOR3X1  (input A, input B, input C, output Y); assign Y = ~((A | B) | C);     endmodule
module AOI21X1 (input A, input B, input C, output Y); assign Y = ~((A & B) | C);     endmodule
module OAI21X1 (input A, input B, input C, output Y); assign Y = ~((A | B) & C);     endmodule
module MUX2X1  (input A, input B, input S, output Y); assign Y = (A & ~S) | (B & S); endmodule
module INVX1   (input A, output Y);                   assign Y = ~A;                 endmodule
module BUFX2   (input A, output Y);                   assign Y = A;                  endmodule
module HAX1 (input A, input B, output YS, output YC);
    assign YS = A ^ B;
    assign YC = A & B;
endmodule
module FAX1 (input A, input B, input C, output YS, output YC);
    assign YS = (A ^ B) ^ C;
    assign YC = (A & B) | (B & C) | (A & C);
endmodule
