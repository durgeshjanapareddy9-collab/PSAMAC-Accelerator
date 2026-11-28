// study/tb_pool_exhaustive.sv -- all 65,536 input pairs through one pool design.
// Same idea as tb/tb_approx_mul_exhaustive.sv, but the output file is a
// parameter (OUT), so the several hundred pool dumps go to build/study/dump/
// and not to results/.
//   iverilog -g2012 -DMUL=<module> -Ptb_pool_exhaustive.OUT=\"<file>\" ...

`timescale 1ns/1ps

module tb_pool_exhaustive;
    parameter int    N   = 0;
    parameter string OUT = "dump.txt";

    logic [7:0]  a, b;
    logic [15:0] p;
    `MUL #(.N(N)) dut (.a(a), .b(b), .p(p));

    integer fd, ia, ib;
    initial begin
        fd = $fopen(OUT, "w");
        if (fd == 0) begin
            $display("ERROR: cannot open %s", OUT);
            $finish;
        end
        for (ia = 0; ia < 256; ia++)
            for (ib = 0; ib < 256; ib++) begin
                a = ia[7:0];
                b = ib[7:0];
                #1;
                $fdisplay(fd, "%0d", p);       // a outer, b inner: line = a*256 + b
            end
        $fclose(fd);
        $finish;
    end
endmodule
