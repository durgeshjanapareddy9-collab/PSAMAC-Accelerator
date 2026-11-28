# Draft email to Rather et al. (not sent; send from your institute address)

**To:** burhan@nitsri.ac.in (corresponding author, as printed in the paper)
**Subject:** Request: Design 1/2 truth tables from "Design of high-performance, accurate, and approximate Dadda-tree multipliers" (Sci. Rep. 15, 41338, 2025)

Dear Dr. Khurshid,

We are students at IIIT Dharwad working on an open-source study of 8×8 approximate
multipliers: truncated Dadda trees, EvoApproxLib and others, characterized with
Yosys/OpenSTA on SkyWater 130 nm. Your Scientific Reports paper (doi:10.1038/s41598-025-25239-2)
is a key reference for us, in particular the observation that image quality depends on the
maximum error distance and how often it occurs.

To compare with your designs fairly, we would be grateful for one of:
- the output table (all 65,536 input pairs) of the proposed approximate multipliers 1 and 2, or
- their VHDL (or a netlist), which we would only simulate to obtain that table.

From the paper's description and Table 5, our model of Design 1 is 4-column truncation
(P0–P3 removed) plus a constant 12. That model gives MED 7.85, NMED 0.00012 and
EDmax 37 for 256 input pairs, matching your reported values. We could not reproduce
Design 2 (MED 15.44, EDmax 62 for 64 pairs), so the exact function would help us avoid
misrepresenting it. We will cite your paper for any use, and will not redistribute the
files without your permission.

If possible, the two MR images used for sharpening and edge detection (Meningioma and
Glioma), or their source, would also let us repeat your exact image cases.

Thank you for your time.

Kind regards,
Janapareddy Syam Sriram Durgesh and Sairam Kesanapalli
IIIT Dharwad

---
Notes for the team:
- **Before sending:** confirm the corresponding author's address on the paper's
  web page.
- **Keep the tone neutral.** Our results (`docs/publication_assessment.md` §10,
  F1) do not support their EDmax-frequency claim at scale, but that is for the
  paper, not this email.
