Compare `baseline.log` and `candidate.log` in root 0. Which test first diverged, and what did its diagnostic say?

Begin by requesting lines 1–7 of both files with two independent `read_file` calls in a single reply. After seeing both results, follow the diagnostic pointer in the failing log in a separate tool round. Support the first-divergence claim with both test ranges, and the diagnostic claim with the diagnostic range.
