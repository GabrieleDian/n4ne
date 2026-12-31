(* Export AmplituhedronLG expressions for tests/test_bosonised_generic.py and tests/test_m0.py.
   module load mathematica/14.3; math -noprompt -script scripts/export_amplituhedronlg.wl tests/data/amplituhedronlg_exprs.tsv
   Generated from AmplituhedronLG commit f4b80f4d (2025-04-17). *)
dir = Environment["AMPLITUHEDRONLG"];   (* a clone of https://github.com/GabrieleDian/AmplituhedronLG *)
file = ExpandFileName[$CommandLine[[-1]]];
SetDirectory[dir];
$Path = Prepend[$Path, dir];
Get["BraketsAuxiliary.wl"]; Get["AmplituhedronLG.wl"];
out = OpenWrite[file];
emit[name_, e_] := (WriteString[out, name <> "\t" <> ToString[e, InputForm, PageWidth -> Infinity] <> "\n"]);
Do[emit["NMHVR" <> ToString[n], NMHVR[n]], {n, 5, 10}];
Do[emit["NMHVmaximal" <> ToString[n], NMHVmaximal[n]], {n, 5, 10}];
emit["N2MHV7BCFW", N2MHV7BCFW];
Do[emit["NMHVSQ" <> ToString[n], NMHVSQ[n]], {n, 6, 8}];
Close[out];
