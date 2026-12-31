(* Tree amplitudes and one-loop integrands of the package loop_amplitudes (Bourjaily, Caron-Huot, Trnka, arXiv:1303.4734, ancillary file),
   from BCFW recursion, at the points written by compare_loop_amplitudes.py. Exact rational arithmetic.
   math -noprompt -script compare_loop_amplitudes.wl <loop_amplitudes.m> <points.m> <out.tsv> *)
args = $ScriptCommandLine; If[Length[args] < 4, args = Prepend[Drop[$CommandLine, Position[$CommandLine, "-script"][[1, 1]] + 1], ""]];
Block[{Print}, Get[args[[2]]]];
points = Get[args[[3]]]; out = OpenWrite[args[[4]]];
value[terms_, w_] := Total[(#[[1]] Det[#[[2]] . Transpose[w]]^4) & /@ terms];
Do[
  {n, k, z, w, loops} = pt;
  Do[
    (* generation, exact evaluation at one point, evaluation in machine precision; the value is "timeout" after 20 minutes *)
    Zs = z;
    {t0, f} = AbsoluteTiming[If[l == 0, treeAmp[n, k], bcfwLoopIntegrand[n, k]]];
    {t1, v} = AbsoluteTiming[TimeConstrained[value[evaluate[f], w], 1200, "timeout"]];
    Zs = N[z]; t2 = First[AbsoluteTiming[TimeConstrained[value[evaluate[f], N[w]], 1200]]];
    WriteString[out, StringRiffle[{n, k, l, Length[f], ToString[t0, CForm], ToString[t1, CForm], ToString[t2, CForm], If[v === "timeout", v, ToString[v, InputForm]]}, "\t"],
      "\n"], {l, loops}], {pt, points}];
Close[out]; Exit[];
