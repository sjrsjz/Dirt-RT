(* Query-integral and inverse-map checks, independent of renderer execution. *)
$HistoryLength = 0;
root = DirectoryName[DirectoryName[$InputFileName]];
outDir = FileNameJoin[{root, "temp", "hemisphere_alpha_audit_20261006"}];
If[!DirectoryQ[outDir], CreateDirectory[outDir, CreateIntermediateDirectories -> True]];
stream = OpenWrite[FileNameJoin[{outDir, "queries.txt"}]];
emit[label_, value_] := WriteString[stream, label, "\n", ToString[value, InputForm], "\n\n"];
emit["VERSION", $Version];

(* An alpha=1/2 example: Hg:z>0, Ns:x, k=(0,0,1/2). *)
f = Sqrt[1 - x^2]/(1 - x/2)^(5/2);
primitive = TimeConstrained[Integrate[f, x, Assumptions -> -1 < x < 1], 35, "TIMEOUT"];
emit["P5_OVER_2_PRIMITIVE", primitive];
emit["P5_OVER_2_SPECIAL_FUNCTIONS", DeleteDuplicates[Cases[primitive,
  _EllipticF | _EllipticE | _EllipticPi | _Hypergeometric2F1 | _AppellF1, Infinity]]];
emit["P5_OVER_2_QUARTER_QUERY", NIntegrate[2 f, {x, 0, 1}, WorkingPrecision -> 40]];
(* A manifestly real reduction: put x=cos(2 phi), q=1+2 sin(phi)^2. *)
q = 1+2 Sin[phi]^2;
reduced = (-Sin[phi] Cos[phi]/(6 q^(3/2))
  +2 Sin[phi] Cos[phi]/(9 Sqrt[q])
  +EllipticE[phi, -2]/9-EllipticF[phi, -2]/6);
emit["P5_OVER_2_REAL_REDUCTION_CHECK", FullSimplify[
  D[reduced, phi]-Sin[phi]^2 Cos[phi]^2/q^(5/2),
  Assumptions -> 0 < phi < Pi/2]];
emit["P5_OVER_2_REAL_QUERY", N[
  40/9+(64 Sqrt[2]/9) EllipticE[Pi/4, -2]
  -(32 Sqrt[2]/3) EllipticF[Pi/4, -2], 35]];

(* Fully non-axisymmetric query: Ng=(0,0,1), Ns=(4/5,0,3/5). *)
kg = 2/5; ag = 1/5; side = 3/10;
c = 3/5; s = 4/5; hs = c kg + s ag; as = s kg - c ag;
aa = a^2 - kg^2 - ag^2 - side^2;
arc[x_, delta_] := 2 ArcTan[-x, Sqrt[delta]]/Sqrt[delta];
arc2[x_, delta_] := (arc[x, delta] + 2 x/(x^2 + delta))/delta;
lg = arc[ag, aa + kg^2]; ls = arc[as, aa + hs^2];
mg = arc2[ag, aa + kg^2]; ms = arc2[as, aa + hs^2];
j3 = (hs/aa^2 (2 ArcTan[-c, s] + kg lg + hs ls)
  + hs/(2 aa) (kg mg + hs ms) + (c mg + ms)/2);
Do[
  jp = 2 (-1)^(p - 3) D[j3, {a, p - 3}]/Factorial[p - 1];
  closed = N[jp /. a -> 1, 35];
  (* Phi's exact visible interval makes this a direct solid-angle integral. *)
  phiHi[theta_?NumericQ] := If[theta >= ArcSin[4/5], Pi, ArcCos[-c Tan[theta]/s]];
  solidAngle[theta_?NumericQ, v_?NumericQ] := With[
    {width = phiHi[theta], z = Sin[theta], radius = Cos[theta]},
    (c z + s radius Cos[width v]) radius width/
    (1-kg z-radius (ag Cos[width v]+side Sin[width v]))^p];
  direct = NIntegrate[
    solidAngle[theta, v], {theta, 0, ArcSin[4/5], Pi/2}, {v, -1, 1},
    WorkingPrecision -> 30, AccuracyGoal -> 12, PrecisionGoal -> 12,
    MaxRecursion -> 14, Method -> {"GlobalAdaptive", "SymbolicProcessing" -> 0}];
  emit["QUERY_P" <> ToString[p], {closed, direct, Abs[closed-direct]}];
, {p, 3, 6}];
emit["FINISHED", True];
Close[stream];
Exit[];
