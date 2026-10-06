(* Symbolic audit of linear-potential hemisphere closures. No renderer changes. *)
$HistoryLength = 0;
root = DirectoryName[DirectoryName[$InputFileName]];
outDir = FileNameJoin[{root, "temp", "hemisphere_alpha_audit_20261006"}];
If[!DirectoryQ[outDir], CreateDirectory[outDir, CreateIntermediateDirectories -> True]];
logFile = FileNameJoin[{outDir, "symbolic.txt"}];
stream = OpenWrite[logFile];
emit[label_, value_] := WriteString[stream, label, "\n", ToString[value, InputForm], "\n\n"];
emit["VERSION", $Version];
assumptions = a > tau > 0 && h < Sqrt[a^2 - tau^2];
d = Sqrt[a^2 - tau^2];
z[2] = 2 Pi/(d (d - h));
Do[z[p] = Together[(-1)^(p - 2) D[z[2], {a, p - 2}]/Factorial[p - 1]], {p, 3, 6}];
mt[p_] := -D[z[p - 1], tau]/D[z[p - 1], a];
mg[p_] := -D[z[p - 1], h]/D[z[p - 1], a];
emit["P3_TANGENT_IDENTITY", FullSimplify[mt[3] == tau/a, Assumptions -> assumptions]];
emit["P3_NORMAL_IDENTITY", FullSimplify[mg[3] == (a^2 - tau^2)/(a (2 Sqrt[a^2 - tau^2] - h)), Assumptions -> assumptions]];
Do[
 emit["Z" <> ToString[p], z[p]];
 emit["MEAN_T_" <> ToString[p], TimeConstrained[FullSimplify[mt[p] /. a -> 1, Assumptions -> 0 < tau < 1 && h < Sqrt[1 - tau^2]], 15, "TIMEOUT"]];
 emit["MEAN_G_" <> ToString[p], TimeConstrained[FullSimplify[mg[p] /. a -> 1, Assumptions -> 0 < tau < 1 && h < Sqrt[1 - tau^2]], 15, "TIMEOUT"]];
, {p, 3, 5}];
emit["P4_AXIS_MEAN", FullSimplify[mg[4] /. {tau -> 0, a -> 1}, Assumptions -> h < 1]];
emit["P4_AXIS_INVERSE_CHECK", FullSimplify[((3 - h)/(2 (h^2 - 3 h + 3)) /. h -> (6 b - 1 - Sqrt[1 + 12 b - 12 b^2])/(4 b)) == b, Assumptions -> 0 < b < 1]];

(* General alpha=2 inverse: r=(d-h)/d, f=r(r+1), k=3f+2. *)
d1 = Sqrt[1-tau^2]; r1 = (d1-h)/d1;
f1 = r1 (r1+1); k1 = 3 f1+2; p1 = (3-d1^2) f1+2;
emit["P4_COMPACT_MOMENT_IDENTITIES", FullSimplify[
  (mt[4] /. a -> 1) == tau k1/p1 &&
  (mg[4] /. a -> 1) == d1 (r1+2)/p1,
  Assumptions -> 0 < tau < 1 && h < d1]];
ff = rr (rr+1); kk = 3 ff+2; ll = rr+2;
pp = kk-ff dd^2;
octic = Expand[(2 b^2 kk (ff+1)+tt^2 ll^2)^2
  -ll^2 (b^2 kk^2+tt^2 ll^2)];
emit["P4_RESULTANT_CHECK", Factor[
  Resultant[tt^2 pp^2+(dd^2-1) kk^2, b pp-dd ll, dd]
  -ff^2 kk^2 octic]];
emit["P4_INVERSE_POLYNOMIAL", Factor[octic]];
poly = Expand[(625/4) (octic /. {b -> 2/5, tt -> 1/5})];
emit["P4_INVERSE_EXAMPLE_POLYNOMIAL", poly];
Do[
  factors = FactorList[poly, Modulus -> prime];
  emit["P4_MOD_" <> ToString[prime], factors];
  emit["P4_DEGREES_" <> ToString[prime], Exponent[#[[1]], rr]& /@ Rest[factors]];
  emit["P4_SQUAREFREE_" <> ToString[prime], PolynomialGCD[poly, D[poly, rr], Modulus -> prime]];
, {prime, {7, 43, 433}}];
(* Manual group-theory inference from the certified modular factors:
   mod 7 proves irreducibility and gives an odd 8-cycle;
   mod 43 gives a 7-cycle, making this transitive degree-8 group primitive;
   mod 433 gives a 5-cycle fixing three points, so Jordan implies A8 subset G.
   Hence G=S8 and the physical inverse is not expressible in radicals.
   This is a theorem-based inference, not a built-in Galois-group computation. *)
physicalR = rr /. FindRoot[poly == 0, {rr, 13/10}, WorkingPrecision -> 40];
physicalD = N[(b kk/Sqrt[b^2 kk^2+tt^2 ll^2]) /.
  {b -> 2/5, tt -> 1/5, rr -> physicalR}, 35];
physicalT = N[(tt dd ll/(b kk)) /.
  {b -> 2/5, tt -> 1/5, rr -> physicalR, dd -> physicalD}, 35];
physicalH = physicalD (1-physicalR);
emit["P4_PHYSICAL_INVERSE_EXAMPLE", {physicalR, physicalT, physicalH}];
emit["P4_PHYSICAL_MOMENTS_CHECK", N[{mt[4], mg[4]} /.
  {a -> 1, tau -> physicalT, h -> physicalH}, 30]];

(* Full-sphere probability marginal of alpha=1, rather than its g^-3 energy.
   The fixed vector in the half-vector map is the probability lobe axis.
   width denotes GGX roughness, avoiding confusion with the entropy alpha. *)
probability2 = (1-kappa^2)/(4 Pi (1-kappa mu)^2);
halfProbability = 4 cosineH (probability2 /. mu -> 2 cosineH^2-1);
ggxProbability = width^2 cosineH/(Pi (1+(width^2-1) cosineH^2)^2);
emit["ALPHA1_GGX_HALF_VECTOR_IDENTITY", FullSimplify[
  (halfProbability /. kappa -> (1-width^2)/(1+width^2)) == ggxProbability,
  Assumptions -> width > 0 && 0 < cosineH < 1]];
slopeProbability = (4/(1+sx^2+sy^2)^2) (probability2 /.
  mu -> (1-sx^2-sy^2)/(1+sx^2+sy^2));
emit["ALPHA1_GGX_STEREOGRAPHIC_IDENTITY", FullSimplify[
  (slopeProbability /. kappa -> (1-width^2)/(1+width^2)) ==
  width^2/(Pi (width^2+sx^2+sy^2)^2),
  Assumptions -> width > 0 && Element[{sx,sy}, Reals]]];
emit["ALPHA1_GGX_PARAMETER_MAP", width^2 == (1-kappa)/(1+kappa)];
emit["FINISHED", True];
Close[stream];
Exit[];
