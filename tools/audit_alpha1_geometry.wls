(* Exact identities of the four-moment alpha=1 auxiliary MaxEnt family.
   Global Gaussian / light-cone identities are separated from hemisphere ones. *)
$HistoryLength = 0;
root = DirectoryName[DirectoryName[$InputFileName]];
outDir = FileNameJoin[{root, "temp", "alpha1_geometry_audit_20261006"}];
If[!DirectoryQ[outDir], CreateDirectory[outDir, CreateIntermediateDirectories -> True]];
stream = OpenWrite[FileNameJoin[{outDir, "symbolic.txt"}]];
emit[label_, value_] := WriteString[stream, label, "\n", ToString[value, InputForm], "\n\n"];
check[label_, expression_, assumptions_:True] := emit[label,
  TimeConstrained[FullSimplify[expression, Assumptions -> assumptions], 20, "TIMEOUT"]];
emit["VERSION", $Version];

check["GLOBAL_PARTITION", 2 Pi Integrate[(a-k z)^(-2), {z,-1,1},
  Assumptions -> a > k > 0] == 4 Pi/(a^2-k^2), a > k > 0];
eta = DiagonalMatrix[{1,-1,-1,-1}];
moment = {w,vx,vy,vz};
invariant = moment.eta.moment;
invAssumptions = w > 0 && invariant > 0 && Element[moment, Reals];
natural = 2 moment/invariant;
check["GLOBAL_INVERSE_INVOLUTION", 2 natural/(natural.eta.natural) == moment,
  invAssumptions];
check["GLOBAL_PARTITION_IN_MOMENTS", 4 Pi/(natural.eta.natural) == Pi invariant,
  invAssumptions];
check["GLOBAL_HOMOGENEITY", natural.eta.moment == 2, invAssumptions];

pauli = {{{0,1},{1,0}}, {{0,-I},{I,0}}, {{1,0},{0,-1}}};
covariance = (w IdentityMatrix[2]+vx pauli[[1]]+vy pauli[[2]]+vz pauli[[3]])/2;
check["GAUSSIAN_COVARIANCE_DETERMINANT", Det[covariance] == invariant/4];
check["GAUSSIAN_PRECISION", Inverse[covariance] ==
  natural[[1]] IdentityMatrix[2]-Sum[natural[[j+1]] pauli[[j]],{j,3}], invAssumptions];
check["GAUSSIAN_MEAN_MOMENTS", Join[{Tr[covariance]},
  Table[Tr[covariance.pauli[[j]]],{j,3}]] == moment];

(* Fisher metric: logarithmic invariant scale times Klein-model H^3 shape.
   Rotation invariance lets the shape be placed on the z axis for this check. *)
shapeCovariance = covariance /. {w -> s/Sqrt[1-k^2], vx -> 0,
  vy -> 0, vz -> s k/Sqrt[1-k^2]};
shapeDifferential = ((ds/Sqrt[1-k^2]+s k dk/(1-k^2)^(3/2)) IdentityMatrix[2]
  +(s dx/Sqrt[1-k^2]) pauli[[1]]+(s dy/Sqrt[1-k^2]) pauli[[2]]
  +(k ds/Sqrt[1-k^2]+s dk/(1-k^2)^(3/2)) pauli[[3]])/2;
check["GAUSSIAN_FISHER_SCALE_HYPERBOLIC_PRODUCT", Tr[
  Inverse[shapeCovariance].shapeDifferential.Inverse[shapeCovariance].shapeDifferential]
  == 2 ds^2/s^2+2 ((dx^2+dy^2)/(1-k^2)+dk^2/(1-k^2)^2),
  s > 0 && -1 < k < 1 && Element[{ds,dx,dy,dk},Reals]];

(* The common phase is integrated over a 4 Pi range in Hopf coordinates. *)
hopf = {Sqrt[r] Cos[theta/2] Cos[(psi+phi)/2],
        Sqrt[r] Cos[theta/2] Sin[(psi+phi)/2],
        Sqrt[r] Sin[theta/2] Cos[(psi-phi)/2],
        Sqrt[r] Sin[theta/2] Sin[(psi-phi)/2]};
jacobian = Det[Table[D[hopf[[i]],variable],{i,4},{variable,{r,theta,phi,psi}}]];
check["HOPF_MEASURE_JACOBIAN", jacobian^2 == (r Sin[theta]/16)^2,
  r > 0 && Element[{theta,phi,psi},Reals]];
check["HOPF_PUSHFORWARD_NORMALIZATION",
  (Pi/4)/(Pi^2 Det[covariance]) == 1/(Pi invariant), invAssumptions];

(* Generating function of R(1,u), in ordinary Euclidean dot-product notation. *)
generating = 1/(1-w t0-vx tx-vy ty-vz tz
  +(invariant/4) (t0^2-tx^2-ty^2-tz^2));
testVariables = {t0,tx,ty,tz}; zeroRules = Thread[testVariables -> 0];
meanFromGenerator = (D[generating,#]& /@ testVariables) /. zeroRules;
secondFromGenerator = Table[D[generating,testVariables[[i]],testVariables[[j]]],
  {i,4},{j,4}] /. zeroRules;
check["GENERATING_FUNCTION_FIRST_MOMENT", meanFromGenerator == moment];
check["GENERATING_FUNCTION_SECOND_MOMENT", secondFromGenerator ==
  2 Outer[Times,moment,moment]-(invariant/2) eta];
check["SPATIAL_GAUSSIAN_EXPONENTIAL_MIXTURE", (generating /. t0 -> 0) ==
  1/(1-{vx,vy,vz}.{tx,ty,tz}-(invariant/4) ({tx,ty,tz}.{tx,ty,tz}))];
radialYukawa = Exp[-a r]/r;
check["YUKAWA_RADIAL_EQUATION", D[radialYukawa,{r,2}]+2 D[radialYukawa,r]/r
  == a^2 radialYukawa, r > 0];

(* Joint-model KL is the complex-Gaussian KL, rather than angular-energy KL. *)
otherMoment = {ww,xx,yy,zz}; otherInvariant = otherMoment.eta.otherMoment;
otherCovariance = (ww IdentityMatrix[2]+xx pauli[[1]]+yy pauli[[2]]+zz pauli[[3]])/2;
check["JOINT_KL_TRACE_TERM", Tr[Inverse[otherCovariance].covariance] ==
  2 moment.eta.otherMoment/otherInvariant,
  invariant > 0 && otherInvariant > 0];

(* Every spatial projection is an asymmetric Laplace variable. *)
scalePlus = (Sqrt[q+x^2]+x)/2;
scaleMinus = (Sqrt[q+x^2]-x)/2;
check["PROJECTION_LAPLACE_GENERATOR", (1-scalePlus t) (1+scaleMinus t)
  == 1-x t-q t^2/4, q > 0 && Element[x,Reals]];
closedCosine = (Sqrt[q+x^2]+x)^2/(4 Sqrt[q+x^2]);
check["POSITIVE_PART_COSINE_RESPONSE", scalePlus^2/(scalePlus+scaleMinus)
  == closedCosine, q > 0 && Element[x,Reals]];
check["PAPER_GLOBAL_COSINE_RESPONSE", (closedCosine /. {q -> w^2 (1-rho^2),x -> w rho c})
  == w ((1-rho^2+2 rho^2 c^2)/(4 Sqrt[1-rho^2+rho^2 c^2])+rho c/2),
  w > 0 && 0 < rho < 1 && -1 < c < 1];

(* Half-cone / hemisphere moment inversion and entropy. *)
hemiAssumptions = w > 0 && vg > 0 && w^2 > vt^2+vg^2 && Element[{w,vt,vg},Reals];
momentD = Sqrt[w^2-vt^2];
hemiNatural = {w/(momentD (momentD-vg)),
  vt/(momentD (momentD-vg)), 0, (2 vg-momentD)/(vg (momentD-vg))};
delta = 1/(momentD-vg);
check["HEMISPHERE_DELTA", hemiNatural[[1]]^2-hemiNatural[[2]]^2 == delta^2,
  hemiAssumptions];
check["HEMISPHERE_PARTITION_IN_MOMENTS", 2 Pi/(delta (delta-hemiNatural[[4]]))
  == 2 Pi vg (momentD-vg), hemiAssumptions];
check["HEMISPHERE_HOMOGENEITY", hemiNatural.eta.{w,vt,0,vg} == 2, hemiAssumptions];
check["HEMISPHERE_DUAL_CAUSAL_TYPE", hemiNatural.eta.hemiNatural
  == (3 vg-momentD)/(vg^2 (momentD-vg)), hemiAssumptions];
hemiEntropy = 2+Log[2 Pi vg (momentD-vg)];
check["HEMISPHERE_ENTROPY_GRADIENT", {D[hemiEntropy,w],-D[hemiEntropy,vt],
  0,-D[hemiEntropy,vg]} == hemiNatural, hemiAssumptions];

(* Lorentz-covariant extension to any spherical cap G.P<0, G.G=-1. *)
capMoment = {cw,0,0,cv};
capNormal = {cut,0,0,1}/Sqrt[1-cut^2];
capQ = -(capMoment.eta.capNormal);
capD = Sqrt[capMoment.eta.capMoment+capQ^2];
capNatural = capMoment/(capD (capD-capQ))-(capD-capQ) capNormal/(capQ capD);
capAssumptions = -1 < cut < 1 && cw > 0 && cw^2 > cv^2 && cv > cut cw;
check["CAP_NORMAL_SPACELIKE", capNormal.eta.capNormal == -1, -1 < cut < 1];
check["CAP_MOMENT_ENTROPY_GRADIENT", {D[2+Log[2 Pi capQ (capD-capQ)],cw],
  0,0,-D[2+Log[2 Pi capQ (capD-capQ)],cv]} == capNatural, capAssumptions];
emit["FINISHED", True];
Close[stream];
Exit[];
