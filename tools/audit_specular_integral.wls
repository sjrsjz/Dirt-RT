(* wolframscript -file tools/audit_specular_integral.wls *)
ClearAll["Global`*"];
verify[name_, value_] := (Print[name, " ", value]; If[!TrueQ[value], Exit[1]]);
emit[name_, value_] := Print[name, " ", InputForm[value]];

domain = Element[{k, z}, Reals] && 0 < k < 1 && -1 < z < 1;
u = (z+k)/(1+k z);
verify["Affine pullback", FullSimplify[
    (1-k^2)^2 D[u,z]/(1-k u)^3 == 1+k z, domain]];
verify["Normalized mass", Integrate[(1+k z)/2, {z,-1,1}] == 1];
verify["First axial moment", Integrate[u(1+k z)/2, {z,-1,1},
    Assumptions -> 0<k<1] == k];

depthMoment = (1-k)^2/k^2 ((1+k)^2/(2 k) Log[(1+k)/(1-k)] - (1+2 k));
verify["Second depth moment", FullSimplify[
    Integrate[(1-u)^2 (1+k z)/2, {z,-1,1}, Assumptions -> 0<k<1] == depthMoment, 0<k<1]];
verify["Weighted spherical cap", FullSimplify[
    Integrate[(1+p z)/2, {z,h,1}] == (1-h)/2 + p(1-h^2)/4]];

den = a-b Cos[phi];
disc = a^2-b^2;
arcDomain = Element[{a,b,phi,m},Reals] && a>b>=0;
verify["Azimuth recurrence", FullSimplify[b D[Sin[phi]/den^m,phi] ==
    m disc/den^(m+1) + (1-2m)a/den^m + (m-1)/den^(m-1), arcDomain]];
j1 = 2 ArcTan[Sqrt[(a+b)/(a-b)] Tan[phi/2]]/Sqrt[disc];
verify["Azimuth primitive", FullSimplify[D[j1,phi] == 1/den,
    arcDomain && -Pi<phi<Pi]];
verify["Full-ring third reciprocal power", FullSimplify[
    D[2 Pi/Sqrt[disc],{a,2}]/2 == Pi (2 a^2+b^2)/disc^(5/2), arcDomain]];

(* On a fixed NoL ring, tan(phi/2) makes both squared Fresnel cosines
   quadratic over 1+x^2. Multiplying by this denominator leaves a quartic
   under the radical, so the general Fresnel azimuth lies on an elliptic curve. *)
cosineNumerator = va (1+x^2) + vb (1-x^2) + 2 vc x;
snellNumerator = (1-eta^2) (1+x^2) + eta^2 cosineNumerator;
verify["Schlick azimuth radical degree", Exponent[cosineNumerator(1+x^2),x] == 4];
verify["Dielectric azimuth radical degree", Exponent[cosineNumerator snellNumerator,x] == 4];

root[l_, alpha_] := Sqrt[alpha^2+(1-alpha^2)l^2];
mask[t_, v_] := (1+v)t/(v+t);
verify["Inverted Smith ratio", FullSimplify[mask[y v/(1+v-y), v] == y,
    0<v<=1 && 0<y<1]];
l0 = alpha t/Sqrt[1-(1-alpha^2)t^2];
verify["Inverted Smith cosine", FullSimplify[l0/root[l0, alpha] == t,
    0<t<1 && 0<alpha<=1]];

(* Independent quadrature in the original solid angle for a normal view and
   axial moments. The third case crosses the total-reflection threshold. *)
fresnel[c_, tc_, eta_] := (((eta c-tc)/(eta c+tc))^2 + ((eta tc-c)/(eta tc+c))^2)/2;
reference[k_, alpha_, eta_, axial_] := Module[{c, tc, a, b2, marginal, ranges},
    c = Sqrt[(1+l)/2];
    tc = Sqrt[Max[0,1-eta^2 (1-l)/2]];
    a = 1-k axial l;
    b2 = k^2 (1-axial^2) (1-l^2);
    marginal = (1-k^2)^2 (2 a^2+b2)/(4 (a^2-b2)^(5/2));
    ranges = If[eta>Sqrt[2], {l,0,1-2/eta^2,1}, {l,0,1}];
    NIntegrate[Evaluate[marginal 2 l/(l+root[l,alpha]) fresnel[c,tc,eta]],
        Evaluate[ranges], WorkingPrecision->42, PrecisionGoal->30]];
emit["Normal-view dielectric A", reference[2/5,4/5,2/3,1]];
emit["Normal-view dielectric B", reference[9999/10000,3/10,10/13,1]];
emit["Normal-view dielectric C", reference[0,1/5,3/2,1]];
emit["Normal-view dielectric D", reference[99/100,3/10,10/13,4/5]];
