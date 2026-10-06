// Hemisphere-supported alpha=1, four-moment G^-3 closure.
// The cosine integral over Hg intersect Hs is elementary after reducing it
// to the two great-circle boundaries. The response is before the Lambertian 1/pi.
#ifndef HEMISPHERE_G4_GLSL
#define HEMISPHERE_G4_GLSL

#include "/lib/constants.glsl"

// L = integral dtheta / (1-a*cos(theta)-b*sin(theta)), theta in [-pi/2,pi/2].
// M = the same boundary integral with a squared denominator.
vec2 hemisphere_g4_boundary( float a, float d, float p )
{
    p = max( p, 1e-12 );
    float L, M;
    if( a < 0.0 && abs( d ) < 0.02 * a * a )
    {
        // Continuous discriminant-zero limit. The series avoids cancellation.
        float x = d / ( a * a );
        float f = 1.0 / 13.0;
        float m = 7.0 / 15.0;
        for( int i = 5; i >= 0; i-- )
        {
            f = 1.0 / float( 2 * i + 1 ) - x * f;
            m = float( i + 1 ) / float( 2 * i + 3 ) - x * m;
        }
        L = -2.0 * f / a;
        M = -4.0 * m / ( a * a * a );
    }
    else if( d > 0.0 )
    {
        float root = sqrt( d );
        L = 2.0 * atan( root, -a ) / root;
        M = ( L + 2.0 * a / p ) / d;
    }
    else
    {
        float root = sqrt( -d );
        // atanh(root/-a), rationalized to keep the near-one argument accurate.
        L = log( ( -a + root ) * ( -a + root ) / p ) / root;
        M = ( L + 2.0 * a / p ) / d;
    }
    return vec2( L, M );
}

// Taylor coefficients of F(B)=2*atan(sqrt(B+H^2),-a)/sqrt(B+H^2),
// where a^2+H^2=1. Scaling B=A/P prevents large intermediate powers.
void hemisphere_g4_arc_series( float a, float H, out float coeff[9] )
{
    float h2 = H * H;
    if( a < 0.0 && h2 < 0.15 )
    {
        float inva2 = 1.0 / ( a * a );
        float x = h2 * inva2;
        float scale = -2.0 / a;
        for( int n = 0; n <= 8; n++ )
        {
            float sum = 1.0 / float( 2 * n + 1 );
            float term = 1.0;
            for( int i = 1; i <= 24; i++ )
            {
                term *= -x * float( n + i ) / float( i );
                sum += term / float( 2 * ( n + i ) + 1 );
            }
            coeff[n] = scale * sum;
            scale *= -inva2;
        }
    }
    else
    {
        float root = abs( H );
        coeff[0] = 2.0 * atan( root, -a ) / root;
        float rhs = -2.0 * a;
        for( int n = 0; n < 8; n++ )
        {
            coeff[n + 1] = ( rhs - float( 2 * n + 1 ) * coeff[n] ) / ( 2.0 * h2 * float( n + 1 ) );
            rhs = -rhs;
        }
    }
}

// Unit-energy integral of max(Ns.u,0), before division by pi.
// mean must satisfy Ng.mean>0 and |mean|<1. Its tangent component fixes k_t;
// k_g=2d-d^2/b, C=d^3(d-b)^2/(pi*b), d=sqrt(1-|mean_t|^2).
float hemisphere_g4_cosine_response( vec3 mean, vec3 Ng, vec3 Ns )
{
    float b = dot( mean, Ng );
    vec3 tangent = mean - b * Ng;
    float d2 = max( 1.0 - dot( tangent, tangent ), 1e-12 );
    float d = sqrt( d2 );
    float kg = 2.0 * d - d2 / b;
    vec3 k = tangent + kg * Ng;
    float C = d * d2 * ( d - b ) * ( d - b ) / ( PI * b );

    float cosine = clamp( dot( Ng, Ns ), -1.0, 1.0 );
    float sine = length( cross( Ng, Ns ) );
    if( sine < 1e-5 )
        return cosine > 0.0 ? b : 0.0;

    vec3 boundaryAxis = cross( Ng, Ns ) / sine;
    float csLength = sqrt( cosine * cosine + sine * sine );
    cosine /= csLength;
    sine /= csLength;
    // Cross products avoid subtracting nearly equal normals at small tilts.
    float ag = dot( k, cross( boundaryAxis, Ng ) );
    float hs = kg * cosine + ag * sine;
    float as = kg * sine - ag * cosine;
    float P = kg * kg + ag * ag;
    // Factor 1-|k|^2 through the moment parameters for the sharp-lobe limit.
    float A = d2 * ( d - b ) * ( 3.0 * b - d ) / ( b * b );
    float response;
    if( kg < 0.0 && abs( A ) < 0.2 * min( P, kg * kg ) )
    {
        // A=0 is a removable singularity, not a pole of the hemisphere density.
        // f(A)=area+sum h_j*L_j(A); f(0)=0. Evaluate the divided differences
        // from their analytic Taylor coefficients instead of subtracting f(0).
        float rootP = sqrt( P );
        float Hg = kg / rootP;
        float Hs = hs / rootP;
        float cg[9], cs[9];
        hemisphere_g4_arc_series( ag / rootP, Hg, cg );
        hemisphere_g4_arc_series( as / rootP, Hs, cs );
        float B = A / P;
        float derivG = 8.0 * cg[8];
        float derivS = 8.0 * cs[8];
        float second = 7.0 * ( Hg * cg[8] + Hs * cs[8] );
        for( int n = 7; n >= 1; n-- )
        {
            derivG = derivG * B + float( n ) * cg[n];
            derivS = derivS * B + float( n ) * cs[n];
            if( n >= 2 )
                second = second * B + float( n - 1 ) * ( Hg * cg[n] + Hs * cs[n] );
        }
        response = C * ( -Hs * second - cosine * derivG - derivS ) / ( P * rootP );
    }
    else
    {
        float arcP = d2 + ag * ag;
        vec2 g = hemisphere_g4_boundary( ag, d2, arcP );
        vec2 s = hemisphere_g4_boundary( as, A + hs * hs, arcP );
        float area = 2.0 * atan( sine, -cosine );
        // Cancel (d-b)^2 analytically before the sharp-lobe limit is evaluated.
        float v = 3.0 * b - d;
        float CA = d * b * ( d - b ) / ( PI * v );
        float CAA = b * b * b / ( PI * d * v * v );
        response = hs * CAA * ( area + kg * g.x + hs * s.x )
                 + 0.5 * hs * CA * ( kg * g.y + hs * s.y )
                 + 0.5 * C * ( cosine * g.y + s.y );
    }
    return clamp( response, 0.0, 1.0 );
}

// Exact weak limit at mean.Ng=0: the hemisphere density concentrates on
// the geometric horizon. Its circular density is
// (1-|t|^2)^(3/2) / (2*pi*(1-t.u)^2), with tangent mean t.
// The positive-cosine integral remains elementary and continuous.
float hemisphere_g4_horizon_response(vec3 tangent, vec3 Ng, vec3 Ns) {
    vec3 shadingTangent = cross(cross(Ng, Ns), Ng);
    float sine = length(shadingTangent);
    if (sine <= 1e-8) return 0.0;
    float d = sqrt(max(1.0 - dot(tangent, tangent), 0.0));
    float a = dot(tangent, shadingTangent) / sine;
    if (a < 0.0 && d < -0.1 * a) {
        // d+a*atan(d,-a) loses its small positive back-facing tail.
        float x = d / (-a);
        float x2 = x * x;
        float tail = x2 * (1.0/3.0 - x2 * (1.0/5.0
            - x2 * (1.0/7.0 - x2/9.0)));
        return sine * d * tail / PI;
    }
    return sine * (d + a * atan(d, -a)) / PI;
}

#endif
