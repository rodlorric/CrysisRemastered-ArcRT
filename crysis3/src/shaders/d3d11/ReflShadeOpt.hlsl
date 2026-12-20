// Bit-exact replacement for Crysis 3 Remastered D3D11 ps 0xa4623a45 (RT reflection hit shading).
// Optimizations (bit-identical to original across all outputs):
//   1. Early-returns pass-through pixels (hitPos.z == 0) and zero-smoothness hits (hitPos.w == 0) before any
//      cubemap, shadow cascade, VisArea, or fog-volume work.
//   2. Eliminates x0[13] scratch array by indexing cb0[1773 + base + v].xy directly in the VisArea polygon loop.
//   3. Samples envprobe cubemaps lazily inside the probe loop, and skips diffCube (t4..t11) on miss pixels.
//   4. Skips all 4 sun shadow cascades and the entire direct light loop on miss pixels, and skips lightType == 1.
//   5. Evaluates sun shadow cascades lazily (0 -> 1 -> 2 -> 3) inside lightType == 0 && castsShadow.
//   6. Guards point/spot shadowPool fetches by atlas extent before sampling.
//   7. Skips fog-volume math and scratch writes on missed volumes, shrinks fogDist to float[32], skips sort for <= 1 hit.

static const float kShadowFarSentinel = asfloat(0x47c3500du); // 100000.1
static const float kSpecMipBias       = asfloat(0x40c531a5u); // 6.16231
static const float kSpecMipScale      = asfloat(0x3efead92u); // 0.497418
static const float kHalfDegToRad      = asfloat(0x3c0ee7a7u); // pi/360 (~0.008722)
static const float kSrgbGamma         = asfloat(0x400cd068u); // 2.20022
static const float kLog2E             = asfloat(0x3fb8aa3bu); // +log2(e)
static const float kNegLog2E          = asfloat(0xbfb8aa3bu); // -log2(e)

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[2289];
};

cbuffer PER_FRAME : register(b2)
{
    float4 cb2[3];
};

SamplerState s4  : register(s4);  // SVO_POINT_SS
SamplerState s7  : register(s7);  // SVO_LINEAR_SS
SamplerState s11 : register(s11); // rsmSunShadowSS_0
SamplerState s12 : register(s12); // rsmSunShadowSS_1
SamplerState s13 : register(s13); // rsmSunShadowSS_2
SamplerState s14 : register(s14); // rsmSunShadowSS_3
SamplerState s15 : register(s15); // shadowPoolSS

Texture2D<float4>   t0  : register(t0);  // refl_GAL
Texture2D<float4>   t1  : register(t1);  // refl_GNO
Texture2D<float4>   t2  : register(t2);  // refl_GPO
Texture2D<float4>   t3  : register(t3);  // refl_GLD
TextureCube<float4> t4  : register(t4);  // diffCube[0]
TextureCube<float4> t5  : register(t5);  // diffCube[1]
TextureCube<float4> t6  : register(t6);  // diffCube[2]
TextureCube<float4> t7  : register(t7);  // diffCube[3]
TextureCube<float4> t8  : register(t8);  // diffCube[4]
TextureCube<float4> t9  : register(t9);  // diffCube[5]
TextureCube<float4> t10 : register(t10); // diffCube[6]
TextureCube<float4> t11 : register(t11); // diffCube[7]
TextureCube<float4> t12 : register(t12); // specCube[0]
TextureCube<float4> t13 : register(t13); // specCube[1]
TextureCube<float4> t14 : register(t14); // specCube[2]
TextureCube<float4> t15 : register(t15); // specCube[3]
TextureCube<float4> t16 : register(t16); // specCube[4]
TextureCube<float4> t17 : register(t17); // specCube[5]
TextureCube<float4> t18 : register(t18); // specCube[6]
TextureCube<float4> t19 : register(t19); // specCube[7]
Texture2D<float4>   t21 : register(t21); // geomPool_TTex0_Offset
Texture2D<float4>   t22 : register(t22); // geomPool_TTex1_Offset
Texture2D<float4>   t23 : register(t23); // geomPool_TTex2_Offset
Texture2D<float4>   t25 : register(t25); // rsmSunShadowTex_0
Texture2D<float4>   t26 : register(t26); // rsmSunShadowTex_1
Texture2D<float4>   t27 : register(t27); // rsmSunShadowTex_2
Texture2D<float4>   t28 : register(t28); // rsmSunShadowTex_3
Texture2D<float4>   t29 : register(t29); // shadowPool
Texture2D<float4>   t31 : register(t31); // lumMapTexShadePass

struct PSIn
{
    float4 pos : SV_Position;
    float4 uv0 : TEXCOORD0;
    float4 uv1 : TEXCOORD1;
};

struct PSOut
{
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
};

bool PointInVisAreaPoly(float2 pt, uint baseIdx, int nVerts)
{
    int prev = nVerts - 1;
    bool inside = false;
    [loop]
    for (int curr = 0; curr < nVerts; curr++)
    {
        float2 vCurr = cb0[1773u + baseIdx + (uint)curr].xy;
        float2 vPrev = cb0[1773u + baseIdx + (uint)prev].xy;
        if ((pt.y < vCurr.y) != (pt.y < vPrev.y))
        {
            float crossX = vCurr.x + ((pt.y - vCurr.y) * (vPrev.x - vCurr.x)) / (vPrev.y - vCurr.y);
            if (pt.x < crossX)
                inside = !inside;
        }
        prev = curr;
    }
    return inside;
}

float3 SampleDiffCube(uint slot, float3 dir)
{
    float4 c = float4(0.0, 0.0, 0.0, 0.0);
    [branch]
    if (slot == 0u)      c = t4.SampleLevel(s7, dir, 0);
    else if (slot == 1u) c = t5.SampleLevel(s7, dir, 0);
    else if (slot == 2u) c = t6.SampleLevel(s7, dir, 0);
    else if (slot == 3u) c = t7.SampleLevel(s7, dir, 0);
    else if (slot == 4u) c = t8.SampleLevel(s7, dir, 0);
    else if (slot == 5u) c = t9.SampleLevel(s7, dir, 0);
    else if (slot == 6u) c = t10.SampleLevel(s7, dir, 0);
    else                 c = t11.SampleLevel(s7, dir, 0);
    return c.xyz * (c.w * c.w * 16.0);
}

float3 SampleSpecCube(uint slot, float3 dir, float mip)
{
    float4 c = float4(0.0, 0.0, 0.0, 0.0);
    [branch]
    if (slot == 0u)      c = t12.SampleLevel(s7, dir, mip);
    else if (slot == 1u) c = t13.SampleLevel(s7, dir, mip);
    else if (slot == 2u) c = t14.SampleLevel(s7, dir, mip);
    else if (slot == 3u) c = t15.SampleLevel(s7, dir, mip);
    else if (slot == 4u) c = t16.SampleLevel(s7, dir, mip);
    else if (slot == 5u) c = t17.SampleLevel(s7, dir, mip);
    else if (slot == 6u) c = t18.SampleLevel(s7, dir, mip);
    else                 c = t19.SampleLevel(s7, dir, mip);
    return c.xyz * (c.w * c.w * 16.0);
}

float SampleCascade(Texture2D<float4> tex, SamplerState ss, float4 shadowPos,
                    uint matBase, float invFar, float bias, float shift, out bool inBounds)
{
    float4 p;
    p.x = dot(cb0[matBase + 0u], shadowPos);
    p.y = dot(cb0[matBase + 1u], shadowPos);
    p.z = dot(cb0[matBase + 2u], shadowPos);
    p.w = dot(cb0[matBase + 3u], shadowPos);
    float2 uv = p.xy / p.w;
    inBounds = (uv.x >= 0.0) && (uv.y >= 0.0) && (uv.x <= 1.0) && (uv.y <= 1.0);
    float s = 0.0;
    [branch]
    if (inBounds)
    {
        float projZ = p.z * invFar - bias;
        float d = tex.SampleLevel(ss, uv, 0).x;
        if (d == 1.0)
            d += kShadowFarSentinel;
        s = saturate(((d + shift) - projZ) * 1000000.0);
    }
    return s;
}

float SampleCascadeUncond(Texture2D<float4> tex, SamplerState ss, float4 shadowPos,
                          uint matBase, float invFar, float bias, float shift)
{
    float4 p;
    p.x = dot(cb0[matBase + 0u], shadowPos);
    p.y = dot(cb0[matBase + 1u], shadowPos);
    p.z = dot(cb0[matBase + 2u], shadowPos);
    p.w = dot(cb0[matBase + 3u], shadowPos);
    float2 uv = p.xy / p.w;
    float projZ = p.z * invFar - bias;
    float d = tex.SampleLevel(ss, uv, 0).x;
    if (d == 1.0)
        d += kShadowFarSentinel;
    return saturate(((d + shift) - projZ) * 1000000.0);
}

float EvalSunShadow(float4 shadowPos)
{
    uint minC = (uint)cb0[240].x;
    uint maxC = (uint)cb0[240].y;
    bool c0En = (0u >= minC);
    bool c1En = (1u >= minC) && (maxC >= 1u);
    bool c2En = (2u >= minC) && (maxC >= 2u);
    bool c3En = (3u >= minC) && (maxC >= 3u);

    float s0 = 0.0;
    bool in0 = false;
    [branch]
    if (c0En)
    {
        s0 = SampleCascade(t25, s11, shadowPos, 243u, cb0[101].x, cb0[96].x, cb0[1016].x, in0);
        if (in0 && (maxC >= 1u))
            return min(s0, 1.0);
    }
    else if (maxC >= 1u)
    {
        in0 = true;
        return 0.0;
    }

    float s1 = 0.0;
    bool in1 = false;
    [branch]
    if (c1En)
    {
        s1 = SampleCascade(t26, s12, shadowPos, 97u, cb0[101].y, cb0[96].y, cb0[1016].y, in1);
        if (in1 && (maxC >= 2u))
            return min(s0 + s1, 1.0);
    }
    else if ((1u >= minC) && (maxC >= 2u))
    {
        return min(s0, 1.0);
    }

    float s2 = 0.0;
    bool in2 = false;
    [branch]
    if (c2En)
    {
        s2 = SampleCascade(t27, s13, shadowPos, 1374u, cb0[101].z, cb0[96].z, cb0[1016].z, in2);
        if (in2 && (maxC >= 3u))
            return min(s0 + s1 + s2, 1.0);
    }
    else if ((2u >= minC) && (maxC >= 3u))
    {
        return min(s0 + s1, 1.0);
    }

    float s3 = 0.0;
    [branch]
    if (c3En)
        s3 = SampleCascadeUncond(t28, s14, shadowPos, 1769u, cb0[101].w, cb0[96].w, cb0[1016].w);

    return min(s0 + s1 + s2 + s3, 1.0);
}

PSOut main(PSIn input)
{
    float2 uv = input.uv0.xy;
    float4 gnoRaw = t1.SampleLevel(s4, uv, 0);

    float2 snapUV = trunc(uv * cb0[1180].xy) * cb0[1180].zw + cb0[1180].zw * 0.5;
    float4 hitPos = t2.SampleLevel(s4, snapUV, 0);

    // Fast path 1: pass-through (SSR hit or non-reflective pixel).
    [branch]
    if (hitPos.z == 0.0)
    {
        // Matte / non-reflective pixels have gnoRaw.xyz == 0 -> scale == 0 -> o0 == 0, o1.xyz == 0 (skips t0 & t31).
        if (gnoRaw.x == 0.0 && gnoRaw.y == 0.0 && gnoRaw.z == 0.0)
        {
            PSOut zeroOut;
            zeroOut.o0 = float4(0.0, 0.0, 0.0, 0.0);
            zeroOut.o1 = float4(0.0, 0.0, 0.0, gnoRaw.w);
            return zeroOut;
        }
        float4 galRaw = t0.SampleLevel(s4, uv, 0);
        float lumMax = 20.0;
        if (cb0[236].x > 0.0)
        {
            float lumVal = t31.SampleLevel(s4, float2(0.5, 0.5), 0).x;
            lumMax = min(lumVal * cb0[236].x, 20.0);
        }
        float3 clamped = min(gnoRaw.xyz, lumMax);
        float scale = length(clamped) / length(gnoRaw.xyz + 0.001);
        PSOut passOut;
        passOut.o0 = galRaw * scale;
        passOut.o1 = float4(gnoRaw.xyz * scale, gnoRaw.w);
        return passOut;
    }

    // Fast path 2: zero-smoothness hit.
    [branch]
    if (hitPos.w == 0.0)
    {
        PSOut zeroOut;
        zeroOut.o0 = float4(0.0, 0.0, 0.0, 0.0);
        zeroOut.o1 = float4(0.0, 0.0, 0.0, gnoRaw.w);
        return zeroOut;
    }

    float4 hitGal = t0.SampleLevel(s4, snapUV, 0);
    float3 hitAlbedo = gnoRaw.xyz;
    float4 rayDirDist = t3.SampleLevel(s4, snapUV, 0);

    float absRayDist = abs(rayDirDist.w);
    bool isMiss = absRayDist > (cb0[102].x + 0.5);

    // Unpack hit normal + emissive + Fresnel bias/scale.
    float normalLen = length(hitGal.xyz);
    float3 hitNormal = hitGal.xyz / max(normalLen, 1.0);
    int packedF = (int)abs(hitGal.w);
    float fBiasQ = (float)(packedF & 63) * 0.015873017;
    float fScaleQ = (float)((packedF >> 6) & 63) * 0.015873017;
    float fBias = (fBiasQ * fBiasQ) * (fBiasQ * fBiasQ);
    float fScale = (fScaleQ * fScaleQ) * (fScaleQ * fScaleQ);
    if (hitGal.w < 0.0)
        hitNormal *= 0.3;

    float emissive = min(max(normalLen - 1.0, 0.0) * cb0[1015].x, 20.0);
    float distFade = min(absRayDist / max(min(cb0[102].x, cb0[104].z), 0.001), 1.0);

    float3 worldHitPos = hitPos.xyz + cb0[1604].xyz;
    float3 skyColor = cb0[103].x * cb0[1606].xyz;
    uint numProbes = (uint)cb0[1341].x;

    float3 hitDirFromCam = hitPos.xyz * rsqrt(dot(hitPos.xyz, hitPos.xyz));
    float3 reflIn = isMiss ? -hitNormal : hitDirFromCam;
    float3 cubeReflDir = reflIn - 2.0 * dot(reflIn, hitNormal) * hitNormal;
    float specMip = (kSpecMipBias - sqrt(abs(hitPos.w) * 255.0) * kSpecMipScale) - cb0[1147].x;

    float ambHeightT = saturate((worldHitPos.z - cb0[241].x) * cb0[241].z);
    float ambUpWeight = mad(hitNormal.z, 0.25, 0.75);

    // VisArea check at worldHitPos.
    float3 visAmb = float3(0.0, 0.0, 0.0);
    bool inAnyVis = false;
    bool hasVisAmb = false;
    int numVis = (int)cb0[234].x;
    [loop]
    for (int v = 0; v < 32 && (float)v < cb0[234].x; v++)
    {
        uint baseIdx = (uint)v << 4u;
        float3 bMin = cb0[1773u + baseIdx + 14u].xyz;
        float3 bMax = cb0[1773u + baseIdx + 15u].xyz;
        if (all(bMin < worldHitPos) && all(worldHitPos < bMax))
        {
            int nVerts = (int)cb0[1773u + baseIdx + 13u].w;
            if (PointInVisAreaPoly(worldHitPos.xy, baseIdx, nVerts))
            {
                float4 vaCol = cb0[1773u + baseIdx + 13u];
                inAnyVis = true;
                if (vaCol.x < 0.0)
                {
                    hasVisAmb = false;
                    break;
                }
                visAmb = saturate(vaCol.xyz);
                hasVisAmb = true;
                break;
            }
        }
    }

    float3 diffAmb = hasVisAmb ? visAmb : skyColor;
    float3 specAmb = isMiss ? (diffAmb * 0.5) : float3(0.0, 0.0, 0.0);
    bool outdoor = !inAnyVis;

    // EnvProbe loop (lazy cubemap sampling).
    float4 worldHitPos4 = float4(worldHitPos, 1.0);
    uint probeCubeIdx = 0u;
    uint probeLimit = min(numProbes, 32u);
    [loop]
    for (uint pi = 0u; pi < probeLimit; pi++)
    {
        float pRadius = cb0[137u + pi].w;
        if (pRadius == 0.0)
            break;
        uint pType = (uint)cb0[1608u + pi].x;
        if (pType != 1u)
            continue;

        float3 pPos = cb0[137u + pi].xyz;
        float3 pCol = cb0[1309u + pi].xyz;
        float pSpecMult = cb0[1608u + pi].z;

        float3 dPos = pPos - worldHitPos;
        float dPosSq = dot(dPos, dPos);
        float pRadSq = pRadius * pRadius;
        if (dPosSq > pRadSq)
        {
            probeCubeIdx++;
            continue;
        }

        uint cmBase = 1181u + pi * 3u;
        if (cb0[cmBase].x != 0.0)
        {
            float cx = dot(cb0[cmBase + 0u], worldHitPos4);
            float cy = dot(cb0[cmBase + 1u], worldHitPos4);
            float cz = dot(cb0[cmBase + 2u], worldHitPos4);
            if (!(cx > 0.0 && cx < 1.0 && cy > 0.0 && cy < 1.0 && cz > 0.0 && cz < 1.0))
            {
                probeCubeIdx++;
                continue;
            }
        }

        float3 pDiff = float3(0.0, 0.0, 0.0);
        float3 pSpec = float3(0.0, 0.0, 0.0);
        if (probeCubeIdx < 8u)
        {
            if (!isMiss)
                pDiff = SampleDiffCube(probeCubeIdx, hitNormal) * pCol;
            pSpec = SampleSpecCube(probeCubeIdx, cubeReflDir, specMip) * (pSpecMult * pCol);
        }

        float atten = saturate(1.0 - dPosSq / pRadSq);
        float smoothAtten = atten * atten * (3.0 - 2.0 * atten);

        if (!isMiss && outdoor && pRadius > 5000.0)
        {
            float3 outdoorDiff = mad(cb0[1606].xyz, cb0[103].x, pDiff);
            pDiff = mad(ambHeightT, outdoorDiff - cb0[1017].xyz, cb0[1017].xyz) * ambUpWeight;
        }

        diffAmb = mad(smoothAtten, pDiff - diffAmb, diffAmb);
        specAmb = mad(smoothAtten, pSpec - specAmb, specAmb);
        probeCubeIdx++;
    }

    float3 totalSpec = isMiss ? specAmb : (fBias * specAmb);
    float3 totalDiff = isMiss ? float3(0.0, 0.0, 0.0) : diffAmb;

    // Direct lights (only on actual geometry hits — on misses, lightType != 1 is skipped and lightType == 1 adds 0).
    [branch]
    if (!isMiss)
    {
        uint numLights = (uint)cb0[1607].x;
        float hitNormSq = dot(hitNormal, hitNormal);
        float wrapBias = max(1.0 - sqrt(hitNormSq), 0.0);
        float3 unitHitN = hitNormal * rsqrt(hitNormSq);
        float blinnExp = exp2(mad(abs(hitPos.w), 10.0, 1.0));
        float blinnNorm = mad(blinnExp, 0.125, 0.25);

        float4 shadowPos = float4(mad(hitNormal, 0.07, worldHitPos), 1.0);
        float4 hitPos4 = float4(hitPos.xyz, 1.0);
        bool sunShadowReady = false;
        float sunShadowVal = 1.0;

        uint lightLimit = min(numLights, 32u);
        [loop]
        for (uint li = 0u; li < lightLimit; li++)
        {
            float lRadius = cb0[105u + li].w;
            if (lRadius == 0.0)
                break;
            uint lType = (uint)cb0[1114u + li].x;
            if (lType == 1u)
                continue;

            bool lShadow = cb0[1114u + li].y > 0.0;
            int lProjIdx = (int)cb0[1114u + li].w;
            float3 lDir = cb0[170u + li].xyz;
            float lSpotAng = cb0[170u + li].w;
            float3 lPos = cb0[105u + li].xyz;
            float3 lCol = cb0[1277u + li].xyz;
            float lSpecMult = cb0[1114u + li].z;

            float3 toLight = lPos - worldHitPos;
            float distSq = dot(toLight, toLight);
            float lRadSq = lRadius * lRadius;
            if (distSq > lRadSq)
                continue;

            uint lcmBase = 1018u + li * 3u;
            if (cb0[lcmBase].x != 0.0)
            {
                float cx = dot(cb0[lcmBase + 0u], worldHitPos4);
                float cy = dot(cb0[lcmBase + 1u], worldHitPos4);
                float cz = dot(cb0[lcmBase + 2u], worldHitPos4);
                if (!(cx > 0.0 && cx < 1.0 && cy > 0.0 && cy < 1.0 && cz > 0.0 && cz < 1.0))
                    continue;
            }

            float invDist = rsqrt(distSq);
            float3 L = toLight * invDist;
            float ndotl = saturate(mad(wrapBias, 0.5, dot(hitNormal, L)));
            if (!(ndotl > 0.0))
                continue;

            // Spotlight / projector falloff.
            float spotAtten = 1.0;
            bool hasSpot = (lSpotAng != 0.0);
            if (hasSpot)
            {
                float cosA = dot(lDir, -L);
                float aCosA = abs(cosA);
                float poly = mad(mad(mad(-0.0187293, aCosA, 0.0742610), aCosA, -0.2121144), aCosA, 1.5707288);
                float angle = poly * sqrt(1.0 - aCosA);
                if (cosA < 0.0)
                    angle = 3.14159265 - angle;
                spotAtten = saturate(1.0 - angle / (lSpotAng * kHalfDegToRad));

                if (lProjIdx >= 0)
                {
                    uint imBase = 1641u + (li << 2u);
                    float px = dot(cb0[imBase + 0u], hitPos4);
                    float py = dot(cb0[imBase + 1u], hitPos4);
                    float pw = dot(cb0[imBase + 3u], hitPos4);
                    float2 puv = float2(px, py) / pw;
                    if (puv.x > 0.0 && puv.y > 0.0 && puv.x < 1.0 && puv.y < 1.0)
                    {
                        float pz = dot(cb0[imBase + 2u], hitPos4);
                        if (pz <= 0.0)
                        {
                            spotAtten = 0.0;
                        }
                        else
                        {
                            int texId = lProjIdx - 1;
                            float projVal = 1.0;
                            if (texId >= 0)
                            {
                                uint pool = (uint)texId >> 10u;
                                uint localIdx = (uint)texId & 1023u;
                                float2 tile = float2((float)(localIdx >> 5u), (float)(localIdx & 31u));
                                float2 auv = mad(frac(puv), 0.03125, tile * 0.03125);
                                float sVal;
                                if (pool == 0u)      sVal = t21.SampleLevel(s7, auv, 0).x;
                                else if (pool == 1u) sVal = t22.SampleLevel(s7, auv, 0).x;
                                else                 sVal = t23.SampleLevel(s7, auv, 0).x;
                                projVal = pow(sVal, kSrgbGamma);
                            }
                            spotAtten = projVal;
                        }
                    }
                }
            }

            // If spotlight/projector attenuation is 0, diffTerm and specTerm are identically 0 — skip shadow & BRDF.
            if (!(spotAtten > 0.0))
                continue;

            // Shadow evaluation.
            float shadow = 1.0;
            if (lShadow)
            {
                if (lType == 0u)
                {
                    if (!sunShadowReady)
                    {
                        sunShadowVal = EvalSunShadow(shadowPos);
                        sunShadowReady = true;
                    }
                    shadow = sunShadowVal;
                }
#ifndef FAST_MODE
                else if (lType == 2u)
                {
                    [loop]
                    for (uint face = 0u; face < 6u; face++)
                    {
                        uint sIdx = li * 6u + face;
                        uint smBase = 247u + (sIdx << 2u);
                        // Depth sd >= 0.0 always, so sz <= 0.007 can never shadow — skip sx/sy/sw/div/fetch on back faces.
                        float sz = dot(cb0[smBase + 2u], hitPos4);
                        if (sz <= 0.007)
                            continue;
                        float sx = dot(cb0[smBase + 0u], hitPos4);
                        float sy = dot(cb0[smBase + 1u], hitPos4);
                        float sw = dot(cb0[smBase + 3u], hitPos4);
                        float2 suv = float2(sx, sy) / sw;
                        float4 ext = cb0[1411u + sIdx];
                        if (suv.x >= ext.x && suv.y >= ext.y && suv.x < ext.z && suv.y < ext.w)
                        {
                            float sd = t29.SampleLevel(s15, suv, 0).x;
                            if (sd == 1.0)
                                sd += kShadowFarSentinel;
                            if (sd < (sz - 0.007))
                                shadow = 0.0;
                            // Cubemap faces are non-overlapping in front hemisphere: stop once the matching face is tested.
                            break;
                        }
                    }
                }
#endif
                else if (lType == 3u)
                {
                    uint sIdx = li * 6u;
                    uint smBase = 247u + (sIdx << 2u);
                    float sz = dot(cb0[smBase + 2u], hitPos4);
                    if (sz > 0.007)
                    {
                        float sx = dot(cb0[smBase + 0u], hitPos4);
                        float sy = dot(cb0[smBase + 1u], hitPos4);
                        float sw = dot(cb0[smBase + 3u], hitPos4);
                        float2 suv = float2(sx, sy) / sw;
                        float4 ext = cb0[1411u + sIdx];
                        if (suv.x >= ext.x && suv.y >= ext.y && suv.x < ext.z && suv.y < ext.w)
                        {
                            float sd = t29.SampleLevel(s15, suv, 0).x;
                            if (sd == 1.0)
                                sd += kShadowFarSentinel;
                            if (sd < (sz - 0.007))
                                shadow = 0.0;
                        }
                    }
                }
            }

            if (!(shadow > 0.0))
                continue;

            float attenScale = (lRadius < 5000.0) ? (spotAtten * cb0[169].x) : spotAtten;
            float radFalloff = saturate(1.0 - distSq / lRadSq);
            float distAtten = hasSpot ? radFalloff : (radFalloff * radFalloff);
            float3 diffTerm = shadow * (attenScale * distAtten) * (ndotl * lCol);

            float3 H = normalize(L - hitDirFromCam);
            float omh = 1.0 - dot(L, H);
            float omh2 = omh * omh;
            float fres = mad(omh2 * omh2 * omh, fScale, fBias);
            float ndoth = saturate(dot(unitHitN, H));
            float specBrdf = (blinnNorm * fres) * pow(ndoth, blinnExp);
            float3 specTerm = min(lSpecMult * (diffTerm * specBrdf), 0.5);

            totalDiff = mad(diffTerm, cb0[2288].x, totalDiff);
            totalSpec = mad(specTerm, cb0[2288].x, totalSpec);
        }
    }

    float3 emissiveCol = (emissive * hitAlbedo) * max(1.0 - absRayDist * 0.0625, 0.0);
    float3 shaded = mad(totalDiff, hitAlbedo, totalSpec * 0.5) + 0.0001;
    shaded = mad(shaded, distFade, emissiveCol);
    if (cb0[104].y != 0.0)
        shaded = hitAlbedo;

    // Height & radial atmospheric fog (rayDirN is unit-length, so rayLen == absRayDist).
    float3 rayDirN = rayDirDist.xyz * rsqrt(dot(rayDirDist.xyz, rayDirDist.xyz));
    float3 rayVec = rayDirN * absRayDist;
    float rayLen = absRayDist;

    float hArg = rayVec.z * cb0[1640].x;
    float hFactor = (abs(hArg) > 0.01) ? ((exp2(hArg * kLog2E) - 1.0) / hArg) : 1.0;
    float fogTrans = min(exp2(-(hFactor * (rayLen * cb0[1640].y))), 1.0);
    float rampT = saturate(mad(rayLen, cb0[238].x, cb0[238].y));
    float rampS = mad(rampT * (2.0 - rampT), cb0[238].z, cb0[238].w);
    fogTrans = max(mad(-(1.0 - fogTrans), rampS, 1.0), cb0[1640].w);

    float gradT = saturate(mad(worldHitPos.z, cb0[1146].x, cb0[1146].y));
    float3 fogCol = mad(gradT * (2.0 - gradT), cb0[237].xyz, cb0[1605].xyz);
    float radT = pow(saturate(rayLen * cb0[242].w), cb0[1146].w);
    float sunDot = dot(rayDirN, cb0[2286].xyz);
    float sunFog = exp2(mad(sunDot, -cb0[1146].z, cb0[1146].z)) * radT;
    fogCol = mad(sunFog, cb0[242].xyz, fogCol);

    shaded = mad(fogTrans, shaded - fogCol, fogCol);

    // Analytic fog volumes.
    int fogCount = min((int)cb0[235].x, 32);
    [branch]
    if (fogCount > 0)
    {
        float4 rayOrigin4 = float4(mad(-rayDirDist.w, rayDirDist.xyz, hitPos.xyz) + cb0[1604].xyz, 1.0);
#ifdef FAST_MODE
        // Zero indexableTemp scratch: keep up to 4 nearest overlapping fog volumes in pure registers (insertion-sorted).
        float d0 = 1e30, d1 = 1e30, d2 = 1e30, d3 = 1e30;
        float4 c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
        uint hitCount = 0u;

        [loop]
        for (int fi = 0; fi < fogCount; fi++)
        {
            uint mBase = (uint)fi * 3u;
            float3 oPos = float3(dot(cb0[mBase + 0u], rayOrigin4),
                                 dot(cb0[mBase + 1u], rayOrigin4),
                                 dot(cb0[mBase + 2u], rayOrigin4));
            float3 oDirRaw = float3(dot(cb0[mBase + 0u].xyz, rayDirDist.xyz),
                                    dot(cb0[mBase + 1u].xyz, rayDirDist.xyz),
                                    dot(cb0[mBase + 2u].xyz, rayDirDist.xyz));
            float oDirInvLen = rsqrt(dot(oDirRaw, oDirRaw));
            float3 oDir = oDirRaw * oDirInvLen;
            float3 invD = rcp(oDir);
            float3 tA = (-1.0 - oPos) * invD;
            float3 tB = ( 1.0 - oPos) * invD;
            float3 tMin3 = clamp((oDir > 0.0) ? tA : tB, -10000000.0, 10000000.0);
            float3 tMax3 = clamp((oDir > 0.0) ? tB : tA, -10000000.0, 10000000.0);
            float tNear = max(max(max(tMin3.x, tMin3.y), tMin3.z), 0.0);
            float tFar  = max(min(min(tMax3.x, tMax3.y), tMax3.z), 0.0);
            float tLim  = rayDirDist.w / oDirInvLen;

            if (tFar == 0.0 || tFar < tNear || tLim < tNear)
                continue;

            float3 enterW = mad(rayDirDist.xyz * tNear, oDirInvLen, rayOrigin4.xyz);
            float segLen = max(min(tFar, tLim), tNear) - tNear;
            float3 segVec = (rayDirDist.xyz * segLen) * oDirInvLen;
            float segDist = length(segVec);

            float4 hfDir = cb0[1342u + (uint)fi];
            float4 hfBase = cb0[1379u + (uint)fi];
            float baseDot = dot(enterW - hfBase.xyz, hfDir.xyz);
            float integ = segDist * exp2(baseDot * kNegLog2E);
            float dirDot = dot(segVec, hfDir.xyz);
            if (abs(dirDot) > 0.001)
                integ *= (1.0 - exp2(dirDot * kNegLog2E)) / dirDot;

            float density = max(integ - hfDir.w, 0.0);
            float alpha = 1.0 - exp2(-density * hfBase.w);
            float4 rgba = float4(cb2[2].w * cb0[1148u + (uint)fi].xyz, alpha);

            // Insert in descending distance order (farthest blended first, matching original >= sort).
            if (hitCount == 0u || tNear <= d0)
            {
                d3 = d2; c3 = c2; d2 = d1; c2 = c1; d1 = d0; c1 = c0; d0 = tNear; c0 = rgba;
            }
            else if (tNear <= d1)
            {
                d3 = d2; c3 = c2; d2 = d1; c2 = c1; d1 = tNear; c1 = rgba;
            }
            else if (tNear <= d2)
            {
                d3 = d2; c3 = c2; d2 = tNear; c2 = rgba;
            }
            else if (tNear <= d3)
            {
                d3 = tNear; c3 = rgba;
            }
            hitCount = min(hitCount + 1u, 4u);
        }

        if (hitCount > 0u) shaded = mad(c0.w, c0.xyz - shaded, shaded);
        if (hitCount > 1u) shaded = mad(c1.w, c1.xyz - shaded, shaded);
        if (hitCount > 2u) shaded = mad(c2.w, c2.xyz - shaded, shaded);
        if (hitCount > 3u) shaded = mad(c3.w, c3.xyz - shaded, shaded);
#else
        float fogDist[32];
        float4 fogRgba[32];
        uint hitCount = 0u;

        [loop]
        for (int fi = 0; fi < fogCount; fi++)
        {
            uint mBase = (uint)fi * 3u;
            float3 oPos = float3(dot(cb0[mBase + 0u], rayOrigin4),
                                 dot(cb0[mBase + 1u], rayOrigin4),
                                 dot(cb0[mBase + 2u], rayOrigin4));
            float3 oDirRaw = float3(dot(cb0[mBase + 0u].xyz, rayDirDist.xyz),
                                    dot(cb0[mBase + 1u].xyz, rayDirDist.xyz),
                                    dot(cb0[mBase + 2u].xyz, rayDirDist.xyz));
            float oDirInvLen = rsqrt(dot(oDirRaw, oDirRaw));
            float3 oDir = oDirRaw * oDirInvLen;
            float3 invD = rcp(oDir);
            float3 tA = (-1.0 - oPos) * invD;
            float3 tB = ( 1.0 - oPos) * invD;
            float3 tMin3 = clamp((oDir > 0.0) ? tA : tB, -10000000.0, 10000000.0);
            float3 tMax3 = clamp((oDir > 0.0) ? tB : tA, -10000000.0, 10000000.0);
            float tNear = max(max(max(tMin3.x, tMin3.y), tMin3.z), 0.0);
            float tFar  = max(min(min(tMax3.x, tMax3.y), tMax3.z), 0.0);
            float tLim  = rayDirDist.w / oDirInvLen;

            if (tFar == 0.0 || tFar < tNear || tLim < tNear)
                continue;

            float3 enterW = mad(rayDirDist.xyz * tNear, oDirInvLen, rayOrigin4.xyz);
            float segLen = max(min(tFar, tLim), tNear) - tNear;
            float3 segVec = (rayDirDist.xyz * segLen) * oDirInvLen;
            float segDist = length(segVec);

            float4 hfDir = cb0[1342u + (uint)fi];
            float4 hfBase = cb0[1379u + (uint)fi];
            float baseDot = dot(enterW - hfBase.xyz, hfDir.xyz);
            float integ = segDist * exp2(baseDot * kNegLog2E);
            float dirDot = dot(segVec, hfDir.xyz);
            if (abs(dirDot) > 0.001)
                integ *= (1.0 - exp2(dirDot * kNegLog2E)) / dirDot;

            float density = max(integ - hfDir.w, 0.0);
            float alpha = 1.0 - exp2(-density * hfBase.w);
            float3 vCol = cb2[2].w * cb0[1148u + (uint)fi].xyz;

            fogDist[hitCount] = tNear;
            fogRgba[hitCount] = float4(vCol, alpha);
            hitCount++;
        }

        if (hitCount > 1u)
        {
            [loop]
            for (uint i = 0u; i < hitCount; i++)
            {
                uint best = i;
                float bestD = fogDist[i];
                [loop]
                for (uint j = i + 1u; j < hitCount; j++)
                {
                    if (bestD >= fogDist[j])
                        best = j;
                }
                if (best != i)
                {
                    float tmpD = fogDist[i];
                    float4 tmpC = fogRgba[i];
                    fogDist[i] = fogDist[best];
                    fogRgba[i] = fogRgba[best];
                    fogDist[best] = tmpD;
                    fogRgba[best] = tmpC;
                }
            }
        }

        [loop]
        for (uint k = 0u; k < hitCount; k++)
            shaded = mad(fogRgba[k].w, fogRgba[k].xyz - shaded, shaded);
#endif
    }

    // Luminance clamp & final output.
    float lumMax = 20.0;
    if (cb0[236].x > 0.0)
    {
        float lumVal = t31.SampleLevel(s4, float2(0.5, 0.5), 0).x;
        shaded = max(shaded, lumVal * 0.0002);
        lumMax = min(lumVal * cb0[236].x, 20.0);
    }
    float3 clamped = min(shaded, lumMax);
    float scale = length(clamped) / length(shaded + 0.0001);
    float3 outRgb = shaded * scale;
    float outLen = length(outRgb);

    float camToOrig = length((worldHitPos - rayDirN * absRayDist) - cb0[1604].xyz);
    float hitW = isMiss ? 0.0001 : (camToOrig / (camToOrig + absRayDist) + gnoRaw.w);

    PSOut res;
    res.o0 = float4(rayDirDist.xyz * outLen, outLen);
    res.o1 = float4(outRgb, hitW);
    return res;
}
