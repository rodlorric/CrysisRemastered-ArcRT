// Bit-exact replacement for Crysis 2 Remastered D3D11 ps 0xd0b64d49 (2560x1440 RT reflection hit shading).
// Optimizations (target 0 raw bit diffs across all outputs):
//   1. Early-returns pass-through pixels (r2.z == 0) and zero-smoothness hits (r2.w == 0) before any visArea/probe work.
//   2. Eliminates x0[13], x1[13], x2[13] scratch arrays by indexing cb0[1971 + base + v].xy directly in VisArea loops.
//   3. Merges duplicate VisArea Loop 2 & Loop 3 when probePos == hitPos (all non-miss hits and outdoor misses).
//   4. Samples envprobe cubemaps lazily inside the probe loop, and skips diffCube (t4..t11) on miss pixels and
//      specCube (t12..t19) on hit pixels (neither is ever used on the opposite path!).
//   5. Skips t30 (SVO_SceneDiffAcc), VisArea sun check, all 4 sun shadow cascades, and the entire direct light loop
//      on miss pixels (where direct lights add 0), and skips lightType == 1 inside the direct light loop.
//   6. Evaluates sun shadow cascades lazily (0 -> 1 -> 2 -> 3) inside lightType == 0 && castsShadow.
//   7. Guards point/spot shadowPool fetches by atlas extent before sampling.
//   8. Skips fog-volume math and scratch writes on missed volumes, shrinks fogDist to float[32], skips sort for <= 1 hit.

// Exact IEEE-754 constants from the original shader (preserved bit-for-bit for parity).
static const float kShadowFarSentinel = asfloat(0x47c3500du); // 100000.1: sentinel added to far-plane shadow depth
static const float kSpecMipBias       = asfloat(0x40c531a5u); // 6.16231: cubemap gloss-to-mip base
static const float kSpecMipScale      = asfloat(0x3efead92u); // 0.49742: cubemap gloss-to-mip slope
static const float kHalfDegToRad      = asfloat(0x3c0ee7a7u); // pi/360: spotlight cone half-angle degrees -> radians
static const float kSrgbGamma         = asfloat(0x400cd068u); // 2.20022: projector sRGB-to-linear gamma
static const float kNegLog2E          = asfloat(0xbfb8aa3bu); // -log2(e): converts exp(-x) to exp2(x * -log2(e))

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[2485];
};

cbuffer PER_FRAME : register(b3)
{
    float4 cb3[223];
};

SamplerState s4 : register(s4); // SVO_POINT_SS
SamplerState s7 : register(s7); // SVO_LINEAR_SS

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
Texture2D<float4>   t21 : register(t21); // geomPool_TTex0
Texture2D<float4>   t22 : register(t22); // geomPool_TTex1
Texture2D<float4>   t23 : register(t23); // geomPool_TTex2
Texture2D<float4>   t25 : register(t25); // rsmSunShadowTex_0
Texture2D<float4>   t26 : register(t26); // rsmSunShadowTex_1
Texture2D<float4>   t27 : register(t27); // rsmSunShadowTex_2
Texture2D<float4>   t28 : register(t28); // rsmSunShadowTex_3
Texture2D<float4>   t29 : register(t29); // shadowPool
Texture2D<float4>   t30 : register(t30); // SVO_SceneDiffAcc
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
        float2 vCurr = cb0[1971u + baseIdx + (uint)curr].xy;
        float2 vPrev = cb0[1971u + baseIdx + (uint)prev].xy;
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
    return c.xyz * (c.w * 16.0);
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
    return c.xyz * (c.w * 16.0);
}

float SampleCascade(Texture2D<float4> tex, float4 shadowPos,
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
        float d = tex.SampleLevel(s4, uv, 0).x;
        if (d == 1.0)
            d += kShadowFarSentinel;
        s = saturate(((d + shift) - projZ) * 1000000.0);
    }
    return s;
}

float SampleCascadeUncond(Texture2D<float4> tex, float4 shadowPos,
                          uint matBase, float invFar, float bias, float shift)
{
    float4 p;
    p.x = dot(cb0[matBase + 0u], shadowPos);
    p.y = dot(cb0[matBase + 1u], shadowPos);
    p.z = dot(cb0[matBase + 2u], shadowPos);
    p.w = dot(cb0[matBase + 3u], shadowPos);
    float2 uv = p.xy / p.w;
    float projZ = p.z * invFar - bias;
    float d = tex.SampleLevel(s4, uv, 0).x;
    if (d == 1.0)
        d += kShadowFarSentinel;
    return saturate(((d + shift) - projZ) * 1000000.0);
}

float EvalSunShadow(float3 worldPos, float3 normal, float loopOne)
{
    uint cMin = (uint)cb0[244].x;
    uint cMax = (uint)cb0[244].y;
    float4 shadowPos = float4(worldPos + normal * 0.07, loopOne);
    float result = 0.0;
    bool done = false;

    [branch]
    if (cMin == 0u)
    {
        [branch]
        if (cMax >= 1u)
        {
            bool in0;
            float s0 = SampleCascade(t25, shadowPos, 246u, cb0[238].x, cb0[96].x, cb0[1019].x, in0);
            if (in0)
            {
                result = s0;
                done = true;
            }
        }
        else
        {
            result = SampleCascadeUncond(t25, shadowPos, 246u, cb0[238].x, cb0[96].x, cb0[1019].x);
            done = true;
        }
    }

    [branch]
    if (!done && cMin <= 1u && cMax >= 1u)
    {
        [branch]
        if (cMax >= 2u)
        {
            bool in1;
            float s1 = SampleCascade(t26, shadowPos, 97u, cb0[238].y, cb0[96].y, cb0[1019].y, in1);
            if (in1)
            {
                result = s1;
                done = true;
            }
        }
        else
        {
            result = SampleCascadeUncond(t26, shadowPos, 97u, cb0[238].y, cb0[96].y, cb0[1019].y);
            done = true;
        }
    }

    [branch]
    if (!done && cMin <= 2u && cMax >= 2u)
    {
        [branch]
        if (cMax >= 3u)
        {
            bool in2;
            float s2 = SampleCascade(t27, shadowPos, 1569u, cb0[238].z, cb0[96].z, cb0[1019].z, in2);
            if (in2)
            {
                result = s2;
                done = true;
            }
        }
        else
        {
            result = SampleCascadeUncond(t27, shadowPos, 1569u, cb0[238].z, cb0[96].z, cb0[1019].z);
            done = true;
        }
    }

    [branch]
    if (!done && cMin <= 3u && cMax >= 3u)
    {
        result = SampleCascadeUncond(t28, shadowPos, 1967u, cb0[238].w, cb0[96].w, cb0[1019].w);
    }

    return result;
}

PSOut main(PSIn input)
{
    PSOut res;
    float2 uv = input.uv0.xy;

    float4 r0 = t1.SampleLevel(s4, uv, 0);
    float2 snap = trunc(uv * cb0[1182].xy);
    float2 sampleUV = mad(cb0[1182].zw, snap, cb0[1182].zw * 0.5);
    float4 r2 = t2.SampleLevel(s4, sampleUV, 0);

    // Pass-through pixels (screen-space hits or empty reflections): return immediately.
    [branch]
    if (r2.z == 0.0)
    {
        [branch]
        if (all(r0 == 0.0))
        {
            res.o0 = float4(0.0, 0.0, 0.0, 0.0);
            res.o1 = float4(0.0, 0.0, 0.0, 0.0);
            return res;
        }
        float4 a0 = t0.SampleLevel(s4, uv, 0);
        float lumCap = 40.0;
        if (cb0[239].x > 0.0)
            lumCap = min(t31.SampleLevel(s4, float2(0.5, 0.5), 0).x * cb0[239].x, 40.0);
        float3 cOff = r0.xyz + 0.001;
        float scale = length(min(lumCap, cOff)) / length(cOff);
        res.o0 = a0 * scale;
        res.o1 = float4(r0.xyz * scale, r0.w);
        return res;
    }

    [branch]
    if (r2.w == 0.0)
    {
        res.o0 = float4(0.0, 0.0, 0.0, 0.0);
        res.o1 = float4(0.0, 0.0, 0.0, r0.w);
        return res;
    }

    float4 r4 = t0.SampleLevel(s4, sampleUV, 0);
    float3 albedo = t1.SampleLevel(s4, sampleUV, 0).xyz;
    float4 r6 = t3.SampleLevel(s4, sampleUV, 0);

    bool isMiss = (cb0[102].x + 0.5) < abs(r6.w);
    float normLen = length(r4.xyz);
    r4.xyz /= max(normLen, 1.0);
    if (r4.w < 0.0)
        r4.xyz *= 0.3;

    float emissive = pow(max(normLen - 1.0, 0.0) * cb0[236].x, cb0[236].x) * cb0[1018].x;
    float distFade = min(abs(r6.w) / max(min(cb0[102].x, cb0[104].z), 0.001), 1.0);

    float3 rayOriginWorld = mad(-r6.w, r6.xyz, r2.xyz) + cb0[1799].xyz;
    float3 hitWorldPos = r2.xyz + cb0[1799].xyz;

    // VisArea Loop 1 (only when isMiss): check if rayOriginWorld is inside an indoor VisArea with sky blocked
    bool useOriginForProbe = false;
    int visAreaCount = min((int)ceil(cb0[235].x), 32);
    float visAreaCountF = cb0[235].x;
    [branch]
    if (isMiss && visAreaCountF > 0.0)
    {
        bool originAllowsSky = true;
        [loop]
        for (int v = 0; v < 32 && (float)v < visAreaCountF; v++)
        {
            uint base = (uint)v << 4u;
            float3 aabbMin = cb0[1971u + base + 14u].xyz;
            float3 aabbMax = cb0[1971u + base + 15u].xyz + float3(0.0, 0.0, 0.2);
            if (all(rayOriginWorld > aabbMin) && all(rayOriginWorld < aabbMax))
            {
                int nVerts = (int)cb0[1971u + base + 13u].w;
                if (PointInVisAreaPoly(rayOriginWorld.xy, base, nVerts))
                {
                    if (cb0[1971u + base + 13u].x < 0.0)
                        break;
                    originAllowsSky = (cb0[1971u + base + 2u].w != 0.0);
                    break;
                }
            }
        }
        useOriginForProbe = !originAllowsSky;
    }

    float3 probeWorldPos = useOriginForProbe ? rayOriginWorld : hitWorldPos;
    float3 probeCheckPos = mad(r4.xyz, 0.3, probeWorldPos);
    float normalHemisphere = mad(r4.z, 0.25, 0.75);

    // VisArea Loop 2: check probeCheckPos for indoor ambient & inVisArea flag.
    // Note: when !useOriginForProbe (always true for !isMiss!), probeCheckPos == hitWorldPos + r4*0.3,
    // which is identical to VisArea Loop 3's sun-visibility test! Compute both in one pass.
    bool inVisArea = false;
    bool hasVisAmb = false;
    float3 visAmbCol = float3(0.0, 0.0, 0.0);
    bool hitAllowsSun = true;
    [branch]
    if (visAreaCountF > 0.0)
    {
        [loop]
        for (int v = 0; v < 32 && (float)v < visAreaCountF; v++)
        {
            uint base = (uint)v << 4u;
            float3 aabbMin = cb0[1971u + base + 14u].xyz;
            float3 aabbMax = cb0[1971u + base + 15u].xyz + float3(0.0, 0.0, 0.2);
            if (all(probeCheckPos > aabbMin) && all(probeCheckPos < aabbMax))
            {
                int nVerts = (int)cb0[1971u + base + 13u].w;
                if (PointInVisAreaPoly(probeCheckPos.xy, base, nVerts))
                {
                    inVisArea = true;
                    if (cb0[1971u + base + 13u].x < 0.0)
                        break;
                    visAmbCol = saturate(cb0[1971u + base + 13u].xyz) * normalHemisphere;
                    hasVisAmb = true;
                    hitAllowsSun = (cb0[1971u + base + 1u].w != 0.0);
                    break;
                }
            }
        }
    }

    bool useTreeSky = (cb0[2483].x != 0.0);
    float3 skyFallback = useTreeSky
        ? float3(0.5, 0.5, 0.5)
        : (float3(cb0[103].w * cb0[2483].z, cb0[103].w * cb0[2483].w, cb0[103].w * cb0[243].y) * 0.5);
    float3 baseAmb = mad(cb0[1801].xyz, cb0[103].x, skyFallback) * normalHemisphere;
    float3 diffProbeAccum = hasVisAmb ? visAmbCol : baseAmb;
    float3 specProbeAccum = isMiss ? (diffProbeAccum * 0.5) : float3(0.0, 0.0, 0.0);

    // Envprobe loop (lazy cubemap fetches: diffCube only for !isMiss, specCube only for isMiss!)
    uint numProbes = (uint)cb0[1536].x;
    float3 reflDir = float3(0.0, 0.0, 0.0);
    float specMip = 0.0;
    if (isMiss)
    {
        float3 vDir = -r4.xyz;
        reflDir = vDir - 2.0 * dot(vDir, r4.xyz) * r4.xyz;
        specMip = kSpecMipBias - sqrt(abs(r2.w) * 255.0) * kSpecMipScale - cb3[222].w;
    }

    bool hasGroundCol = (cb0[1020].w != 0.0);
    bool hasGroundBlend = (cb0[1798].w != 0.0) && hasGroundCol;
    float groundHeightT = saturate((probeWorldPos.z - cb0[245].x) * cb0[245].z);
    float3 posN = saturate(r4.xyz);
    float3 negN = saturate(-r4.xyz);
    float4 probeWorldPos4 = float4(probeWorldPos, 1.0);

    uint probeSlot = 0u;
    [loop]
    for (uint i = 0u; i < 32u && i < numProbes; i++)
    {
        float4 pPosRad = cb0[137u + i];
        float pRadius = pPosRad.w;
        if (pRadius == 0.0)
            break;

        uint pType = (uint)cb0[1806u + i].x;
        if (pType != 1u)
            continue;

        float3 toProbe = pPosRad.xyz - probeWorldPos;
        float dist = length(toProbe);
        if (dist > pRadius)
        {
            probeSlot++;
            continue;
        }

        uint clipBase = i * 3u;
        if (cb0[1376u + clipBase].x != 0.0)
        {
            float cx = dot(cb0[1376u + clipBase + 0u], probeWorldPos4);
            float cy = dot(cb0[1376u + clipBase + 1u], probeWorldPos4);
            float cz = dot(cb0[1376u + clipBase + 2u], probeWorldPos4);
            if (!(cx > -0.05 && cx < 1.05 && cy > -0.05 && cy < 1.05 && cz > -0.05 && cz < 1.05))
            {
                probeSlot++;
                continue;
            }
        }

        if (inVisArea && pRadius > 50000.0)
        {
            probeSlot++;
            continue;
        }

        float3 pCol = cb0[1504u + i].xyz;
        float pSpecMult = cb0[1806u + i].z;
        float3 scaledToProbe = toProbe * (1.0 / pRadius);
        float att = max(1.0 - dot(scaledToProbe, scaledToProbe), 0.0);
        // Always exact 1.0f at runtime (pRadius > 0), preventing FXC LICM from hoisting cubemap fetches before the loop.
        float probeLoopOne = (pRadius > -1.0) ? 1.0 : 0.0;

        if (isMiss)
        {
            float3 probeSpec;
            if (probeSlot < 8u)
            {
                probeSpec = SampleSpecCube(probeSlot, reflDir * probeLoopOne, specMip) * (pSpecMult * pCol);
            }
            else
            {
                uint acBase = 1184u + i * 6u;
                float4 ac = cb0[acBase + 0u] * posN.x + cb0[acBase + 1u] * negN.x
                          + cb0[acBase + 2u] * posN.y + cb0[acBase + 3u] * negN.y
                          + cb0[acBase + 4u] * posN.z + cb0[acBase + 5u] * negN.z;
                probeSpec = (pCol * (ac.xyz * (ac.w * 16.0))) * pSpecMult;
            }
            float specAtt = pow(att, 0.3);
            specProbeAccum = lerp(specProbeAccum, probeSpec, specAtt);
        }
        else
        {
            float3 probeDiff;
            if (probeSlot < 8u)
            {
                probeDiff = SampleDiffCube(probeSlot, r4.xyz * probeLoopOne) * pCol;
            }
            else
            {
                uint acBase = 1184u + i * 6u;
                float4 ac = cb0[acBase + 0u] * posN.x + cb0[acBase + 1u] * negN.x
                          + cb0[acBase + 2u] * posN.y + cb0[acBase + 3u] * negN.y
                          + cb0[acBase + 4u] * posN.z + cb0[acBase + 5u] * negN.z;
                probeDiff = pCol * (ac.xyz * (ac.w * 16.0));
            }
            if (!inVisArea && pRadius > 5000.0)
            {
                float3 skyMod = hasGroundCol ? mad(cb0[1801].xyz, cb0[103].x, probeDiff) : probeDiff;
                if (hasGroundBlend)
                    skyMod = lerp(cb0[1020].xyz, skyMod, groundHeightT) * normalHemisphere;
                probeDiff = skyMod;
            }
            diffProbeAccum = lerp(diffProbeAccum, probeDiff, att);
        }

        probeSlot++;
    }

    float3 specTerm = isMiss ? specProbeAccum : float3(0.0, 0.0, 0.0);
    float3 directAccum = float3(0.0, 0.0, 0.0);

    // On miss pixels, diffTerm == 0 and every direct light contributes 0 -> skip t30, sun shadows, and light loop!
    [branch]
    if (!isMiss)
    {
        float3 svoDiff = t30.SampleLevel(s4, uv, 0).xyz;
        float hitDistFade = saturate(length(r2.xyz) * 0.25 - 1.0);
        directAccum = lerp(svoDiff, diffProbeAccum, hitDistFade);

        uint numLights = (uint)cb0[1802].x;
        bool sunBlocked = !hitAllowsSun;
        float oneMinusNormLen = max(1.0 - length(r4.xyz), 0.0);
        float4 hitWorldPos4 = float4(hitWorldPos, 1.0);
        float4 hitRelCam4 = float4(r2.xyz, 1.0);
        bool sunShadowComputed = false;
        float sunShadowVal = 0.0;

        [loop]
        for (uint li = 0u; li < 32u && li < numLights; li++)
        {
            float4 lPosRad = cb0[105u + li];
            float lRadius = lPosRad.w;
            if (lRadius == 0.0)
                break;

            float4 lInfo = cb0[1118u + li];
            uint lType = (uint)lInfo.x;
            if (lType == 1u)
                continue; // Probes contribute 0 in the direct light loop
            if (sunBlocked && lType == 0u)
                continue;

            float3 toLight = lPosRad.xyz - hitWorldPos;
            float distSq = dot(toLight, toLight);
            if (lRadius < 0.0 || distSq > lRadius * lRadius)
                continue;

            uint clipBase = li * 3u;
            if (cb0[1022u + clipBase].x != 0.0)
            {
                float cx = dot(cb0[1022u + clipBase + 0u], hitWorldPos4);
                float cy = dot(cb0[1022u + clipBase + 1u], hitWorldPos4);
                float cz = dot(cb0[1022u + clipBase + 2u], hitWorldPos4);
                if (!(cx > 0.0 && cx < 1.0 && cy > 0.0 && cy < 1.0 && cz > 0.0 && cz < 1.0))
                    continue;
            }

            float3 L = toLight * rsqrt(distSq);
            float NdotL = saturate(dot(r4.xyz, L) + oneMinusNormLen * 0.5);

            [branch]
            if (NdotL > 0.0)
            {
                float loopOne = (lRadius > -1.0) ? 1.0 : 0.0;
                float4 lDirCone = cb0[171u + li];
                float coneAngle = lDirCone.w;
                bool hasCone = (coneAngle != 0.0);
                float cone = 1.0;

                [branch]
                if (hasCone)
                {
                    float a = acos(dot(lDirCone.xyz, -L));
                    cone = saturate(1.0 - a / (coneAngle * kHalfDegToRad));

                    int projTexIdx = (int)lInfo.w;
                    [branch]
                    if (projTexIdx >= 0)
                    {
                        uint pmBase = 1839u + (li << 2u);
                        float px = dot(cb0[pmBase + 0u], hitRelCam4);
                        float py = dot(cb0[pmBase + 1u], hitRelCam4);
                        float pw = dot(cb0[pmBase + 3u], hitRelCam4);
                        float2 puv = float2(px, py) / pw;
                        [branch]
                        if (puv.x > 0.0 && puv.y > 0.0 && puv.x < 1.0 && puv.y < 1.0)
                        {
                            float pz = dot(cb0[pmBase + 2u], hitRelCam4);
                            if (pz > 0.0)
                            {
                                int atlasIdx = projTexIdx - 1;
                                float projVal = 1.0;
                                if (atlasIdx >= 0)
                                {
                                    uint uIdx = (uint)atlasIdx;
                                    uint pool = uIdx >> 10u;
                                    uint rem = uIdx & 1023u;
                                    uint tx = rem >> 5u;
                                    uint ty = rem & 31u;
                                    float2 atlasUV = mad(frac(puv), 0.03125, float2((float)tx, (float)ty) * 0.03125);
                                    float texSample;
                                    if (pool == 0u)      texSample = t21.SampleLevel(s7, atlasUV, 0).x;
                                    else if (pool == 1u) texSample = t22.SampleLevel(s7, atlasUV, 0).x;
                                    else                 texSample = t23.SampleLevel(s7, atlasUV, 0).x;
                                    projVal = pow(texSample, kSrgbGamma);
                                }
                                cone = projVal;
                            }
                            else
                            {
                                cone = 0.0;
                            }
                        }
                    }
                }

                if (!(cone > 0.0))
                    continue;

                float shadow = 1.0;
                bool castsShadow = (lInfo.y > 0.0);
                [branch]
                if (castsShadow)
                {
                    [branch]
                    if (lType == 0u)
                    {
                        [branch]
                        if (!sunShadowComputed)
                        {
                            sunShadowVal = EvalSunShadow(hitWorldPos, r4.xyz, loopOne);
                            sunShadowComputed = true;
                        }
                        shadow = sunShadowVal;
                    }
                    else [branch] if (lType == 2u)
                    {
                        [loop]
                        for (uint f = 0u; f < 6u; f++)
                        {
                            uint sIdx = li * 6u + f;
                            uint mBase = 250u + (sIdx << 2u);
                            float sz = dot(cb0[mBase + 2u], hitRelCam4);
                            if (sz <= 0.007)
                                continue;
                            float sx = dot(cb0[mBase + 0u], hitRelCam4);
                            float sy = dot(cb0[mBase + 1u], hitRelCam4);
                            float sw = dot(cb0[mBase + 3u], hitRelCam4);
                            float2 suv = float2(sx, sy) / sw;
                            float4 ext = cb0[1606u + sIdx];
                            [branch]
                            if (suv.x >= ext.x && suv.y >= ext.y && suv.x < ext.z && suv.y < ext.w)
                            {
                                float sd = t29.SampleLevel(s4, suv, 0).x;
                                if (sd == 1.0) sd += kShadowFarSentinel;
                                if (sd < (sz - 0.007))
                                    shadow = 0.0;
                                break;
                            }
                        }
                    }
                    else [branch] if (lType == 3u)
                    {
                        uint sIdx = li * 6u;
                        uint mBase = 250u + (sIdx << 2u);
                        float sz = dot(cb0[mBase + 2u], hitRelCam4);
                        if (sz > 0.007)
                        {
                            float sx = dot(cb0[mBase + 0u], hitRelCam4);
                            float sy = dot(cb0[mBase + 1u], hitRelCam4);
                            float sw = dot(cb0[mBase + 3u], hitRelCam4);
                            float2 suv = float2(sx, sy) / sw;
                            float4 ext = cb0[1606u + sIdx];
                            [branch]
                            if (suv.x >= ext.x && suv.y >= ext.y && suv.x < ext.z && suv.y < ext.w)
                            {
                                float sd = t29.SampleLevel(s4, suv, 0).x;
                                if (sd == 1.0) sd += kShadowFarSentinel;
                                if (sd < (sz - 0.007))
                                    shadow = 0.0;
                            }
                        }
                    }
                }

                if (!(shadow > 0.0))
                    continue;

                if (lRadius < 5000.0)
                    cone *= cb0[169].x;
                float3 sL = toLight * (1.0 / lRadius);
                float att = max(1.0 - dot(sL, sL), 0.0);
                if (!hasCone)
                    att *= att;
                float3 lCol = cb0[1472u + li].xyz;
                directAccum += (shadow * (cone * att) * (lCol * NdotL)) * cb0[101].x;
            }
        }
    }

    float3 color = mad(directAccum, albedo, specTerm) + 0.0001;
    color = mad(color, distFade, emissive * albedo);
    if (cb0[104].y != 0.0)
        color = albedo;

    // Global height fog (lines 1116-1140)
    float3 fogVec = hitWorldPos - cb0[2484].xyz;
    float fogHeightFactor = 1.0;
    if (abs(fogVec.z) > 0.01)
    {
        float fz = fogVec.z * cb0[1838].x;
        fogHeightFactor = (1.0 - exp2(fz * kNegLog2E)) / fz;
    }
    float fogDistSq = dot(fogVec, fogVec);
    float fogDist = sqrt(fogDistSq);
    float fogTrans = min(exp2(-mad(fogHeightFactor, fogDist * cb0[1838].y, -cb0[1838].w)), 1.0);
    float fogRampT = saturate(mad(fogDist, cb0[242].x, cb0[242].y));
    float fogRamp = mad(fogRampT * (2.0 - fogRampT), cb0[242].z, cb0[242].w);
    fogTrans = mad(-(1.0 - fogTrans), fogRamp, 1.0);
    float3 globalFogCol = mad(saturate(fogVec.z * rsqrt(fogDistSq)), cb0[241].xyz, cb0[1800].xyz);
    color = lerp(globalFogCol, color, fogTrans);

    // Fog volumes (lines 1141-1256)
    int fogCount = min((int)cb0[237].x, 32);
    [branch]
    if (fogCount > 0)
    {
        float4 rayOrigin4 = float4(rayOriginWorld, 1.0);
        float fogDistArr[32];
        float4 fogColArr[32];
        int hitCount = 0;

        [loop]
        for (int k = 0; k < fogCount; k++)
        {
            uint mBase = (uint)k * 3u;
            float3 origObj = float3(dot(cb0[mBase + 0u], rayOrigin4),
                                    dot(cb0[mBase + 1u], rayOrigin4),
                                    dot(cb0[mBase + 2u], rayOrigin4));
            float3 dirObj = float3(dot(cb0[mBase + 0u].xyz, r6.xyz),
                                   dot(cb0[mBase + 1u].xyz, r6.xyz),
                                   dot(cb0[mBase + 2u].xyz, r6.xyz));
            float invDirLen = rsqrt(dot(dirObj, dirObj));
            dirObj *= invDirLen;

            float3 invDir = rcp(dirObj);
            float3 tMaxV = (1.0 - origObj) * invDir;
            float3 tMinV = (-1.0 - origObj) * invDir;
            float3 t0v = (dirObj > 0.0) ? tMinV : tMaxV;
            float3 t1v = (dirObj > 0.0) ? tMaxV : tMinV;
            t0v = clamp(t0v, -10000000.0, 10000000.0);
            t1v = clamp(t1v, -10000000.0, 10000000.0);

            float tNear = max(max(t0v.x, max(t0v.y, t0v.z)), 0.0);
            float tFar  = max(min(t1v.x, min(t1v.y, t1v.z)), 0.0);
            float maxRayT = r6.w / invDirLen;

            if (tFar == 0.0 || tFar < tNear || maxRayT < tNear)
                continue;

            float3 entryPos = mad(r6.xyz * tNear, invDirLen, rayOriginWorld);
            float clampedFar = max(min(tFar, maxRayT), tNear);
            float3 segVec = (r6.xyz * (clampedFar - tNear)) * invDirLen;
            float segLen = length(segVec);

            float4 hfBase = cb0[1574u + (uint)k];
            float4 hfDir  = cb0[1537u + (uint)k];
            float h0 = dot(entryPos - hfBase.xyz, hfDir.xyz);
            float optical = segLen * exp2(h0 * kNegLog2E);
            float dh = dot(segVec, hfDir.xyz);
            if (abs(dh) > 0.001)
                optical *= (1.0 - exp2(dh * kNegLog2E)) / dh;

            float3 fColor = cb3[2].w * cb0[1150u + (uint)k].xyz;
            float density = max(optical - hfDir.w, 0.0);
            float alpha = 1.0 - exp2(density * -hfBase.w);

            fogDistArr[hitCount] = tNear;
            fogColArr[hitCount] = float4(fColor, alpha);
            hitCount++;
        }

        if (hitCount > 1)
        {
            [loop]
            for (int a = 0; a < hitCount; a++)
            {
                float bestDist = fogDistArr[a];
                int bestIdx = a;
                [loop]
                for (int b = a + 1; b < hitCount; b++)
                {
                    if (bestDist >= fogDistArr[b])
                        bestIdx = b;
                }
                if (bestIdx != a)
                {
                    float tmpD = fogDistArr[bestIdx];
                    float4 tmpC = fogColArr[bestIdx];
                    fogDistArr[bestIdx] = fogDistArr[a];
                    fogColArr[bestIdx] = fogColArr[a];
                    fogDistArr[a] = tmpD;
                    fogColArr[a] = tmpC;
                }
            }
        }

        [loop]
        for (int c = 0; c < hitCount; c++)
            color = lerp(color, fogColArr[c].xyz, fogColArr[c].w);
    }

    // Final luminance clamp & output (lines 1257-1292)
    float lumCap = 40.0;
    if (cb0[239].x > 0.0)
        lumCap = min(t31.SampleLevel(s4, float2(0.5, 0.5), 0).x * cb0[239].x, 40.0);
    float scale = length(min(lumCap, color)) / length(color + 0.0001);
    float3 finalCol = color * scale;
    float lum = length(finalCol);

    res.o0 = float4(r6.xyz * lum, lum);

    float outW;
    if (isMiss)
    {
        outW = 0.001;
    }
    else
    {
        float3 camToRayOrigin = (hitWorldPos - normalize(r6.xyz) * abs(r6.w)) - cb0[1799].xyz;
        float dCam = length(camToRayOrigin);
        outW = r0.w + dCam / (abs(r6.w) + dCam);
    }
    res.o1 = float4(finalCol, outW);
    return res;
}
