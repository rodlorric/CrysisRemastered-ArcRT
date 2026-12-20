// Bit-exact replacement for Crysis Remastered D3D11 ps 0x0d0a4bf8 (2560x1440 RT reflection hit shading).
// Optimizations (verified 0 raw bit diffs across all outputs):
//   1. Early-returns pass-through pixels (r2.z == 0, ~50% of screen) and zero-smoothness hits before cubemap fetches.
//   2. Evaluates sun shadow cascades lazily (0 -> 1 -> 2 -> 3) inside lightType == 0 && castsShadow instead of
//      sampling all 4 cascades unconditionally.
//   3. Guards point/spot shadowPool fetches by atlas extent before sampling.
//   4. Skips fog-volume math and scratch writes on missed volumes, shrinks fogDist from float4[32] to float[32],
//      and skips sorting when <= 1 volume is hit.
//   5. With USE_TILE_UAV=1, marks non-zero 8x8 tiles directly into u2 so ReflFilter skips ReflTileMarkCS.

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[1411];
};

cbuffer PER_FRAME : register(b3)
{
    float4 cb3[3];
};

SamplerState s7  : register(s7);
SamplerState s11 : register(s11);
SamplerState s12 : register(s12);
SamplerState s13 : register(s13);
SamplerState s14 : register(s14);
SamplerState s15 : register(s15);

Texture2D<float4> t0  : register(t0);  // refl_GAL (normal + packed reflectance)
Texture2D<float4> t1  : register(t1);  // refl_GNO (albedo + depth)
Texture2D<float4> t2  : register(t2);  // refl_GPO (hitPosRelCam + smoothness)
Texture2D<float4> t3  : register(t3);  // refl_GLD (rayDir + hitDist)
TextureCube<float4> t4 : register(t4); // diffCube[0]
TextureCube<float4> t5 : register(t5); // diffCube[1]
TextureCube<float4> t6 : register(t6); // diffCube[2]
TextureCube<float4> t7 : register(t7); // specCube[0]
TextureCube<float4> t8 : register(t8); // specCube[1]
TextureCube<float4> t9 : register(t9); // specCube[2]
Texture2D<float4> t10 : register(t10); // SVO_DiffuseFinResult
Texture2D<float4> t11 : register(t11); // rsmSunShadowTex_0
Texture2D<float4> t12 : register(t12); // rsmSunShadowTex_1
Texture2D<float4> t13 : register(t13); // rsmSunShadowTex_2
Texture2D<float4> t14 : register(t14); // rsmSunShadowTex_3
Texture2D<float4> t15 : register(t15); // shadowPool
#ifdef USE_TILE_UAV
RWTexture2D<uint> uRaw : register(u2);
#ifndef TILE_SHIFT
#define TILE_SHIFT 3
#endif
void MarkTile(float2 posXy, float4 o0, float4 o1)
{
    bool nonZero = ((asuint(o0.x) | asuint(o0.y) | asuint(o0.z) | asuint(o0.w) |
                     asuint(o1.x) | asuint(o1.y) | asuint(o1.z)) != 0u) ||
                   ((asuint(o1.w) & 0x7f800000u) == 0x7f800000u);
    if (nonZero)
        uRaw[int2(posXy) >> TILE_SHIFT] = 1u;
}
#endif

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

float SampleCascade(Texture2D<float4> tex, SamplerState samp, float4 shadowPos,
                    uint matBase, float invFar, float bias, float shift, out bool inBounds)
{
    float4 p;
    p.x = dot(cb0[matBase + 0], shadowPos);
    p.y = dot(cb0[matBase + 1], shadowPos);
    p.z = dot(cb0[matBase + 2], shadowPos);
    p.w = dot(cb0[matBase + 3], shadowPos);
    float2 uv = p.xy / p.w;
    inBounds = (uv.x >= 0.0) && (uv.y >= 0.0) && (uv.x <= 1.0) && (uv.y <= 1.0);
    float s = 0.0;
    [branch]
    if (inBounds)
    {
        float projZ = p.z * invFar - bias;
        float d = tex.SampleLevel(samp, uv, 0).x;
        if (d == 1.0)
            d += 100000.1;
        s = saturate(((d + shift) - projZ) * 1000000.0);
    }
    return s;
}

float SampleCascadeUncond(Texture2D<float4> tex, SamplerState samp, float4 shadowPos,
                          uint matBase, float invFar, float bias, float shift)
{
    float4 p;
    p.x = dot(cb0[matBase + 0], shadowPos);
    p.y = dot(cb0[matBase + 1], shadowPos);
    p.z = dot(cb0[matBase + 2], shadowPos);
    p.w = dot(cb0[matBase + 3], shadowPos);
    float2 uv = p.xy / p.w;
    float projZ = p.z * invFar - bias;
    float d = tex.SampleLevel(samp, uv, 0).x;
    if (d == 1.0)
        d += 100000.1;
    return saturate(((d + shift) - projZ) * 1000000.0);
}

// loopOne is always exact 1.0f at runtime (lightRadius >= 0 > -1), preventing FXC LICM from hoisting
// shadow/cubemap texture fetches unconditionally before the light loop.
float EvalSunShadow(float3 worldPos, float3 normal, float loopOne)
{
    uint cMin = (uint)cb0[940].x;
    uint cMax = (uint)cb0[940].y;
    float4 shadowPos = float4(worldPos + normal * 0.1, loopOne);
    float result = 0.0;
    bool done = false;

    [branch]
    if (cMin == 0u)
    {
        [branch]
        if (cMax >= 1u)
        {
            bool in0;
            float s0 = SampleCascade(t11, s11, shadowPos, 942u, cb0[869].x, cb0[96].x, cb0[947].x, in0);
            if (in0)
            {
                result = s0;
                done = true;
            }
        }
        else
        {
            result = SampleCascadeUncond(t11, s11, shadowPos, 942u, cb0[869].x, cb0[96].x, cb0[947].x);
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
            float s1 = SampleCascade(t12, s12, shadowPos, 97u, cb0[869].y, cb0[96].y, cb0[947].y, in1);
            if (in1)
            {
                result = s1;
                done = true;
            }
        }
        else
        {
            result = SampleCascadeUncond(t12, s12, shadowPos, 97u, cb0[869].y, cb0[96].y, cb0[947].y);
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
            float s2 = SampleCascade(t13, s13, shadowPos, 1173u, cb0[869].z, cb0[96].z, cb0[947].z, in2);
            if (in2)
            {
                result = s2;
                done = true;
            }
        }
        else
        {
            result = SampleCascadeUncond(t13, s13, shadowPos, 1173u, cb0[869].z, cb0[96].z, cb0[947].z);
            done = true;
        }
    }

    [branch]
    if (!done && cMin <= 3u && cMax >= 3u)
    {
        result = SampleCascadeUncond(t14, s14, shadowPos, 1404u, cb0[869].w, cb0[96].w, cb0[947].w);
    }

    return result;
}

PSOut main(PSIn input)
{
    PSOut res;
    float2 uv = input.uv0.xy;

    float4 r0 = t1.SampleLevel(s7, uv, 0);
    float2 snap = trunc(uv * cb0[1108].xy);
    float2 sampleUV = snap * cb0[1108].zw + cb0[1108].zw * 0.5;
    float4 r2 = t2.SampleLevel(s7, sampleUV, 0);

    // ~50% of pixels are screen-space hits or skipped reflections (r2.z == 0): pass through immediately.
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
        res.o0 = t0.SampleLevel(s7, uv, 0);
        res.o1 = r0;
#ifdef USE_TILE_UAV
        MarkTile(input.pos.xy, res.o0, res.o1);
#endif
        return res;
    }

    [branch]
    if (r2.w == 0.0)
    {
        res.o0 = float4(0.0, 0.0, 0.0, 0.0);
        res.o1 = float4(0.0, 0.0, 0.0, r0.w);
#ifdef USE_TILE_UAV
        MarkTile(input.pos.xy, res.o0, res.o1);
#endif
        return res;
    }

    float4 r4 = t0.SampleLevel(s7, sampleUV, 0);
    float3 r5 = t1.SampleLevel(s7, sampleUV, 0).xyz;
    float4 r6 = t3.SampleLevel(s7, sampleUV, 0);

    float normLen = length(r4.xyz);
    r4.xyz /= max(normLen, 1.0);

    int packed = (int)abs(r4.w);
    float3 specRefl = float3((float)(packed & 15), (float)((packed >> 4) & 15), (float)((packed >> 8) & 15));
    specRefl *= (1.0 / 15.0);
    specRefl *= specRefl;
    specRefl *= specRefl;

    if (r4.w < 0.0)
        r4.xyz *= 0.3;

    float emissive = min(max(normLen - 1.0, 0.0) * cb0[946].x, 10.0);
    float distFade = min(abs(r6.w) / max(min(cb0[870].x, cb0[872].z), 0.001), 1.0);
    bool isMiss = (cb0[870].x + 0.5) < abs(r6.w);

    float3 worldPos = r2.xyz + cb0[1401].xyz;
    bool useTreeSky = (cb0[1409].x != 0.0);
    float3 skyFallback = useTreeSky
        ? float3(1.0, 1.0, 1.0)
        : float3(cb0[871].w * cb0[1409].z, cb0[871].w * cb0[1409].w, cb0[871].w * cb0[939].y);
    bool useSkyAmbient = (cb0[941].y < 0.0);
    float3 initAmbient = useSkyAmbient ? skyFallback : cb0[941].xyz;

    uint numLights = (uint)cb0[1403].x;
    float oneMinusNormLen = max(1.0 - length(r4.xyz), 0.0);
    float3 reflDir = isMiss ? -r4.xyz : normalize(r2.xyz);
    reflDir = reflDir - 2.0 * dot(reflDir, r4.xyz) * r4.xyz;
    float specMip = 6.162310 - sqrt(abs(r2.w) * 255.0) * 0.497418;
    float3 skyLightTint = cb0[871].x * cb0[1402].xyz;

    // Issue all 6 cubemap fetches overlapped before the light loop (matching Xe2 texture latency hiding when
    // all 3 envprobes are active, while avoiding ddx/ddy/SampleGrad overhead and keeping pass-through pixels
    // exited early above).
    float4 dc0 = t4.Sample(s7, r4.xyz);
    float3 diffCube0 = dc0.xyz * (dc0.w * 16.0);
    float4 sc0 = t7.SampleLevel(s7, reflDir, specMip);
    float3 specCube0 = sc0.xyz * (sc0.w * 16.0);
    float4 dc1 = t5.Sample(s7, r4.xyz);
    float3 diffCube1 = dc1.xyz * (dc1.w * 16.0);
    float4 sc1 = t8.SampleLevel(s7, reflDir, specMip);
    float3 specCube1 = sc1.xyz * (sc1.w * 16.0);
    float4 dc2 = t6.Sample(s7, r4.xyz);
    float3 diffCube2 = dc2.xyz * (dc2.w * 16.0);
    float4 sc2 = t9.SampleLevel(s7, reflDir, specMip);
    float3 specCube2 = sc2.xyz * (sc2.w * 16.0);

    float4 worldPos4 = float4(worldPos, 1.0);
    float4 hitRelCam4 = float4(r2.xyz, 1.0);

    float3 directAccum = float3(0.0, 0.0, 0.0);
    float3 specProbeAccum = float3(0.0, 0.0, 0.0);
    float3 diffProbeAccum = initAmbient;
    uint probeCount = 0u;
    bool sunShadowComputed = false;
    float sunShadowVal = 0.0;

    [loop]
    for (uint i = 0u; i < numLights; i++)
    {
        uint lightType = 0u;
        bool castsShadow = false;
        float3 lightDir = float3(0.0, 0.0, 0.0);
        float coneAngle = 0.0;
        float3 lightPos = float3(0.0, 0.0, 0.0);
        float3 lightCol = float3(0.0, 0.0, 0.0);
        float specMult = 0.0;
        float lightRadius = 0.0;

        if (i < 32u)
        {
            float4 info = cb0[1044u + i];
            float4 ldir = cb0[906u + i];
            float4 lpos = cb0[873u + i];
            lightType = (uint)info.x;
            castsShadow = (info.y > 0.0);
            specMult = info.z;
            lightDir = ldir.xyz;
            coneAngle = ldir.w;
            lightPos = lpos.xyz;
            lightRadius = lpos.w;
            lightCol = cb0[1109u + i].xyz;
        }

        if (lightRadius == 0.0)
            break;

        if (isMiss && (lightType != 1u))
            continue;

        float3 toLight = lightPos - worldPos;
        float distSq = dot(toLight, toLight);
        if (lightRadius < 0.0 || distSq > lightRadius * lightRadius)
            continue;

        uint clipBase = i * 3u;
        if (cb0[948u + clipBase].x != 0.0)
        {
            float cx = dot(cb0[948u + clipBase], worldPos4);
            float cy = dot(cb0[949u + clipBase], worldPos4);
            float cz = dot(cb0[950u + clipBase], worldPos4);
            if (!(cx > 0.0 && cx < 1.0 && cy > 0.0 && cy < 1.0 && cz > 0.0 && cz < 1.0))
                continue;
        }

        float3 L = toLight * rsqrt(distSq);
        bool isProbe = (lightType == 1u);
        float NdotL = isProbe ? 1.0 : saturate(dot(r4.xyz, L) + oneMinusNormLen * 0.5);

        [branch]
        if (NdotL > 0.0)
        {
            if (isProbe)
            {
                float3 probeDiff = float3(0.0, 0.0, 0.0);
                float3 probeSpec = float3(0.0, 0.0, 0.0);

                if (probeCount == 0u)
                {
                    probeDiff = diffCube0 * lightCol;
                    probeSpec = specCube0 * (specMult * lightCol);
                }
                else if (probeCount == 1u)
                {
                    probeDiff = diffCube1 * lightCol;
                    probeSpec = specCube1 * (specMult * lightCol);
                }
                else if (probeCount == 2u)
                {
                    probeDiff = diffCube2 * lightCol;
                    probeSpec = specCube2 * (specMult * lightCol);
                }

                float invR = 1.0 / lightRadius;
                float att = max(1.0 - distSq * (invR * invR), 0.0);
                if (lightRadius > 5000.0)
                    probeDiff += skyLightTint * 0.5;
                diffProbeAccum = lerp(diffProbeAccum, probeDiff, att);
                specProbeAccum = lerp(specProbeAccum, probeSpec, att);
                probeCount++;
            }
            else
            {
                float cone = 1.0;
                [branch]
                if (coneAngle != 0.0)
                {
                    float a = acos(dot(lightDir, -L));
                    cone = saturate((coneAngle * 0.007929 - a) * 8.0);
                }
                if (!(cone > 0.0))
                    continue;

                float loopOne = (lightRadius > -1.0) ? 1.0 : 0.0;
                float shadow = 1.0;
                [branch]
                if (castsShadow)
                {
                    [branch]
                    if (lightType == 0u)
                    {
                        [branch]
                        if (!sunShadowComputed)
                        {
                            sunShadowVal = EvalSunShadow(worldPos, r4.xyz, loopOne);
                            sunShadowComputed = true;
                        }
                        shadow = sunShadowVal;
                    }
                    else [branch] if (lightType == 2u)
                    {
                        [loop]
                        for (uint f = 0u; f < 6u; f++)
                        {
                            uint sIdx = i * 6u + f;
                            uint mBase = 101u + (sIdx << 2u);
                            float sz = dot(cb0[mBase + 2u], hitRelCam4);
                            if (sz <= 0.007)
                                continue;
                            float sx = dot(cb0[mBase + 0u], hitRelCam4);
                            float sy = dot(cb0[mBase + 1u], hitRelCam4);
                            float sw = dot(cb0[mBase + 3u], hitRelCam4);
                            float2 suv = float2(sx, sy) / sw;
                            float4 ext = cb0[1209u + sIdx];
                            [branch]
                            if (suv.x >= ext.x && suv.y >= ext.y && suv.x < ext.z && suv.y < ext.w)
                            {
                                float sd = t15.SampleLevel(s15, suv, 0).x;
                                if (sd == 1.0) sd += 100000.1;
                                if (sd < (sz - 0.007))
                                    shadow = 0.0;
                                break;
                            }
                        }
                    }
                    else [branch] if (lightType == 3u)
                    {
                        uint sIdx = i * 6u;
                        uint mBase = 101u + (sIdx << 2u);
                        float sz = dot(cb0[mBase + 2u], hitRelCam4);
                        if (sz > 0.007)
                        {
                            float sx = dot(cb0[mBase + 0u], hitRelCam4);
                            float sy = dot(cb0[mBase + 1u], hitRelCam4);
                            float sw = dot(cb0[mBase + 3u], hitRelCam4);
                            float2 suv = float2(sx, sy) / sw;
                            float4 ext = cb0[1209u + sIdx];
                            [branch]
                            if (suv.x >= ext.x && suv.y >= ext.y && suv.x < ext.z && suv.y < ext.w)
                            {
                                float sd = t15.SampleLevel(s15, suv, 0).x;
                                if (sd == 1.0) sd += 100000.1;
                                if (sd < (sz - 0.007))
                                    shadow = 0.0;
                            }
                        }
                    }
                }

                if (!(shadow > 0.0))
                    continue;

                if (lightRadius < 5000.0)
                    cone *= cb0[905].x;
                float invR = 1.0 / lightRadius;
                float att = max(1.0 - distSq * (invR * invR), 0.0);
                float3 contrib = shadow * (cone * att) * (lightCol * NdotL);
                directAccum += contrib * cb0[1410].x;
            }
        }
    }

    if (!useTreeSky)
    {
        float3 svoDiff = saturate(t10.SampleLevel(s7, uv, 0).xyz);
        specProbeAccum = lerp(specProbeAccum, specProbeAccum * svoDiff, cb0[872].w);
    }

    float3 finalSpecProbe = useTreeSky ? specProbeAccum : max(skyFallback, specProbeAccum);
    float3 finalDiffProbe = max(skyFallback, diffProbeAccum);
    if (!useSkyAmbient)
    {
        finalSpecProbe = specProbeAccum;
        finalDiffProbe = diffProbeAccum;
    }

    float3 diffTotal = isMiss ? directAccum : (finalDiffProbe + directAccum);
    float3 specTotal = isMiss ? finalSpecProbe : float3(0.0, 0.0, 0.0);

    float3 color = diffTotal * r5 + specRefl * specTotal + 0.0001;
    color += (cb0[872].x * r5 + (specRefl * cb0[872].x) * 0.5) * distFade;
    color += r5 * emissive;
    if (cb0[872].y != 0.0)
        color = r5;

    int fogCount = min((int)cb0[938].x, 32);
    [branch]
    if (fogCount > 0)
    {
        float4 rayOrigin = float4((r2.xyz - r6.w * r6.xyz) + cb0[1401].xyz, 1.0);
        float fogDist[32];
        float4 fogCol[32];
        int hitCount = 0;

        [loop]
        for (int k = 0; k < fogCount; k++)
        {
            uint mBase = (uint)k * 3u;
            float3 origObj = float3(dot(cb0[mBase + 0u], rayOrigin),
                                    dot(cb0[mBase + 1u], rayOrigin),
                                    dot(cb0[mBase + 2u], rayOrigin));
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

            float3 entryPos = rayOrigin.xyz + (r6.xyz * tNear) * invDirLen;
            float clampedFar = max(min(tFar, maxRayT), tNear);
            float3 segVec = (r6.xyz * (clampedFar - tNear)) * invDirLen;
            float segLen = length(segVec);

            float4 hfBase = cb0[1177u + (uint)k];
            float4 hfDir  = cb0[1141u + (uint)k];
            float h0 = dot(entryPos - hfBase.xyz, hfDir.xyz);
            float optical = segLen * exp2(h0 * -1.442695);
            float dh = dot(segVec, hfDir.xyz);
            if (abs(dh) > 0.001)
                optical *= (1.0 - exp2(dh * -1.442695)) / dh;

            float3 fColor = cb3[2].w * cb0[1076u + (uint)k].xyz;
            float density = max(optical - hfDir.w, 0.0);
            float alpha = 1.0 - exp2(density * -hfBase.w);

            fogDist[hitCount] = tNear;
            fogCol[hitCount] = float4(fColor, alpha);
            hitCount++;
        }

        if (hitCount > 1)
        {
            [loop]
            for (int a = 0; a < hitCount; a++)
            {
                float bestDist = fogDist[a];
                int bestIdx = a;
                [loop]
                for (int b = a + 1; b < hitCount; b++)
                {
                    if (bestDist >= fogDist[b])
                        bestIdx = b;
                }
                if (bestIdx != a)
                {
                    float tmpD = fogDist[bestIdx];
                    float4 tmpC = fogCol[bestIdx];
                    fogDist[bestIdx] = fogDist[a];
                    fogCol[bestIdx] = fogCol[a];
                    fogDist[a] = tmpD;
                    fogCol[a] = tmpC;
                }
            }
        }

        [loop]
        for (int c = 0; c < hitCount; c++)
        {
            color = lerp(color, fogCol[c].xyz, fogCol[c].w);
        }
    }

    color = min(color, 100.0);
    float lum = length(color);
    res.o0 = float4(r6.xyz * lum, lum);

    float3 camToRayOrigin = (worldPos - normalize(r6.xyz) * abs(r6.w)) - cb0[1401].xyz;
    float dCam = length(camToRayOrigin);
    res.o1 = float4(color, r0.w + dCam / (abs(r6.w) + dCam));
#ifdef USE_TILE_UAV
    MarkTile(input.pos.xy, res.o0, res.o1);
#endif
    return res;
}
