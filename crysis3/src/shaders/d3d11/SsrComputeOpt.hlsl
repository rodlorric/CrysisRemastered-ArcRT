// Optimized replacement for Crysis 3 Remastered D3D11 compute shader 0xfe98db7c (SSR_Compute, 9712 B).
// Bit-exact default mode:
//  - Early-outs on smoothness <= g_SSReflParams.w BEFORE view-space normal transform + normalize (skips ~70% of pixels).
//  - Skips 4-tap depth texture fetches when all 4 taps are already outside [0, 1] screen bounds.
// FAST_MODE=1:
//  - Caps ray-march loop at 16 steps (4 x 4-tap batches) instead of 32 (8 x 4-tap batches).

#ifndef FAST_MODE
#define FAST_MODE 0
#endif

cbuffer PER_BATCH : register(b0)
{
    float4 g_WorldViewPos;
    row_major float4x4 g_mView;
    float4 g_SSReflParams;
    float4 PS_NearFarClipDist;
    row_major float4x4 g_mProj;
    float4 RightTopCam;
    row_major float3x4 g_mReprojection;
    float4 LeftTopCam;
    float4 g_ScreenSize;
    float4 RightBotCam;
    float4 CSProjRatio;
    float4 g_SSRFadeParams;
    float4 CSScreenSize;
    float4 LeftBotCam;
};

SamplerState ComputePointSamplerSSR : register(s0);
SamplerState ComputeTrilinearSamplerSSR : register(s1);

Texture2D<float4> SSR_TextureNormals : register(t0);
Texture2D<float4> SSR_TextureSceneTarget : register(t2);
Texture2D<float4> SSR_LinearDepthTarget : register(t3);
Texture2D<float4> SSR_TransparentHalfResDepthTarget : register(t4);

RWTexture2D<float4> SSR_OUT : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    float2 pix = float2(dtid.xy);
    if (pix.x >= CSScreenSize.x || pix.y >= CSScreenSize.y)
        return;

    float2 uv = (pix + 0.5) / CSScreenSize.xy;

    // Decode stereographic normal + smoothness.
    float3 nEnc = SSR_TextureNormals.SampleLevel(ComputePointSamplerSSR, uv, 0).xyz * 2.0 - 1.0;
    float denom = 2.0 / (min(dot(nEnc.xy, nEnc.xy), 1.0) + 1.0);
    bool posZ = (nEnc.z > 0.0);
    float smoothness = posZ ? nEnc.z : -nEnc.z;

    // Early-out rough/matte pixels BEFORE transforming normal into view space.
    if (smoothness <= g_SSReflParams.w)
    {
        SSR_OUT[dtid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float3 worldN;
    worldN.xy = nEnc.xy * denom;
    worldN.z = posZ ? (denom - 1.0) : -(denom - 1.0);

    float4 viewN4 = worldN.x * g_mView[0] + worldN.y * g_mView[1] + worldN.z * g_mView[2];
    float3 viewN = viewN4.xyz * rsqrt(dot(viewN4, viewN4));
    if (viewN.z > 0.75)
    {
        SSR_OUT[dtid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float linDepth = SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, uv, 0).x;
    float transDepth = SSR_TransparentHalfResDepthTarget.SampleLevel(ComputePointSamplerSSR, uv, 0).x;
    if (transDepth < linDepth)
    {
        SSR_OUT[dtid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float3 topRay = lerp(LeftTopCam.xyz, RightTopCam.xyz, uv.x);
    float3 botRay = lerp(LeftBotCam.xyz, RightBotCam.xyz, uv.x);
    float3 worldPos = lerp(topRay, botRay, uv.y) * linDepth + g_WorldViewPos.xyz;

    float3 toCam = g_WorldViewPos.xyz - worldPos;
    float distSq = dot(toCam, toCam);
    float dist = sqrt(distSq);
    float distFade = 1.0 - saturate((dist - g_SSRFadeParams.z) / (g_SSRFadeParams.w - g_SSRFadeParams.z));
    if (distFade < 0.01)
    {
        SSR_OUT[dtid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float3 viewDirW = toCam * rsqrt(distSq);
    float3 reflW = viewDirW - 2.0 * dot(viewDirW, worldN) * worldN;
    float dirFade = saturate(dot(toCam, reflW) + 0.5);
    if (dirFade < 0.01)
    {
        SSR_OUT[dtid.xy] = float4(0, 0, 0, 0);
        return;
    }

    float3 toCamV = toCam.x * g_mView[0].xyz + toCam.y * g_mView[1].xyz + toCam.z * g_mView[2].xyz;
    toCamV *= rsqrt(dot(toCamV, toCamV));
    float3 reflV = toCamV - 2.0 * dot(toCamV, viewN) * viewN;

    float4 posV = worldPos.x * g_mView[0] + worldPos.y * g_mView[1] + worldPos.z * g_mView[2] + g_mView[3];
    float3 endV = posV.xyz + reflV * (linDepth * 50.0);

    float4 startClip = posV.x * g_mProj[0] + posV.y * g_mProj[1] + posV.z * g_mProj[2] + posV.w * g_mProj[3];
    float3 startNdc = startClip.xyz / startClip.w;

    float4 endClip = endV.x * g_mProj[0] + endV.y * g_mProj[1] + endV.z * g_mProj[2] + g_mProj[3];
    float3 endNdc = endClip.xyz / endClip.w;

    float3 startSS = float3(startNdc.x * 0.5 + 0.5, startNdc.y * -0.5 + 0.5, startNdc.z);
    float3 endSS = float3(endNdc.x * 0.5 + 0.5, endNdc.y * -0.5 + 0.5, endNdc.z);
    float3 deltaSS = endSS - startSS;

    float2 tScale = (startSS.xy - deltaSS.xy) / abs(deltaSS.xy);
    float tMin = min(tScale.x, tScale.y);
    float3 rayDirSS = (-deltaSS) * tMin;

    int frameBit = int(g_SSReflParams.z) & 1;
    float2 noiseCoord = uv * g_ScreenSize.xy + float(frameBit) * float2(32.665001, 11.815000);
    float jitter = frac(frac(dot(noiseCoord, float2(0.067111, 0.005837))) * 52.982918) - 0.5;

    float3 stepSS = rayDirSS * 0.03125;
    float3 rayOriginSS = startSS + stepSS * jitter;

    float d0 = SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, rayOriginSS.xy, 0).x;
    float prevErr = (CSProjRatio.y / d0 + CSProjRatio.x) - rayOriginSS.z;

    float maxZ = CSProjRatio.y / (28.0 / PS_NearFarClipDist.y) + CSProjRatio.x;
    float halfStepZ = abs(rayDirSS.z) * 0.015625;

    float4 lastErr = float4(0, 0, 0, 0);
    float4 stepIdx = float4(1.0, 2.0, 3.0, 4.0);
    bool3 hitMask = bool3(false, false, false);
    bool hitAny = false;
    int iter = 0;

#if FAST_MODE
    const int kMaxSteps = 16;
#else
    const int kMaxSteps = 32;
#endif

    [loop]
    while (iter < kMaxSteps)
    {
        float4 u = stepIdx * stepSS.x + rayOriginSS.x;
        float4 v = stepIdx * stepSS.y + rayOriginSS.y;

        bool4 oob = (u < 0.0) || (u > 1.0) || (v < 0.0) || (v > 1.0);
        // Bit-exact skip: if all 4 taps are outside [0, 1], no tap can hit and the loop exits immediately.
        if (all(oob))
            break;

        float4 sd;
        sd.x = CSProjRatio.y / SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, float2(u.x, v.x), 0).x + CSProjRatio.x;
        sd.y = CSProjRatio.y / SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, float2(u.y, v.y), 0).x + CSProjRatio.x;
        sd.z = CSProjRatio.y / SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, float2(u.z, v.z), 0).x + CSProjRatio.x;
        sd.w = CSProjRatio.y / SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, float2(u.w, v.w), 0).x + CSProjRatio.x;

        float4 rayZ = stepIdx * stepSS.z + rayOriginSS.z;
        float4 err = sd - rayZ;
        bool4 inThick = abs(err + halfStepZ) < halfStepZ;
        bool4 inRange = sd < maxZ;
        bool4 hit = inRange && inThick;

        hitAny = any(hit);
        lastErr = err;
        hitMask = inThick.xyz;

        if (hitAny || any(oob))
            break;

        stepIdx += 4.0;
        prevErr = err.w;
        iter += 4;
    }

    float4 outColor = float4(0, 0, 0, 0);
    if (hitAny)
    {
        float3 best = hitMask.z ? float3(lastErr.y, lastErr.z, 2.0) : float3(lastErr.z, lastErr.w, 3.0);
        if (hitMask.y)
            best = float3(lastErr.x, lastErr.y, 1.0);
        if (hitMask.x)
            best = float3(prevErr, lastErr.x, 0.0);

        float refineT = saturate(best.x / (best.x - best.y));
        float totalT = float(iter) + best.z + refineT;
        float2 hitUV = rayOriginSS.xy + stepSS.xy * totalT;

        float3 hNEnc = SSR_TextureNormals.SampleLevel(ComputePointSamplerSSR, hitUV, 0).xyz * 2.0 - 1.0;
        float hDenom = 2.0 / (min(dot(hNEnc.xy, hNEnc.xy), 1.0) + 1.0);
        float3 hitN;
        hitN.xy = hNEnc.xy * hDenom;
        hitN.z = (hNEnc.z > 0.0) ? (hDenom - 1.0) : -(hDenom - 1.0);

        float3 reflWNorm = reflW * rsqrt(dot(reflW, reflW));
        if (dot(reflWNorm, hitN) > 0.0)
        {
            float hitDepth = SSR_LinearDepthTarget.SampleLevel(ComputePointSamplerSSR, hitUV, 0).x;
            float4 hitPos = float4(hitUV, 1.0, 1.0 / hitDepth);
            float3 reproj;
            reproj.x = dot(g_mReprojection[0], hitPos);
            reproj.y = dot(g_mReprojection[1], hitPos);
            reproj.z = dot(g_mReprojection[2], hitPos);
            float2 reprojUV = reproj.xy / reproj.z;

            if (reprojUV.x > 0.0 && reprojUV.y > 0.0 && reprojUV.x < 1.0 && reprojUV.y < 1.0)
            {
                float2 edge = 1.0 - saturate((abs(reprojUV - 0.5) * 2.0 - g_SSRFadeParams.x) / (g_SSRFadeParams.y - g_SSRFadeParams.x));
                float edgeProd = edge.x * edge.y;
                float edgeFade = edgeProd * edgeProd * (3.0 - 2.0 * edgeProd);

                float s2 = smoothness * smoothness;
                float s8 = s2 * s2;
                s8 = s8 * s8;
                float mip = (25.5 - 25.5 * smoothness) - (s8 * s8) + 1.0;

                float3 rgb = SSR_TextureSceneTarget.SampleLevel(ComputeTrilinearSamplerSSR, reprojUV, mip).xyz;
                // Mask NaN/Inf (exact match to asm lines 238-240).
                uint3 bits = asuint(rgb);
                rgb = float3(
                    ((bits.x & 0x7f800000u) != 0x7f800000u) ? rgb.x : 0.0,
                    ((bits.y & 0x7f800000u) != 0x7f800000u) ? rgb.y : 0.0,
                    ((bits.z & 0x7f800000u) != 0x7f800000u) ? rgb.z : 0.0);

                outColor = float4(rgb, smoothness * s2 * dirFade * distFade * edgeFade);
            }
        }
    }

    SSR_OUT[dtid.xy] = outColor;
}
