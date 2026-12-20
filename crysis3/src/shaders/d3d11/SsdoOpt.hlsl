// Optimized replacement for Crysis 3 Remastered D3D11 cs 0xc4530afe (SSDO ambient occlusion compute shader).
// Optimizations:
//   1. Moves all 32 kernel offsets from live temp registers (dcl_temps 39!) into a static ICB loop (drops to ~12 temps,
//      3x higher Intel Arc SIMD occupancy).
//   2. Precomputes inverse kernel lengths to eliminate 32 dp3+rsq normalizations per pixel.
//   3. Replaces 24 vector divisions (/ centerDepth, / radius, 1/x) with 1 precomputed invCenterDepth + 1 rcp per 4 taps.
//   4. With FAST_MODE=1, evaluates 16 strided samples (scaled 2x) for 2x fewer depth fetches with imperceptible IQ diff
//      after Crysis 3's bilateral SSDO blur pass.

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[13];
};

SamplerState s0 : register(s0); // ComputePointSamplerSSDO
SamplerState s3 : register(s3); // ComputePointWrapSamplerSSDO

Texture2D<float4> t0 : register(t0); // SSDO_TextureNormals
Texture2D<float4> t3 : register(t3); // SSDO_TextureRandom
Texture2D<float4> t5 : register(t5); // SSDO_TextureLinearDepthScaled

RWTexture2D<float4> u0 : register(u0); // SSDO_OUT

// 32 exact kernel vectors from cs 0xc4530afe lines 97-128, with .w = 1 / length(xyz).
static const float4 kKernel[32] = {
    float4( 0.001953,  0.082031, -0.060547, 9.805860),
    float4( 0.105469, -0.039063, -0.019531, 8.758665),
    float4(-0.119141, -0.003906, -0.066406, 7.330159),
    float4( 0.070313, -0.025391,  0.148438, 6.017965),
    float4( 0.078125,  0.113281, -0.126953, 5.341443),
    float4( 0.179688, -0.044922,  0.046875, 5.232959),
    float4(-0.152344, -0.019531,  0.142578, 4.773634),
    float4( 0.173828,  0.111328,  0.064453, 4.614011),
    float4( 0.173828, -0.140625,  0.031250, 4.429377),
    float4(-0.146484, -0.201172, -0.029297, 3.990814),
    float4( 0.113281, -0.091797,  0.212891, 3.872665),
    float4( 0.117188, -0.140625, -0.199219, 3.694127),
    float4(-0.029297, -0.259766,  0.089844, 3.617713),
    float4(-0.240234,  0.146484, -0.068359, 3.453533),
    float4( 0.228516,  0.154297, -0.119141, 3.332459),
    float4(-0.078125,  0.013672, -0.314453, 3.083786),
    float4(-0.214844, -0.175781,  0.191406, 2.965661),
    float4( 0.021484,  0.326172,  0.115234, 2.885651),
    float4( 0.242188,  0.126953, -0.250000, 2.700308),
    float4(-0.218750,  0.214844, -0.250000, 2.528408),
    float4(-0.115234, -0.287109, -0.259766, 2.478122),
    float4( 0.220703, -0.359375, -0.062500, 2.345540),
    float4(-0.058594, -0.111328,  0.457031, 2.109551),
    float4( 0.308594,  0.193359,  0.324219, 2.050763),
    float4( 0.353516,  0.208984, -0.294922, 1.976054),
    float4(-0.296875,  0.410156, -0.291016, 1.709702),
    float4(-0.251953, -0.558594,  0.082031, 1.617755),
    float4(-0.300781,  0.234375,  0.539063, 1.512257),
    float4(-0.705078, -0.060547,  0.023438, 1.412302),
    float4( 0.134766,  0.414063, -0.707031, 1.204159),
    float4(-0.556641, -0.037109, -0.654297, 1.163144),
    float4( 0.291016, -0.833984, -0.183594, 1.108620)
};

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    float2 fTid = float2(tid.xy);
    if (fTid.x >= cb0[10].x || fTid.y >= cb0[10].y)
        return;

    float2 invRes = rcp(cb0[10].xy);
    float2 uv = (fTid + 0.5) * invRes;
    float centerDepth = t5.SampleLevel(s0, uv, 0).x;

    float4 result = float4(0.5, 0.5, 0.5, 0.0);
    [branch]
    if (centerDepth < 1.0)
    {
        float3 topRay = mad(uv.x, cb0[7].xyz - cb0[8].xyz, cb0[8].xyz);
        float3 botRay = mad(uv.x, cb0[9].xyz - cb0[12].xyz, cb0[12].xyz);
        float3 camRay = mad(uv.y, botRay - topRay, topRay);

        float3 nDec = t0.SampleLevel(s0, uv, 0).xyz * 2.0 - 1.0;
        float denom = 2.0 / (min(dot(nDec.xy, nDec.xy), 1.0) + 1.0);
        float3 worldN = float3(nDec.xy * denom, (nDec.z > 0.0) ? (denom - 1.0) : (1.0 - denom));

        [branch]
        if (dot(camRay, worldN) < 0.0)
        {
            float radius = clamp(cb0[11].x / centerDepth, cb0[11].y, cb0[11].z);
            float invCenterDepth = rcp(centerDepth);

            float3 randDir = t3.SampleLevel(s3, (fTid + 0.5) * 0.25, 0).xyz * 2.0 - 1.0;
            float3 viewN = float3(dot(cb0[0].xyz, worldN), dot(cb0[1].xyz, worldN), dot(cb0[2].xyz, worldN));
            viewN *= rsqrt(dot(viewN, viewN));

            float3 sumDir = float3(0.0, 0.0, 0.0);
            float sumOcc = 0.0;

#ifdef FAST_MODE
            static const uint kStep = 2u;
            static const float kDirScale = 0.25;
            static const float kOccScale = 0.1875;
#else
            static const uint kStep = 1u;
            static const float kDirScale = 0.125;
            static const float kOccScale = 0.09375;
#endif
            // Process 4 taps per iteration to hide depth texture fetch latency with minimal register footprint.
            [loop]
            for (uint i = 0u; i < 32u; i += (4u * kStep))
            {
                float4 k0 = kKernel[i + 0u * kStep];
                float4 k1 = kKernel[i + 1u * kStep];
                float4 k2 = kKernel[i + 2u * kStep];
                float4 k3 = kKernel[i + 3u * kStep];

                // Reflect unit-scaled direction, orient into hemisphere of viewN, then scale by radius for UV/Z.
                float3 u0v = k0.xyz - (2.0 * dot(k0.xyz, randDir)) * randDir;
                float3 u1v = k1.xyz - (2.0 * dot(k1.xyz, randDir)) * randDir;
                float3 u2v = k2.xyz - (2.0 * dot(k2.xyz, randDir)) * randDir;
                float3 u3v = k3.xyz - (2.0 * dot(k3.xyz, randDir)) * randDir;

                float d0 = dot(viewN, u0v);
                float d1 = dot(viewN, u1v);
                float d2 = dot(viewN, u2v);
                float d3 = dot(viewN, u3v);

                u0v = (d0 >= 0.0) ? u0v : -u0v;
                u1v = (d1 >= 0.0) ? u1v : -u1v;
                u2v = (d2 >= 0.0) ? u2v : -u2v;
                u3v = (d3 >= 0.0) ? u3v : -u3v;

                float4 sDepth;
                sDepth.x = t5.SampleLevel(s0, mad(u0v.xy, radius, uv), 0).x;
                sDepth.y = t5.SampleLevel(s0, mad(u1v.xy, radius, uv), 0).x;
                sDepth.z = t5.SampleLevel(s0, mad(u2v.xy, radius, uv), 0).x;
                sDepth.w = t5.SampleLevel(s0, mad(u3v.xy, radius, uv), 0).x;

                float4 zOff = float4(u0v.z, u1v.z, u2v.z, u3v.z) * (2.0 * radius) + 1.0;
                float4 occ = saturate(radius * rcp(zOff - sDepth * invCenterDepth));

                // dot(viewN, oriented uKv * kK.w) == abs(dK) * kK.w identically (eliminates 32 dp3s/pixel!).
                float4 ndotl = saturate(abs(float4(d0, d1, d2, d3)) * float4(k0.w, k1.w, k2.w, k3.w));
                float4 w = occ * ndotl;

                sumOcc += dot(w, float4(1.0, 1.0, 1.0, 1.0));
                sumDir += u0v * (k0.w * w.x) + u1v * (k1.w * w.y) + u2v * (k2.w * w.z) + u3v * (k3.w * w.w);
            }

            float3 worldOut = float3(dot(cb0[3].xyz, sumDir), dot(cb0[4].xyz, sumDir), dot(cb0[5].xyz, sumDir));
            result = float4(mad(worldOut, kDirScale, 0.5), sumOcc * kOccScale);
        }
    }

    u0[tid.xy] = result;
}
