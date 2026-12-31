#include "FastDegrainShared.h"

#if defined(MVTOOLS_X86)

#include <immintrin.h>

namespace {

// Adds the slots of the frame itself to a list, so that it has an even number of entries
static MVU_FORCE_INLINE uint64_t AddCenterSlots(uint64_t slots, bool onlyCenter) noexcept {
    // A signed byte can't hold all of the weight, so where the frame is all there is it needs two halves, with nothing to fill up
    const uint64_t center = std::popcount(slots) % 2 == 0 ? 3 : onlyCenter ? 11 : 4;
    return slots | center << kFastCenterSlot;
}

// The largest weight that is still a signed byte after a half pixel has made it 5/4 of itself
constexpr int kMaxByteWeight = 101;

struct FastDegrainKernel_AVX2 {
    static MVU_FORCE_INLINE __m256i Load(const void *p) noexcept {
        return _mm256_loadu_si256(static_cast<const __m256i *>(p));
    }

    static MVU_FORCE_INLINE void Store(void *p, __m256i v) noexcept {
        _mm256_storeu_si256(static_cast<__m256i *>(p), v);
    }

    static MVU_FORCE_INLINE __m256i LowerHalves(__m256i a) noexcept {
        return _mm256_and_si256(a, _mm256_set1_epi32(0xFFFF));
    }

    // Writes up to 15 blocks more than there are, and reads as many
    static bool PrepareRow(const FastDegrainJob &job, const FastDegrainRow &row, int by, int minY, int maxY) noexcept {
        const __m256i lowY = _mm256_set1_epi16(static_cast<int16_t>(minY));
        const __m256i highY = _mm256_set1_epi16(static_cast<int16_t>(maxY));
        const __m256i step = _mm256_setr_epi16(0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240);
        bool sound = true;

        for (int bx = 0; bx < job.nBlkX; bx += 16) {
            // The largest pictures just fit into 16 bits
            const __m256i lowX = _mm256_subs_epi16(_mm256_set1_epi16(static_cast<int16_t>(-2 * (8 * bx + job.nReach))), step);
            const __m256i highX = _mm256_subs_epi16(_mm256_set1_epi16(static_cast<int16_t>(2 * (8 * (job.nBlkX - 1 - bx) + job.nReach) - 1)), step);
            __m256i outside = _mm256_setzero_si256();

            __m256 weights[kFastMaxRefs][2];
            __m256 sums[2];
            sums[0] = sums[1] = _mm256_set1_ps(job.centerUserWeight * 1.00001f); // more than all rounding below
            for (int r = 0; r < job.nRefs; r++) {
                const FastVectorPlanes &vectors = *job.refs[r].vectors;
                const ptrdiff_t offset = by * vectors.stride + bx;
                const __m256i x = Load(vectors.x + offset);
                const __m256i y = Load(vectors.y + offset);
                outside = _mm256_or_si256(outside, _mm256_or_si256(_mm256_cmpgt_epi16(lowX, x), _mm256_cmpgt_epi16(x, highX)));
                outside = _mm256_or_si256(outside, _mm256_or_si256(_mm256_cmpgt_epi16(lowY, y), _mm256_cmpgt_epi16(y, highY)));
                Store(row.X(r) + bx, x);
                Store(row.Y(r) + bx, y);

                const __m256 thSAD2 = _mm256_set1_ps(job.refs[r].thSAD * job.refs[r].thSAD);
                const __m256 userWeight = _mm256_set1_ps(job.refs[r].userWeight);
                for (int i = 0; i < 2; i++) {
                    __m256 sad = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(vectors.sad + offset + 8 * i))));
                    __m256 sad2 = _mm256_mul_ps(sad, sad);
                    // 0 / 0 becomes 0 too
                    __m256 weight = _mm256_max_ps(_mm256_div_ps(_mm256_sub_ps(thSAD2, sad2), _mm256_add_ps(thSAD2, sad2)), _mm256_setzero_ps());
                    weights[r][i] = _mm256_mul_ps(weight, userWeight);
                    sums[i] = _mm256_add_ps(sums[i], weights[r][i]);
                }
            }
            for (__m256 &sum : sums)
                sum = _mm256_and_ps(_mm256_div_ps(_mm256_set1_ps(256.0f), sum), _mm256_cmp_ps(sum, _mm256_setzero_ps(), _CMP_GT_OQ));
            for (int r = 0; r < job.nRefs; r++) {
                __m256i low = _mm256_cvttps_epi32(_mm256_mul_ps(weights[r][0], sums[0]));
                __m256i high = _mm256_cvttps_epi32(_mm256_mul_ps(weights[r][1], sums[1]));
                Store(row.Weights(r) + bx, _mm256_slli_epi16(_mm256_permute4x64_epi64(_mm256_packus_epi32(low, high), 0xD8), 5));
            }

            const uint32_t blocks = job.nBlkX - bx < 16 ? (1u << 2 * (job.nBlkX - bx)) - 1 : 0xFFFFFFFF; // two bits each
            sound = sound && !(static_cast<uint32_t>(_mm256_movemask_epi8(outside)) & blocks);
        }
        return sound;
    }

    // Two entries above each other, each a vector and its pair of weights
    struct EntryPair {
        __m256i vectors[2];
        __m256i weights[2];

        // Gives the weights of the other pair to these entries where they have the same vectors, and joins what is left if
        // those two agree
        MVU_FORCE_INLINE void Take(EntryPair &other) noexcept {
            for (int i = 0; i < 2; i++) {
                const __m256i first = _mm256_cmpeq_epi32(other.vectors[i], vectors[0]);
                const __m256i second = _mm256_andnot_si256(first, _mm256_cmpeq_epi32(other.vectors[i], vectors[1]));
                weights[0] = _mm256_add_epi32(weights[0], _mm256_and_si256(first, other.weights[i]));
                weights[1] = _mm256_add_epi32(weights[1], _mm256_and_si256(second, other.weights[i]));
                other.weights[i] = _mm256_andnot_si256(_mm256_or_si256(first, second), other.weights[i]);
            }
            other.Join();
        }

        MVU_FORCE_INLINE void Join() noexcept {
            const __m256i same = _mm256_cmpeq_epi32(vectors[0], vectors[1]);
            weights[0] = _mm256_add_epi32(weights[0], _mm256_and_si256(same, weights[1]));
            weights[1] = _mm256_andnot_si256(same, weights[1]);
        }
    };

    static bool ListEntries(FastDegrainEntries &e, const FastDegrainJob &job, const FastDegrainRow &above, const FastDegrainRow &below, int bx, int pixelSize, uint32_t (&rounding)[kFastUnits]) noexcept {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i bytes = _mm256_set1_epi32(0x00FF00FF);
        const __m256i halfXBit = _mm256_set1_epi32(1);
        const __m256i halfYBit = _mm256_set1_epi32(0x00010000);
        const __m256i anyHalf = _mm256_set1_epi32(0x00010001);
        const __m256i anyHalfChroma = _mm256_set1_epi32(0x00020002);
        const __m128i pixelShift = _mm_cvtsi32_si128(pixelSize - 1);
        const __m256i lumaPitch = _mm256_set1_epi32(static_cast<int>(job.center->nLumaPitch));
        const __m256i chromaPitch = _mm256_set1_epi32(static_cast<int>(job.center->nChromaPitch));
        const __m256i weightRounding = Load(rounding);

        __m256i sum = zero;
        __m256i lumaRounding = zero;
        __m256i chromaRounding = zero;
        __m256i used[2] = { zero, zero };
        __m256i halfX[2] = { zero, zero };
        __m256i halfY[2] = { zero, zero };

        for (int r = 0; r < job.nRefs; r++) {
            EntryPair middle, left, right;
            for (int i = 0; i < 2; i++) {
                const FastDegrainRow &row = i == 0 ? above : below;
                const __m256i x = Load(row.X(r) + bx);
                const __m256i y = Load(row.Y(r) + bx);
                const __m256i weights = Load(row.Weights(r) + bx);
                middle.vectors[i] = _mm256_or_si256(LowerHalves(x), _mm256_slli_epi32(y, 16));
                middle.weights[i] = _mm256_or_si256(LowerHalves(weights), _mm256_slli_epi32(weights, 16));
                left.vectors[i] = _mm256_or_si256(LowerHalves(Load(row.X(r) + bx - 1)), _mm256_slli_epi32(Load(row.Y(r) + bx - 1), 16));
                left.weights[i] = LowerHalves(Load(row.Weights(r) + bx - 1));
                right.vectors[i] = _mm256_or_si256(_mm256_srli_epi32(x, 16), _mm256_andnot_si256(_mm256_set1_epi32(0xFFFF), y));
                right.weights[i] = _mm256_andnot_si256(_mm256_set1_epi32(0xFFFF), weights);
            }
            middle.Take(left);
            middle.Take(right);
            middle.Join();

            const EntryPair *pairs[] = { &middle, &left, &right };
            __m256i moved = zero;
            for (int i = 0; i < kFastSlots; i++) {
                const int slot = r * kFastSlots + i;
                const int word = slot / 24;
                const __m256i v = pairs[i / 2]->vectors[i % 2];
                __m256i w = _mm256_and_si256(_mm256_srli_epi32(_mm256_add_epi32(pairs[i / 2]->weights[i % 2], weightRounding), 8), bytes);
                if (i == 0) {
                    // Only four blocks that agree have such a weight. The next entry has the same vector and nothing to do
                    // then, so it takes 64 of it. That's a multiple of 4, so all rounding remains the same
                    moved = _mm256_and_si256(_mm256_cmpgt_epi16(w, _mm256_set1_epi16(kMaxByteWeight)), _mm256_set1_epi16(64));
                    w = _mm256_sub_epi16(w, moved);
                } else if (i == 1) {
                    w = _mm256_add_epi16(w, moved);
                }
                sum = _mm256_add_epi32(sum, w);

                const __m256i bit = _mm256_andnot_si256(_mm256_cmpeq_epi32(w, zero), _mm256_set1_epi32(1 << (slot % 24)));
                const __m256i isHalfX = _mm256_cmpeq_epi32(_mm256_and_si256(v, halfXBit), halfXBit);
                const __m256i isHalfY = _mm256_cmpeq_epi32(_mm256_and_si256(v, halfYBit), halfYBit);
                const __m256i isBoth = _mm256_and_si256(isHalfX, isHalfY);
                used[word] = _mm256_or_si256(used[word], bit);
                halfX[word] = _mm256_or_si256(halfX[word], _mm256_and_si256(isHalfX, bit));
                halfY[word] = _mm256_or_si256(halfY[word], _mm256_and_si256(isHalfY, bit));
                lumaRounding = _mm256_add_epi32(lumaRounding, _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(v, anyHalf), zero), w));
                chromaRounding = _mm256_add_epi32(chromaRounding, _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(v, anyHalfChroma), zero), w));

                // 5/4 and -1/4 between two pixels, two halves between four
                const __m256i quarter = _mm256_and_si256(_mm256_srli_epi32(_mm256_add_epi32(w, _mm256_set1_epi32(0x00020002)), 2), bytes);
                const __m256i half = _mm256_and_si256(_mm256_srli_epi32(w, 1), _mm256_set1_epi32(0x007F007F));
                const __m256i first = _mm256_blendv_epi8(_mm256_add_epi32(w, quarter), half, isBoth);
                const __m256i second = _mm256_blendv_epi8(_mm256_sub_epi16(zero, quarter), _mm256_sub_epi32(w, half), isBoth);
                Store(e.halfWeights[slot], _mm256_or_si256(_mm256_and_si256(first, bytes), _mm256_slli_epi16(second, 8)));

                Store(e.weights[slot], w);
                Store(e.vectors[slot], v);
                const __m256i x = _mm256_srai_epi32(_mm256_slli_epi32(v, 16), 17);
                const __m256i y = _mm256_srai_epi32(v, 17);
                Store(e.lumaOffset[slot], _mm256_add_epi32(_mm256_sll_epi32(x, pixelShift), _mm256_mullo_epi32(y, lumaPitch)));
                Store(e.chromaOffset[slot], _mm256_add_epi32(_mm256_sll_epi32(_mm256_andnot_si256(_mm256_set1_epi32(1), x), pixelShift),
                    _mm256_mullo_epi32(_mm256_srai_epi32(y, 1), chromaPitch)));
            }
        }

        const __m256i center = _mm256_sub_epi16(_mm256_set1_epi16(128), sum);
        const __m256i halfCenter = _mm256_srli_epi16(center, 1);
        Store(e.weights[kFastCenterSlot], halfCenter);
        Store(e.weights[kFastCenterSlot + 1], _mm256_sub_epi16(center, halfCenter));
        Store(e.weights[kFastCenterSlot + 2], center);
        Store(e.weights[kFastCenterSlot + 3], zero);
        Store(e.onlyCenter, _mm256_and_si256(center, _mm256_set1_epi16(128)));
        Store(e.lumaRounding, _mm256_srli_epi16(lumaRounding, 2));
        Store(e.chromaRounding, _mm256_srli_epi16(chromaRounding, 2));
        for (int i = 0; i < 2; i++) {
            Store(e.used[i], used[i]);
            Store(e.halfX[i], halfX[i]);
            Store(e.halfY[i], halfY[i]);
        }

        const __m256i above128 = _mm256_cmpgt_epi16(sum, _mm256_set1_epi16(128));
        Store(rounding, _mm256_andnot_si256(above128, weightRounding));
        return _mm256_testz_si256(above128, above128);
    }

    // 8 bits: two rows at a time, weights as signed bytes

    static constexpr int bias = 16384; // keeps the sums above 0, they never reach 65536

    static MVU_FORCE_INLINE __m256i TwoRows(const uint8_t *p, ptrdiff_t pitch) noexcept {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p)), _mm_loadu_si128((const __m128i *)(p + pitch)), 1);
    }

    // Rows 1 and 2 out of 0 1 and 2 3
    static MVU_FORCE_INLINE __m256i MiddleRows(__m256i a, __m256i b) noexcept {
        return _mm256_permute2x128_si256(a, b, 0x21);
    }

    struct Weights8 {
        __m256i left, right;

        // The weights of two entries, in the lower and the upper byte of each half
        MVU_FORCE_INLINE Weights8(uint32_t weights) noexcept :
            left(_mm256_set1_epi16(static_cast<int16_t>(weights))), right(_mm256_set1_epi16(static_cast<int16_t>(weights >> 16))) {}
    };

    // Two rows of 16 sums
    struct Sums8 {
        __m256i left, right;

        MVU_FORCE_INLINE Sums8(uint32_t rounding) noexcept :
            left(_mm256_set1_epi16(static_cast<int16_t>(bias + 64 - LeftWeight(rounding)))), right(_mm256_set1_epi16(static_cast<int16_t>(bias + 64 - RightWeight(rounding)))) {}

        MVU_FORCE_INLINE void Add(__m256i a, __m256i b, const Weights8 &w) noexcept {
            left = _mm256_add_epi16(left, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(a, b), w.left));
            right = _mm256_add_epi16(right, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a, b), w.right));
        }

        MVU_FORCE_INLINE __m256i Pixels() const noexcept {
            const __m256i offset = _mm256_set1_epi16(static_cast<int16_t>(bias));
            return _mm256_packus_epi16(_mm256_srli_epi16(_mm256_subs_epu16(left, offset), 7), _mm256_srli_epi16(_mm256_subs_epu16(right, offset), 7));
        }
    };

    static MVU_FORCE_INLINE uint32_t ByteWeights(uint32_t first, uint32_t second) noexcept {
        return (first & 0x00FF00FF) | (second & 0x00FF00FF) << 8;
    }

    static MVU_FORCE_INLINE void Luma8(uint8_t *pDst, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        const ptrdiff_t pitch = p.nLumaPitch;
        const Sums8 start(e.lumaRounding[unit]);
        Sums8 s0 = start, s1 = start, s2 = start, s3 = start;

        const uint64_t used = SlotBits(e.used, unit);
        const uint64_t halfX = SlotBits(e.halfX, unit);
        const uint64_t halfY = SlotBits(e.halfY, unit);

        for (uint64_t slots = halfX & ~halfY; slots; slots &= slots - 1) {
            const int slot = std::countr_zero(slots);
            const Weights8 w(e.halfWeights[slot][unit]);
            const uint8_t *pRef = LumaPixels<uint8_t>(e, p, slot, unit, x);
            auto add = [&](Sums8 &s, const uint8_t *q) {
                s.Add(_mm256_avg_epu8(TwoRows(q, pitch), TwoRows(q + 1, pitch)), _mm256_avg_epu8(TwoRows(q - 1, pitch), TwoRows(q + 2, pitch)), w);
            };
            add(s0, pRef);
            add(s1, pRef + 2 * pitch);
            add(s2, pRef + 4 * pitch);
            add(s3, pRef + 6 * pitch);
        }

        for (uint64_t slots = halfY & ~halfX; slots; slots &= slots - 1) {
            const int slot = std::countr_zero(slots);
            const Weights8 w(e.halfWeights[slot][unit]);
            const uint8_t *pRef = LumaPixels<uint8_t>(e, p, slot, unit, x) - pitch;
            // Every row is read only once
            const __m256i r0 = TwoRows(pRef, pitch);
            const __m256i r2 = TwoRows(pRef + 2 * pitch, pitch);
            const __m256i r4 = TwoRows(pRef + 4 * pitch, pitch);
            const __m256i r6 = TwoRows(pRef + 6 * pitch, pitch);
            const __m256i r8 = TwoRows(pRef + 8 * pitch, pitch);
            const __m256i r10 = TwoRows(pRef + 10 * pitch, pitch);
            const __m256i r3 = MiddleRows(r2, r4);
            const __m256i r5 = MiddleRows(r4, r6);
            const __m256i r7 = MiddleRows(r6, r8);
            s0.Add(_mm256_avg_epu8(MiddleRows(r0, r2), r2), _mm256_avg_epu8(r0, r3), w);
            s1.Add(_mm256_avg_epu8(r3, r4), _mm256_avg_epu8(r2, r5), w);
            s2.Add(_mm256_avg_epu8(r5, r6), _mm256_avg_epu8(r4, r7), w);
            s3.Add(_mm256_avg_epu8(r7, r8), _mm256_avg_epu8(r6, MiddleRows(r8, r10)), w);
        }

        for (uint64_t slots = halfX & halfY; slots; slots &= slots - 1) {
            const int slot = std::countr_zero(slots);
            const Weights8 w(e.halfWeights[slot][unit]);
            const uint8_t *pRef = LumaPixels<uint8_t>(e, p, slot, unit, x);
            auto means = [&](int row) {
                return _mm256_avg_epu8(TwoRows(pRef + row * pitch, pitch), TwoRows(pRef + row * pitch + 1, pitch));
            };
            const __m256i r0 = means(0);
            const __m256i r2 = means(2);
            const __m256i r4 = means(4);
            const __m256i r6 = means(6);
            const __m256i r8 = means(8);
            s0.Add(r0, MiddleRows(r0, r2), w);
            s1.Add(r2, MiddleRows(r2, r4), w);
            s2.Add(r4, MiddleRows(r4, r6), w);
            s3.Add(r6, MiddleRows(r6, r8), w);
        }

        for (uint64_t slots = AddCenterSlots(used & ~(halfX | halfY), e.onlyCenter[unit]); slots;) {
            const int slotA = std::countr_zero(slots);
            slots &= slots - 1;
            const int slotB = std::countr_zero(slots);
            slots &= slots - 1;
            const Weights8 w(ByteWeights(e.weights[slotA][unit], e.weights[slotB][unit]));
            const uint8_t *a = LumaPixels<uint8_t>(e, p, slotA, unit, x);
            const uint8_t *b = LumaPixels<uint8_t>(e, p, slotB, unit, x);
            s0.Add(TwoRows(a, pitch), TwoRows(b, pitch), w);
            s1.Add(TwoRows(a + 2 * pitch, pitch), TwoRows(b + 2 * pitch, pitch), w);
            s2.Add(TwoRows(a + 4 * pitch, pitch), TwoRows(b + 4 * pitch, pitch), w);
            s3.Add(TwoRows(a + 6 * pitch, pitch), TwoRows(b + 6 * pitch, pitch), w);
        }

        auto write = [&](const Sums8 &s, int row) {
            const __m256i pixels = s.Pixels();
            _mm_storeu_si128((__m128i *)(pDst + row * nDstPitch), _mm256_castsi256_si128(pixels));
            _mm_storeu_si128((__m128i *)(pDst + (row + 1) * nDstPitch), _mm256_extracti128_si256(pixels, 1));
        };
        write(s0, 0);
        write(s1, 2);
        write(s2, 4);
        write(s3, 6);
    }

    static MVU_FORCE_INLINE void Chroma8(uint8_t *pDstU, uint8_t *pDstV, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        const ptrdiff_t pitch = p.nChromaPitch;
        const Sums8 start(e.chromaRounding[unit]);
        Sums8 s0 = start, s1 = start;

        for (uint64_t slots = AddCenterSlots(SlotBits(e.used, unit), e.onlyCenter[unit]); slots;) {
            const int slotA = std::countr_zero(slots);
            slots &= slots - 1;
            const int slotB = std::countr_zero(slots);
            slots &= slots - 1;
            const Weights8 w(ByteWeights(e.weights[slotA][unit], e.weights[slotB][unit]));
            const uint8_t *a[2], *b[2];
            ChromaPixels(a, e, p, slotA, unit, x);
            ChromaPixels(b, e, p, slotB, unit, x);
            s0.Add(_mm256_avg_epu8(TwoRows(a[0], pitch), TwoRows(a[1], pitch)), _mm256_avg_epu8(TwoRows(b[0], pitch), TwoRows(b[1], pitch)), w);
            s1.Add(_mm256_avg_epu8(TwoRows(a[0] + 2 * pitch, pitch), TwoRows(a[1] + 2 * pitch, pitch)),
                _mm256_avg_epu8(TwoRows(b[0] + 2 * pitch, pitch), TwoRows(b[1] + 2 * pitch, pitch)), w);
        }

        auto write = [&](const Sums8 &s, int row) {
            const __m256i order = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
            const __m256i pixels = _mm256_shuffle_epi8(s.Pixels(), order);
            const __m128i first = _mm256_castsi256_si128(pixels);
            const __m128i second = _mm256_extracti128_si256(pixels, 1);
            _mm_storel_epi64((__m128i *)(pDstU + row * nDstPitch), first);
            _mm_storeh_pi((__m64 *)(pDstV + row * nDstPitch), _mm_castsi128_ps(first));
            _mm_storel_epi64((__m128i *)(pDstU + (row + 1) * nDstPitch), second);
            _mm_storeh_pi((__m64 *)(pDstV + (row + 1) * nDstPitch), _mm_castsi128_ps(second));
        };
        write(s0, 0);
        write(s1, 2);
    }

    // 9 to 16 bits: one row at a time, 32 bit sums

    // Pairs of the weights of two entries, those of the left cell in the lower half of the register
    struct Weights16 {
        __m256i pairs;

        MVU_FORCE_INLINE Weights16(int leftA, int leftB, int rightA, int rightB) noexcept :
            pairs(_mm256_inserti128_si256(_mm256_castsi128_si256(Pair(leftA, leftB)), Pair(rightA, rightB), 1)) {}

        static MVU_FORCE_INLINE __m128i Pair(int a, int b) noexcept {
            return _mm_set1_epi32(static_cast<int>((static_cast<uint32_t>(a) & 0xFFFF) | static_cast<uint32_t>(b) << 16));
        }
    };

    // A row of 16 sums, the first four of each cell and the last four. All samples are made signed by taking 32768 off, and
    // since the weights of a cell add up to 128 this can be put back at the start
    struct Sums16 {
        __m256i first, last;

        MVU_FORCE_INLINE Sums16(uint32_t rounding) noexcept {
            constexpr int offset = 32768 * 128 + 64;
            first = last = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32(offset - LeftWeight(rounding))), _mm_set1_epi32(offset - RightWeight(rounding)), 1);
        }

        MVU_FORCE_INLINE void Add(__m256i a, __m256i b, const Weights16 &w) noexcept {
            const __m256i sign = _mm256_set1_epi16(-32768);
            a = _mm256_xor_si256(a, sign);
            b = _mm256_xor_si256(b, sign);
            first = _mm256_add_epi32(first, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), w.pairs));
            last = _mm256_add_epi32(last, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), w.pairs));
        }

        MVU_FORCE_INLINE __m256i Pixels(int pixelMax) const noexcept {
            return _mm256_min_epu16(_mm256_packus_epi32(_mm256_srai_epi32(first, 7), _mm256_srai_epi32(last, 7)), _mm256_set1_epi16(static_cast<int16_t>(pixelMax)));
        }
    };

    static MVU_FORCE_INLINE __m256i Row(const uint16_t *p) noexcept {
        return Load(p);
    }

    static MVU_FORCE_INLINE void Luma16(uint8_t *pDst, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        const ptrdiff_t pitch = p.nLumaPitch / 2;
        const uint64_t used = SlotBits(e.used, unit);
        const uint64_t halfX = SlotBits(e.halfX, unit);
        const uint64_t halfY = SlotBits(e.halfY, unit);

        auto sharpWeights = [&](int slot) {
            const int left = LeftWeight(e.weights[slot][unit]);
            const int right = RightWeight(e.weights[slot][unit]);
            const int outerLeft = (left + 2) >> 2;
            const int outerRight = (right + 2) >> 2;
            return Weights16(left + outerLeft, -outerLeft, right + outerRight, -outerRight);
        };

        // Four rows have their sums in registers
        for (int half = 0; half < 2; half++) {
            const Sums16 start(e.lumaRounding[unit]);
            Sums16 s0 = start, s1 = start, s2 = start, s3 = start;
            const ptrdiff_t skip = 4 * half * pitch;

            for (uint64_t slots = halfX & ~halfY; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const Weights16 w = sharpWeights(slot);
                const uint16_t *pRef = LumaPixels<uint16_t>(e, p, slot, unit, x) + skip;
                auto add = [&](Sums16 &s, const uint16_t *q) {
                    s.Add(_mm256_avg_epu16(Row(q), Row(q + 1)), _mm256_avg_epu16(Row(q - 1), Row(q + 2)), w);
                };
                add(s0, pRef);
                add(s1, pRef + pitch);
                add(s2, pRef + 2 * pitch);
                add(s3, pRef + 3 * pitch);
            }

            for (uint64_t slots = halfY & ~halfX; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const Weights16 w = sharpWeights(slot);
                const uint16_t *pRef = LumaPixels<uint16_t>(e, p, slot, unit, x) + skip - pitch;
                const __m256i r1 = Row(pRef + pitch);
                const __m256i r2 = Row(pRef + 2 * pitch);
                const __m256i r3 = Row(pRef + 3 * pitch);
                s0.Add(_mm256_avg_epu16(r1, r2), _mm256_avg_epu16(Row(pRef), r3), w);
                const __m256i r4 = Row(pRef + 4 * pitch);
                s1.Add(_mm256_avg_epu16(r2, r3), _mm256_avg_epu16(r1, r4), w);
                const __m256i r5 = Row(pRef + 5 * pitch);
                s2.Add(_mm256_avg_epu16(r3, r4), _mm256_avg_epu16(r2, r5), w);
                s3.Add(_mm256_avg_epu16(r4, r5), _mm256_avg_epu16(r3, Row(pRef + 6 * pitch)), w);
            }

            for (uint64_t slots = halfX & halfY; slots; slots &= slots - 1) {
                const int slot = std::countr_zero(slots);
                const int left = LeftWeight(e.weights[slot][unit]);
                const int right = RightWeight(e.weights[slot][unit]);
                const Weights16 w(left / 2, left - left / 2, right / 2, right - right / 2);
                const uint16_t *pRef = LumaPixels<uint16_t>(e, p, slot, unit, x) + skip;
                auto means = [&](int row) {
                    return _mm256_avg_epu16(Row(pRef + row * pitch), Row(pRef + row * pitch + 1));
                };
                const __m256i r1 = means(1);
                const __m256i r2 = means(2);
                const __m256i r3 = means(3);
                s0.Add(means(0), r1, w);
                s1.Add(r1, r2, w);
                s2.Add(r2, r3, w);
                s3.Add(r3, means(4), w);
            }

            for (uint64_t slots = AddCenterSlots(used & ~(halfX | halfY), e.onlyCenter[unit]); slots;) {
                const int slotA = std::countr_zero(slots);
                slots &= slots - 1;
                const int slotB = std::countr_zero(slots);
                slots &= slots - 1;
                const Weights16 w(LeftWeight(e.weights[slotA][unit]), LeftWeight(e.weights[slotB][unit]), RightWeight(e.weights[slotA][unit]), RightWeight(e.weights[slotB][unit]));
                const uint16_t *a = LumaPixels<uint16_t>(e, p, slotA, unit, x) + skip;
                const uint16_t *b = LumaPixels<uint16_t>(e, p, slotB, unit, x) + skip;
                s0.Add(Row(a), Row(b), w);
                s1.Add(Row(a + pitch), Row(b + pitch), w);
                s2.Add(Row(a + 2 * pitch), Row(b + 2 * pitch), w);
                s3.Add(Row(a + 3 * pitch), Row(b + 3 * pitch), w);
            }

            Store(pDst + 4 * half * nDstPitch, s0.Pixels(p.pixelMax));
            Store(pDst + (4 * half + 1) * nDstPitch, s1.Pixels(p.pixelMax));
            Store(pDst + (4 * half + 2) * nDstPitch, s2.Pixels(p.pixelMax));
            Store(pDst + (4 * half + 3) * nDstPitch, s3.Pixels(p.pixelMax));
        }
    }

    static MVU_FORCE_INLINE void Chroma16(uint8_t *pDstU, uint8_t *pDstV, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        const ptrdiff_t pitch = p.nChromaPitch / 2;
        const Sums16 start(e.chromaRounding[unit]);
        Sums16 s0 = start, s1 = start, s2 = start, s3 = start;

        for (uint64_t slots = AddCenterSlots(SlotBits(e.used, unit), e.onlyCenter[unit]); slots;) {
            const int slotA = std::countr_zero(slots);
            slots &= slots - 1;
            const int slotB = std::countr_zero(slots);
            slots &= slots - 1;
            const Weights16 w(LeftWeight(e.weights[slotA][unit]), LeftWeight(e.weights[slotB][unit]), RightWeight(e.weights[slotA][unit]), RightWeight(e.weights[slotB][unit]));
            const uint16_t *a[2], *b[2];
            ChromaPixels(a, e, p, slotA, unit, x);
            ChromaPixels(b, e, p, slotB, unit, x);
            auto add = [&](Sums16 &s, ptrdiff_t offset) {
                s.Add(_mm256_avg_epu16(Row(a[0] + offset), Row(a[1] + offset)), _mm256_avg_epu16(Row(b[0] + offset), Row(b[1] + offset)), w);
            };
            add(s0, 0);
            add(s1, pitch);
            add(s2, 2 * pitch);
            add(s3, 3 * pitch);
        }

        auto write = [&](const Sums16 &s, int row) {
            const __m256i order = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
            const __m256i pixels = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s.Pixels(p.pixelMax), order), 0xD8);
            _mm_storeu_si128((__m128i *)(pDstU + row * nDstPitch), _mm256_castsi256_si128(pixels));
            _mm_storeu_si128((__m128i *)(pDstV + row * nDstPitch), _mm256_extracti128_si256(pixels, 1));
        };
        write(s0, 0);
        write(s1, 1);
        write(s2, 2);
        write(s3, 3);
    }

    template<typename PixelType>
    static MVU_FORCE_INLINE void Luma(uint8_t *pDst, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        if constexpr (sizeof(PixelType) == 2)
            Luma16(pDst, nDstPitch, e, p, unit, x);
        else
            Luma8(pDst, nDstPitch, e, p, unit, x);
    }

    template<typename PixelType>
    static MVU_FORCE_INLINE void Chroma(uint8_t *pDstU, uint8_t *pDstV, ptrdiff_t nDstPitch, const FastDegrainEntries &e, const FastDegrainPlanes &p, int unit, ptrdiff_t x) noexcept {
        if constexpr (sizeof(PixelType) == 2)
            Chroma16(pDstU, pDstV, nDstPitch, e, p, unit, x);
        else
            Chroma8(pDstU, pDstV, nDstPitch, e, p, unit, x);
    }
};

} // namespace

void selectFastDegrainFunctionAVX2(FastDegrainFunction &degrain, int bytesPerSample) {
    degrain = bytesPerSample == 1 ? FastDegrainer<FastDegrainKernel_AVX2, uint8_t>::Degrain : FastDegrainer<FastDegrainKernel_AVX2, uint16_t>::Degrain;
}

#endif
