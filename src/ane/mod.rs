pub mod ffi;
pub mod vision;

// Apple Accelerate CBLAS 常量
const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    pub(crate) fn erff(x: f32) -> f32;
}

/// 行主序单精度矩阵乘：C[m, n] = A[m, k] @ B[n, k]^T（通过 Apple Accelerate AMX 加速）。
pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    assert_eq!(c.len(), m * n);
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

/// BF16 位模式转 f32。
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE 754 binary16 位模式转 f32。
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // 次正规数规格化
        let mut e = 127 - 14;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}

/// f32 转 IEEE 754 binary16（四舍五入到偶，溢出饱和到 ±65504 避免 Inf）。
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let clamped = v.clamp(-65504.0, 65504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        let round = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (round as u16);
    }
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    let half_mant = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (half_mant & 0x0080_0000) != 0 {
        let new_exp = exp + 1;
        if new_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((exp as u16) << 10) | ((half_mant >> 13) as u16)
}
