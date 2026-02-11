use std::arch::x86_64::*;
use std::os::raw::{c_char, c_int};

const FRAME_WIDTH: usize = 64;
const FRAME_HEIGHT: usize = 64;
const FRAME_SIZE: usize = FRAME_WIDTH * FRAME_HEIGHT;

#[repr(C)]
pub struct CentroidResult {
    pub x: c_int,
    pub y: c_int,
    pub motion_detected: bool,
}

#[no_mangle]
pub extern "C" fn process_frame_simd(
    prev_frame: *const u8,
    curr_frame: *const u8,
) -> CentroidResult {
    let prev = unsafe { std::slice::from_raw_parts(prev_frame, FRAME_SIZE) };
    let curr = unsafe { std::slice::from_raw_parts(curr_frame, FRAME_SIZE) };
    
    let mut sum_x: u32 = 0;
    let mut sum_y: u32 = 0;
    let mut weight: u32 = 0;
    
    if is_x86_feature_detected!("avx2") {
        unsafe { process_frame_avx2(prev, curr, &mut sum_x, &mut sum_y, &mut weight) };
    } else if is_x86_feature_detected!("sse2") {
        unsafe { process_frame_sse2(prev, curr, &mut sum_x, &mut sum_y, &mut weight) };
    } else {
        process_frame_scalar(prev, curr, &mut sum_x, &mut sum_y, &mut weight);
    }
    
    if weight == 0 {
        CentroidResult {
            x: -1,
            y: -1,
            motion_detected: false,
        }
    } else {
        CentroidResult {
            x: (sum_x / weight) as c_int,
            y: (sum_y / weight) as c_int,
            motion_detected: true,
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn process_frame_avx2(
    prev: &[u8],
    curr: &[u8],
    sum_x: &mut u32,
    sum_y: &mut u32,
    weight: &mut u32,
) {
    let threshold = _mm256_set1_epi8(30);
    
    for y in 0..FRAME_HEIGHT {
        let row_offset = y * FRAME_WIDTH;
        
        for x in (0..FRAME_WIDTH).step_by(32) {
            let prev_chunk = _mm256_loadu_si256(prev.as_ptr().add(row_offset + x) as *const __m256i);
            let curr_chunk = _mm256_loadu_si256(curr.as_ptr().add(row_offset + x) as *const __m256i);
            
            let diff = _mm256_abs_epi8(_mm256_sub_epi8(curr_chunk, prev_chunk));
            let mask = _mm256_cmpgt_epi8(diff, threshold);
            
            let motion_bytes = _mm256_and_si256(diff, mask);
            
            let motion_sum = _mm256_sad_epu8(motion_bytes, _mm256_setzero_si256());
            let motion_weight = _mm256_extract_epi64(motion_sum, 0) as u32;
            
            if motion_weight > 0 {
                *weight += motion_weight;
                
                for i in 0..32.min(FRAME_WIDTH - x) {
                    let pixel_weight = if motion_weight > 0 { motion_weight / 32 } else { 0 };
                    *sum_x += (x + i) as u32 * pixel_weight;
                    *sum_y += y as u32 * pixel_weight;
                }
            }
        }
    }
}

#[target_feature(enable = "sse2")]
unsafe fn process_frame_sse2(
    prev: &[u8],
    curr: &[u8],
    sum_x: &mut u32,
    sum_y: &mut u32,
    weight: &mut u32,
) {
    let threshold = _mm_set1_epi8(30);
    
    for y in 0..FRAME_HEIGHT {
        let row_offset = y * FRAME_WIDTH;
        
        for x in (0..FRAME_WIDTH).step_by(16) {
            let prev_chunk = _mm_loadu_si128(prev.as_ptr().add(row_offset + x) as *const __m128i);
            let curr_chunk = _mm_loadu_si128(curr.as_ptr().add(row_offset + x) as *const __m128i);
            
            let diff = _mm_abs_epi8(_mm_sub_epi8(curr_chunk, prev_chunk));
            let mask = _mm_cmpgt_epi8(diff, threshold);
            
            let motion_bytes = _mm_and_si128(diff, mask);
            
            let motion_sum = _mm_sad_epu8(motion_bytes, _mm_setzero_si128());
            let motion_weight = _mm_extract_epi64(motion_sum, 0) as u32;
            
            if motion_weight > 0 {
                *weight += motion_weight;
                
                for i in 0..16.min(FRAME_WIDTH - x) {
                    let pixel_weight = if motion_weight > 0 { motion_weight / 16 } else { 0 };
                    *sum_x += (x + i) as u32 * pixel_weight;
                    *sum_y += y as u32 * pixel_weight;
                }
            }
        }
    }
}

fn process_frame_scalar(
    prev: &[u8],
    curr: &[u8],
    sum_x: &mut u32,
    sum_y: &mut u32,
    weight: &mut u32,
) {
    for y in 0..FRAME_HEIGHT {
        for x in 0..FRAME_WIDTH {
            let idx = y * FRAME_WIDTH + x;
            let diff = if curr[idx] > prev[idx] {
                curr[idx] - prev[idx]
            } else {
                prev[idx] - curr[idx]
            };
            
            if diff > 30 {
                *sum_x += x as u32 * diff as u32;
                *sum_y += y as u32 * diff as u32;
                *weight += diff as u32;
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn get_processor_info() -> *const c_char {
    let info = if is_x86_feature_detected!("avx2") {
        "AVX2 SIMD Processor"
    } else if is_x86_feature_detected!("sse2") {
        "SSE2 SIMD Processor"
    } else {
        "Scalar Processor"
    };
    
    info.as_ptr() as *const c_char
}
