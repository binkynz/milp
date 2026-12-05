// The chunked roots' lines, pinned: a line per root of the drawn programs at 15 × 25 and 50 × 100
// (small), 100 × 200 and 250 × 500 (medium), and 500 × 1,000 (largest), each its single call's
// pivots, the chunked side's pivots and chunks, and the perturbation raises and cycles it took.
pub const SMALL: &str = "\
few-15x25-s1-A: pivots 48, chunked 48 in 4 chunks, raises 0, cycles 0
few-15x25-s1-B: pivots 28, chunked 28 in 2 chunks, raises 0, cycles 0
many-15x25-s1-A: pivots 115, chunked 115 in 8 chunks, raises 0, cycles 0
many-15x25-s1-B: pivots 27, chunked 27 in 2 chunks, raises 0, cycles 0
spread-15x25-s1-A: pivots 89, chunked 89 in 6 chunks, raises 0, cycles 0
spread-15x25-s1-B: pivots 26, chunked 26 in 2 chunks, raises 0, cycles 0
few-15x25-s2-A: pivots 61, chunked 61 in 4 chunks, raises 0, cycles 0
few-15x25-s2-B: pivots 27, chunked 27 in 2 chunks, raises 0, cycles 0
many-15x25-s2-A: pivots 148, chunked 148 in 10 chunks, raises 0, cycles 0
many-15x25-s2-B: pivots 27, chunked 27 in 2 chunks, raises 0, cycles 0
spread-15x25-s2-A: pivots 122, chunked 122 in 8 chunks, raises 0, cycles 0
spread-15x25-s2-B: pivots 24, chunked 24 in 2 chunks, raises 0, cycles 0
few-15x25-s3-A: pivots 45, chunked 45 in 3 chunks, raises 0, cycles 0
few-15x25-s3-B: pivots 30, chunked 30 in 2 chunks, raises 0, cycles 0
many-15x25-s3-A: pivots 133, chunked 133 in 9 chunks, raises 0, cycles 0
many-15x25-s3-B: pivots 29, chunked 29 in 3 chunks, raises 0, cycles 0
spread-15x25-s3-A: pivots 124, chunked 124 in 9 chunks, raises 0, cycles 0
spread-15x25-s3-B: pivots 26, chunked 26 in 2 chunks, raises 0, cycles 0
few-50x100-s1-A: pivots 186, chunked 186 in 13 chunks, raises 0, cycles 0
few-50x100-s1-B: pivots 95, chunked 95 in 7 chunks, raises 0, cycles 0
many-50x100-s1-A: pivots 555, chunked 555 in 38 chunks, raises 0, cycles 0
many-50x100-s1-B: pivots 97, chunked 97 in 7 chunks, raises 0, cycles 0
spread-50x100-s1-A: pivots 421, chunked 421 in 29 chunks, raises 0, cycles 0
spread-50x100-s1-B: pivots 82, chunked 82 in 6 chunks, raises 0, cycles 0
few-50x100-s2-A: pivots 173, chunked 173 in 12 chunks, raises 0, cycles 0
few-50x100-s2-B: pivots 89, chunked 89 in 6 chunks, raises 0, cycles 0
many-50x100-s2-A: pivots 595, chunked 595 in 40 chunks, raises 0, cycles 0
many-50x100-s2-B: pivots 95, chunked 95 in 7 chunks, raises 0, cycles 0
spread-50x100-s2-A: pivots 462, chunked 462 in 31 chunks, raises 0, cycles 0
spread-50x100-s2-B: pivots 86, chunked 86 in 6 chunks, raises 0, cycles 0
few-50x100-s3-A: pivots 184, chunked 184 in 13 chunks, raises 0, cycles 0
few-50x100-s3-B: pivots 95, chunked 95 in 7 chunks, raises 0, cycles 0
many-50x100-s3-A: pivots 504, chunked 504 in 34 chunks, raises 0, cycles 0
many-50x100-s3-B: pivots 101, chunked 101 in 8 chunks, raises 0, cycles 0
spread-50x100-s3-A: pivots 490, chunked 490 in 33 chunks, raises 0, cycles 0
spread-50x100-s3-B: pivots 89, chunked 89 in 7 chunks, raises 0, cycles 0
";

pub const MEDIUM: &str = "\
few-100x200-s1-A: pivots 356, chunked 356 in 24 chunks, raises 0, cycles 0
few-100x200-s1-B: pivots 183, chunked 183 in 13 chunks, raises 0, cycles 0
many-100x200-s1-A: pivots 1122, chunked 1122 in 79 chunks, raises 0, cycles 0
many-100x200-s1-B: pivots 190, chunked 190 in 14 chunks, raises 0, cycles 0
spread-100x200-s1-A: pivots 867, chunked 867 in 61 chunks, raises 0, cycles 0
spread-100x200-s1-B: pivots 168, chunked 168 in 13 chunks, raises 0, cycles 0
few-100x200-s2-A: pivots 377, chunked 377 in 25 chunks, raises 0, cycles 0
few-100x200-s2-B: pivots 193, chunked 193 in 13 chunks, raises 0, cycles 0
many-100x200-s2-A: pivots 1232, chunked 1232 in 87 chunks, raises 0, cycles 0
many-100x200-s2-B: pivots 192, chunked 192 in 14 chunks, raises 0, cycles 0
spread-100x200-s2-A: pivots 913, chunked 913 in 65 chunks, raises 0, cycles 0
spread-100x200-s2-B: pivots 165, chunked 165 in 12 chunks, raises 0, cycles 0
few-100x200-s3-A: pivots 358, chunked 358 in 24 chunks, raises 0, cycles 0
few-100x200-s3-B: pivots 183, chunked 183 in 13 chunks, raises 0, cycles 0
many-100x200-s3-A: pivots 978, chunked 978 in 69 chunks, raises 0, cycles 0
many-100x200-s3-B: pivots 191, chunked 191 in 14 chunks, raises 0, cycles 0
spread-100x200-s3-A: pivots 936, chunked 936 in 67 chunks, raises 0, cycles 0
spread-100x200-s3-B: pivots 166, chunked 166 in 13 chunks, raises 0, cycles 0
few-250x500-s1-A: pivots 965, chunked 965 in 69 chunks, raises 0, cycles 0
few-250x500-s1-B: pivots 463, chunked 463 in 33 chunks, raises 0, cycles 0
many-250x500-s1-A: pivots 3408, chunked 3408 in 240 chunks, raises 0, cycles 0
many-250x500-s1-B: pivots 475, chunked 475 in 34 chunks, raises 0, cycles 0
spread-250x500-s1-A: pivots 2792, chunked 2792 in 196 chunks, raises 0, cycles 0
spread-250x500-s1-B: pivots 416, chunked 416 in 31 chunks, raises 0, cycles 0
few-250x500-s2-A: pivots 931, chunked 931 in 66 chunks, raises 0, cycles 0
few-250x500-s2-B: pivots 469, chunked 469 in 34 chunks, raises 0, cycles 0
many-250x500-s2-A: pivots 3498, chunked 3498 in 246 chunks, raises 0, cycles 0
many-250x500-s2-B: pivots 477, chunked 477 in 34 chunks, raises 0, cycles 0
spread-250x500-s2-A: pivots 3150, chunked 3150 in 222 chunks, raises 0, cycles 0
spread-250x500-s2-B: pivots 427, chunked 427 in 31 chunks, raises 0, cycles 0
few-250x500-s3-A: pivots 895, chunked 895 in 63 chunks, raises 0, cycles 0
few-250x500-s3-B: pivots 472, chunked 472 in 34 chunks, raises 0, cycles 0
many-250x500-s3-A: pivots 3868, chunked 3868 in 272 chunks, raises 0, cycles 0
many-250x500-s3-B: pivots 477, chunked 477 in 34 chunks, raises 0, cycles 0
spread-250x500-s3-A: pivots 3049, chunked 3049 in 215 chunks, raises 0, cycles 0
spread-250x500-s3-B: pivots 408, chunked 408 in 30 chunks, raises 0, cycles 0
";

// The 500 × 1,000 roots' single-call pivots, measured once in release beside their chunked
// side, under the CPU cap.
pub const LARGEST: [(&str, u64); 18] = [
    ("few-500x1000-s1-A", 1_829),
    ("few-500x1000-s1-B", 937),
    ("many-500x1000-s1-A", 9_551),
    ("many-500x1000-s1-B", 943),
    ("spread-500x1000-s1-A", 6_195),
    ("spread-500x1000-s1-B", 826),
    ("few-500x1000-s2-A", 1_798),
    ("few-500x1000-s2-B", 934),
    ("many-500x1000-s2-A", 8_721),
    ("many-500x1000-s2-B", 934),
    ("spread-500x1000-s2-A", 6_175),
    ("spread-500x1000-s2-B", 846),
    ("few-500x1000-s3-A", 1_833),
    ("few-500x1000-s3-B", 939),
    ("many-500x1000-s3-A", 9_294),
    ("many-500x1000-s3-B", 939),
    ("spread-500x1000-s3-A", 6_786),
    ("spread-500x1000-s3-B", 838),
];

pub const LARGEST_LINES: &str = "\
few-500x1000-s1-A: pivots 1829, chunked 1829 in 129 chunks, raises 0, cycles 0
few-500x1000-s1-B: pivots 937, chunked 937 in 67 chunks, raises 0, cycles 0
many-500x1000-s1-A: pivots 9551, chunked 9551 in 670 chunks, raises 0, cycles 0
many-500x1000-s1-B: pivots 943, chunked 943 in 67 chunks, raises 0, cycles 0
spread-500x1000-s1-A: pivots 6195, chunked 6195 in 434 chunks, raises 0, cycles 0
spread-500x1000-s1-B: pivots 826, chunked 826 in 59 chunks, raises 0, cycles 0
few-500x1000-s2-A: pivots 1798, chunked 1798 in 127 chunks, raises 0, cycles 0
few-500x1000-s2-B: pivots 934, chunked 934 in 67 chunks, raises 0, cycles 0
many-500x1000-s2-A: pivots 8721, chunked 8721 in 612 chunks, raises 0, cycles 0
many-500x1000-s2-B: pivots 934, chunked 934 in 67 chunks, raises 0, cycles 0
spread-500x1000-s2-A: pivots 6175, chunked 6175 in 433 chunks, raises 0, cycles 0
spread-500x1000-s2-B: pivots 846, chunked 846 in 60 chunks, raises 0, cycles 0
few-500x1000-s3-A: pivots 1833, chunked 1833 in 130 chunks, raises 0, cycles 0
few-500x1000-s3-B: pivots 939, chunked 939 in 67 chunks, raises 0, cycles 0
many-500x1000-s3-A: pivots 9294, chunked 9294 in 651 chunks, raises 0, cycles 0
many-500x1000-s3-B: pivots 939, chunked 939 in 67 chunks, raises 0, cycles 0
spread-500x1000-s3-A: pivots 6786, chunked 6786 in 476 chunks, raises 0, cycles 0
spread-500x1000-s3-B: pivots 838, chunked 838 in 60 chunks, raises 0, cycles 0
";
