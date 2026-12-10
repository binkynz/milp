#![no_main]

use libfuzzer_sys::fuzz_target;

use milp_fuzz::harness;

fn byte_at(data: &[u8], idx: usize, fallback: u8) -> u8 {
    data.get(idx).copied().unwrap_or(fallback)
}

fn push_i64(out: &mut Vec<u8>, value: i64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_col(out: &mut Vec<u8>, is_integer: bool, lo: i64, hi: i64) {
    out.push(u8::from(is_integer));
    push_i64(out, lo);
    push_i64(out, hi);
}

fn push_at_most_row(out: &mut Vec<u8>, coeffs: &[i64], rhs: i64) {
    for &c in coeffs {
        push_i64(out, c);
    }
    out.push(0); // Range::AtMost tag in FuzzMilp::arbitrary
    push_i64(out, rhs);
}

fn encode_outflow_vub_case(data: &[u8]) -> Vec<u8> {
    let six_col = (byte_at(data, 0, 1) & 1) == 1;
    let lo_out = i64::from(byte_at(data, 1, 2) % 4) - 2; // [-2, 1]
    let gap = i64::from(byte_at(data, 2, 3) % 5) + 1; // [1, 5], guarantees lo_out < eff_u0
    let u0_out = lo_out + gap;
    let cap_out = i64::from(byte_at(data, 3, 6) % 9) + 3; // [3, 11]
    let cap_in1 = i64::from(byte_at(data, 4, 7) % 8) + 5; // [5, 12]
    let cap_in2 = i64::from(byte_at(data, 5, 7) % 8) + 5; // [5, 12]
    let rhs_flow = i64::from(byte_at(data, 6, 3) % 6) + 2; // [2, 7]
    let x0_int = (byte_at(data, 7, 0) & 1) == 1 && (gap + cap_out) <= 7;

    let mut out = Vec::with_capacity(512);
    out.push(0); // Minimize
    push_i64(&mut out, 0); // offset

    if !six_col {
        // 4 cols: [y0, y1, x0, x1]; 3 rows; 1 objective.
        out.push(3); // ncols - 1
        out.push(2); // nrows - 1
        out.push(0); // nobjs - 1

        push_col(&mut out, true, 0, 1);
        push_col(&mut out, true, 0, 1);
        push_col(&mut out, x0_int, lo_out, u0_out + cap_out);
        push_col(&mut out, false, 0, cap_in1);

        push_at_most_row(&mut out, &[-cap_out, 0, 1, 0], u0_out);
        push_at_most_row(&mut out, &[0, -cap_in1, 0, 1], 0);
        push_at_most_row(&mut out, &[0, 0, -1, 1], rhs_flow);

        let c_x0 = i64::from(byte_at(data, 8, 5) % 9) + 1;
        let c_y1 = i64::from(byte_at(data, 9, 12) % 16) + 6;
        for &c in &[c_x0, c_y1, c_x0, -10] {
            push_i64(&mut out, c);
        }
    } else {
        // 6 cols: [y0, y1, y2, x0, x1, x2]; 4 rows; 1 objective.
        out.push(5); // ncols - 1
        out.push(3); // nrows - 1
        out.push(0); // nobjs - 1

        push_col(&mut out, true, 0, 1);
        push_col(&mut out, true, 0, 1);
        push_col(&mut out, true, 0, 1);
        push_col(&mut out, x0_int, lo_out, u0_out + cap_out);
        push_col(&mut out, false, 0, cap_in1);
        push_col(&mut out, false, 0, cap_in2);

        push_at_most_row(&mut out, &[-cap_out, 0, 0, 1, 0, 0], u0_out);
        push_at_most_row(&mut out, &[0, -cap_in1, 0, 0, 1, 0], 0);
        push_at_most_row(&mut out, &[0, 0, -cap_in2, 0, 0, 1], 0);
        push_at_most_row(&mut out, &[0, 0, 0, -1, 1, 1], rhs_flow);

        let c_x0 = i64::from(byte_at(data, 8, 4) % 9) + 1;
        let c_y1 = i64::from(byte_at(data, 9, 12) % 16) + 6;
        let c_y2 = i64::from(byte_at(data, 10, 12) % 16) + 6;
        for &c in &[-1, c_y1, c_y2, c_x0, -8, -8] {
            push_i64(&mut out, c);
        }
    }

    out
}

fuzz_target!(|data: &[u8]| {
    if let Err(err) = harness::check_cut_validity(data) {
        panic!("{err}");
    }
    let outflow_case = encode_outflow_vub_case(data);
    if let Err(err) = harness::check_cut_validity(&outflow_case) {
        panic!("{err}");
    }
});
