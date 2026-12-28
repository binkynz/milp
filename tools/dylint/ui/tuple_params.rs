#![allow(dead_code, foreign_free_fn)]

fn ok_one_ref((first, second): (&mut u32, u32)) {
    *first += second;
}

fn ok_one_ref_ident(pair: (&mut u32, u32)) {
    *pair.0 += pair.1;
}

fn ok_separate(first: &mut u32, second: &mut u32) {
    *first += *second;
}

fn ok_no_refs((first, second): (u32, u32)) -> u32 {
    first + second
}

fn ok_closure_iter(items: &[(u32, u32)]) -> u32 {
    items.iter().map(|(first, second)| *first + *second).sum()
}

fn ok_closure_refs(left: &[u32], right: &[u32]) -> u32 {
    let add = |pair: (&u32, &u32)| *pair.0 + *pair.1;
    left.iter().zip(right).map(add).sum()
}

fn bad_two_mut((first, second): (&mut u32, &mut u32)) {
    *first += *second;
}

fn bad_two_shared((first, second): (&u32, &u32)) -> u32 {
    *first + *second
}

fn bad_mixed_tuple((first, mid, last): (&mut u32, u32, &u32)) {
    *first += mid + *last;
}

fn bad_ident(pair: (&mut u32, &mut u32)) {
    *pair.0 += *pair.1;
}

fn bad_wildcard(_: (&u32, &u32)) {}

struct Holder;

impl Holder {
    fn bad_method(&self, (first, second): (&mut u32, &u32)) {
        *first += *second;
    }

    fn bad_method_ident(&self, pair: (&mut u32, &u32)) {
        *pair.0 += *pair.1;
    }
}

macro_rules! packed_fn {
    ($name:ident) => {
        fn $name(pair: (&mut u32, &mut u32)) {
            *pair.0 += *pair.1;
        }
    };
}

packed_fn!(from_macro);

fn main() {}
