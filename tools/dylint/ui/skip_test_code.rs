// compile-flags: --test
#![allow(dead_code)]

#[cfg(test)]
struct TestOnlyMixed {
    pub alpha: u32,
    beta: u32,
}

#[cfg(test)]
mod tests {
    #[derive(Debug)]
    struct InvariantError;

    struct ModMixed {
        pub alpha: u32,
        beta: u32,
    }

    struct ModMutBag<'a> {
        a: &'a mut i32,
        b: &'a mut i32,
        c: &'a mut i32,
        d: &'a mut i32,
    }

    fn tuple_refs(pair: (&u32, &u32)) -> u32 {
        *pair.0 + *pair.1
    }

    fn swallowed(res: Result<u32, InvariantError>) -> Option<u32> {
        let _ = Err::<u32, InvariantError>(InvariantError);
        res.ok()
    }

    #[test]
    fn smoke() {
        let _ = ModMixed { alpha: 1, beta: 2 };
        let (mut a, mut b, mut c, mut d) = (1, 2, 3, 4);
        let _ = ModMutBag {
            a: &mut a,
            b: &mut b,
            c: &mut c,
            d: &mut d,
        };
    }
}
