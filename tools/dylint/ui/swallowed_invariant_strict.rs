// compile-flags: --crate-name milp_core
#![allow(dead_code, foreign_free_fn)]

mod invariant {
    #[derive(Debug)]
    pub struct Error;
}

use self::invariant::Error as InvariantError;

fn bad_if_let_ok(res: Result<u32, InvariantError>) -> u32 {
    if let Ok(val) = res { val } else { 0 }
}

fn bad_let_chain_ok(flag: bool, res: Result<u32, InvariantError>) -> u32 {
    if flag && let Ok(val) = res { val } else { 0 }
}

fn bad_ok_unwrap_or(res: Result<u32, InvariantError>) -> u32 {
    res.ok().unwrap_or(0)
}

fn ok_match(res: Result<u32, InvariantError>) -> u32 {
    match res {
        Ok(val) => val,
        Err(err) => panic!("{err:?}"),
    }
}

fn main() {}
