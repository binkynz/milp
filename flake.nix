{
  description = "Pure safe Rust exact LP/MILP solver workspace";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ (import rust-overlay) ];
        };

        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [
            "rustfmt"
            "clippy"
            "rust-src"
            "rust-analyzer"
          ];
          targets = [ "wasm32-unknown-unknown" ];
        };

        devPackages = with pkgs; [
          rustToolchain
          cargo-nextest
          cargo-deny
          cargo-fuzz
          cargo-modules
          cargo-semver-checks
          cargo-hack
          cargo-machete
          cargo-public-api
          taplo
          typos
          wasm-pack
          hyperfine
          just
          ripgrep
          jq
        ];
      in {
        devShells.default = pkgs.mkShell {
          packages = devPackages;
          shellHook = ''
            if command -v rustup >/dev/null 2>&1; then
              export PATH="$HOME/.cargo/bin:$(dirname "$(command -v rustup)"):$PATH"
            fi
          '';
        };

        checks = {
          workspace = pkgs.runCommand "milp-checks" {
            src = self;
            nativeBuildInputs = devPackages;
          } ''
            cp -r "$src" work
            chmod -R u+w work
            cd work
            just check-clean-room
            just check-hygiene
            just fmt-check
            touch "$out"
          '';
        };
      });
}
