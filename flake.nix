{
  description = "milp: exact, deterministic LP and MILP solver in pure safe Rust";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    crane.url = "github:ipetkov/crane";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, crane, rust-overlay }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      rustVersion = "1.97.1";
      crateVersion = "0.1.0-dev";

      forAll = f: nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ rust-overlay.overlays.default ];
          };
          toolchain = pkgs.rust-bin.stable.${rustVersion}.default.override {
            extensions = [ "rustfmt" "clippy" "rust-src" "rust-analyzer" ];
          };
          craneLib = (crane.mkLib pkgs).overrideToolchain (_: toolchain);

          nonCargoFilter = path: _type:
            (builtins.match ".*\\.(md|snap|stderr|tsv|vipr|txt|toml|json|bin)$" path != null)
            || (builtins.match ".*/specs/.*\\.(tla|cfg)$" path != null)
            || (builtins.match ".*/justfile$" path != null)
            || (builtins.match ".*/LICENSE-(MIT|APACHE)$" path != null)
            || (builtins.match ".*/proptest-regressions(/.*)?$" path != null)
            || (builtins.match ".*/fuzz/corpus(/.*)?$" path != null);
          src = pkgs.lib.cleanSourceWith {
            src = ./.;
            filter = path: type:
              (nonCargoFilter path type) || (craneLib.filterCargoSources path type);
            name = "source";
          };

          commonArgs = {
            inherit src;
            strictDeps = true;
            pname = "milp";
            version = crateVersion;
          };

          cargoArtifacts = craneLib.buildDepsOnly (commonArgs // {
            cargoExtraArgs = "--workspace --all-features";
          });

          milpCli = craneLib.buildPackage (commonArgs // {
            inherit cargoArtifacts;
            pname = "milp-cli";
            cargoExtraArgs = "-p milp-cli --bin milp";
            doCheck = false;
          });

          milpBench = craneLib.buildPackage (commonArgs // {
            inherit cargoArtifacts;
            pname = "milp-bench";
            cargoExtraArgs = "-p milp-bench --bin milp-bench";
            doCheck = false;
          });
        in
        f { inherit pkgs toolchain craneLib src commonArgs cargoArtifacts milpCli milpBench; });
    in
    {
      packages = forAll ({ milpCli, milpBench, ... }: {
        default = milpCli;
        milp = milpCli;
        milp-bench = milpBench;
      });

      checks = forAll ({ pkgs, craneLib, src, commonArgs, cargoArtifacts, ... }: {
        fmt = craneLib.cargoFmt {
          inherit src;
          pname = "milp";
          version = crateVersion;
        };

        clippy = craneLib.cargoClippy (commonArgs // {
          inherit cargoArtifacts;
          cargoClippyExtraArgs = "--workspace --all-targets --all-features -- -D warnings";
        });

        deny = craneLib.cargoDeny {
          inherit src;
          pname = "milp";
          version = crateVersion;
          cargoDenyChecks = "licenses bans sources";
          cargoDenyExtraArgs = "--offline";
        };

        doc = craneLib.cargoDoc (commonArgs // {
          inherit cargoArtifacts;
          cargoDocExtraArgs = "--workspace --no-deps --all-features --document-private-items";
          env.RUSTDOCFLAGS = "-D warnings";
        });

        nextest = craneLib.cargoNextest (commonArgs // {
          inherit cargoArtifacts;
          CARGO_PROFILE = "ci";
          cargoNextestExtraArgs = "--profile ci --workspace --all-features";
        });

        nextest-defaults = craneLib.mkCargoDerivation (commonArgs // {
          inherit cargoArtifacts;
          pname = "milp-nextest-defaults";
          doInstallCargoArtifacts = false;
          nativeBuildInputs = [ pkgs.cargo-nextest ];
          buildPhaseCargoCommand = ''
            for crate in milp-exact milp-core milp-format milp-simplex milp-lp milp-model milp-presolve milp-cuts milp-sym milp-heur milp-cert milp-search milp; do
              cargo nextest run --profile ci --cargo-profile ci -p "$crate" --locked
            done
          '';
        });

        boundaries = craneLib.mkCargoDerivation (commonArgs // {
          inherit cargoArtifacts;
          pname = "milp-boundaries";
          doInstallCargoArtifacts = false;
          nativeBuildInputs = [ pkgs.jq pkgs.just ];
          buildPhaseCargoCommand = "just check-boundaries";
        });
      });

      devShells = forAll ({ pkgs, toolchain, ... }: {
        default = pkgs.mkShell {
          packages = [
            toolchain
            pkgs.cargo-nextest
            pkgs.cargo-deny
            pkgs.cargo-fuzz
            pkgs.hyperfine
            pkgs.just
            pkgs.ripgrep
            pkgs.curl
            pkgs.jq
            pkgs.tlaplus
          ];
        };
      });
    };
}
