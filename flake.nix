{
  description = "roxlap — pure-Rust port of Ken Silverman's Voxlap voxel engine";

  inputs = {
    nixpkgs.url = "flake:nixpkgs";
    # R10.X.2: nightly Rust toolchain for wasm-bindgen-rayon. Needs
    # `-Z build-std` to rebuild std with `+atomics` enabled, plus
    # `rust-src` available as a component. rust-overlay is the
    # idiomatic Nix way to get a custom rustc.
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      forAllSystems = f:
        nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ]
          (system: f {
            pkgs = import nixpkgs {
              inherit system;
              overlays = [ rust-overlay.overlays.default ];
            };
          });
    in {
      devShells = forAllSystems ({ pkgs }:
        let
          # Runtime libs winit + softbuffer dlopen on Linux. Listed
          # both for X11 (most NixOS desktops today) and Wayland
          # (Sway, GNOME on Wayland, …) so the demo Just Works on
          # either backend. macOS uses CoreGraphics natively and
          # needs none of these.
          linuxRuntimeLibs = with pkgs; [
            libxkbcommon
            wayland
            # Top-level names since nixpkgs flattened the xorg.* set.
            libx11
            libxcursor
            libxi
            libxrandr
            libxcb
            # GPU.0: wgpu dlopens libvulkan.so.1 at runtime to reach
            # the Mesa/Nvidia ICDs. NixOS desktops carry the ICDs
            # themselves via hardware.graphics; the loader has to be
            # findable on LD_LIBRARY_PATH for non-NixOS-managed
            # binaries (i.e. ours).
            vulkan-loader
            # `roxlap-sdl-demo` links libSDL3 (the `sdl3` crate finds
            # it via pkg-config — see `buildInputs` below — and the
            # runtime loader needs it on LD_LIBRARY_PATH too).
            sdl3
            # AU.2: `roxlap-audio`'s optional `kira` feature uses cpal,
            # whose `alsa-sys` links libasound on Linux (pkg-config at
            # build via `buildInputs`, `libasound.so` at runtime here).
            # The Foundry example enables Kira by default. Standalone
            # roxlap-audio builds still opt into playback explicitly.
            alsa-lib
          ];

          # R10.X.2: pin a specific nightly via rust-toolchain.toml.
          # The toolchain bundles `rust-src` (required by
          # `-Z build-std`) and the wasm32-unknown-unknown target so
          # cargo can rebuild std with `+atomics` for wasm threads.
          # Plain rustup clones and CI use the same file, so one
          # source-of-truth controls them all.
          rustToolchain =
            pkgs.rust-bin.fromRustupToolchainFile
            ./rust-toolchain.toml;

          # QE — the workspace's declared MSRV (keep in lockstep with
          # `rust-version` in Cargo.toml AND the CI `msrv` job). The
          # nightly above must stay the shell's primary toolchain, so
          # 1.95 is exposed as a wrapper command instead of on PATH:
          # `msrv-check` = what CI's msrv job runs.
          msrvToolchain = pkgs.rust-bin.stable."1.95.0".minimal;
          msrvCheck = pkgs.writeShellScriptBin "msrv-check" ''
            export PATH="${msrvToolchain}/bin:$PATH"
            echo "msrv-check: $(rustc --version)"
            exec cargo check --workspace --all-targets "$@"
          '';
        in {
          # Cross-compile native games from Linux without adding the Windows
          # SDK or another target to the normal desktop and web toolchain.
          windows = pkgs.mkShell {
            packages = with pkgs; [
              (rustToolchain.override { targets = [ "x86_64-pc-windows-msvc" ]; })
              cargo-xwin
              clamav
              llvmPackages.clang-unwrapped
              lld
              llvmPackages.llvm
              jq
              zip
              unzip
            ];
            CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = "-C target-feature=+crt-static";
            # wgpu discovers DXC beside the executable. This release needs
            # only system DLLs, whereas v1.9.2607 imports the VC++ runtime.
            ROXLAP_DXC_ARCHIVE = pkgs.fetchurl {
              url = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2602.24/dxc_2026_05_27.zip";
              hash = "sha256-z2WKrPBw0wReMbjx+KaWwpRfN8EJUBlIHvfFEzaNs7Q=";
            };
          };

          default = pkgs.mkShell {
            packages = with pkgs; [
              # R10.X.2: nightly Rust toolchain replaces the previous
              # stable `rustc + cargo + rustfmt + clippy +
              # rust-analyzer` set. The fenix/rust-overlay-built
              # bundle includes all of those plus rust-src and the
              # wasm32-unknown-unknown target.
              rustToolchain
              pkg-config
              # Foundry F10 uses the same library set as the game.
              ffmpeg-headless
              # R10.0: wasm32-unknown-unknown needs an LLD-class
              # linker; nixpkgs's `rustc` doesn't bundle `rust-lld`,
              # so we provide the system one. Cargo finds it via
              # `lld` on PATH (rustc's wasm target spec invokes the
              # bare name).
              lld
              # R10.1: `wasm-bindgen-test` runs the test wasm under
              # Node (V8). `wasm-bindgen-cli` produces the JS shim
              # (its `wasm-bindgen-test-runner` is the cargo runner);
              # Node executes the shim.
              wasm-bindgen-cli_0_2_130
              nodejs
              # R10.2: `trunk` is the dev-server / bundler for the
              # `roxlap-web` + `roxlap-cave-web` crates.
              trunk
              # Image inspection — imagemagick converts PPM frame dumps
              # to PNG for eyeballing renderer output and pixel diffing.
              imagemagick
              # BK.0: the user-facing engine book lives in `docs/book/`
              # (mdBook). `mdbook serve docs/book` for live preview;
              # broken include-anchors are caught by
              # `docs/book/check-anchors.sh` (CI runs it — mdbook alone
              # exits 0 on broken includes).
              mdbook
              # QE.6 leftover: fuzz the `&[u8] → Result` parsers.
              # Harnesses live in `crates/roxlap-formats/fuzz`
              # (workspace-excluded); run e.g.
              # `cargo fuzz run vox --fuzz-dir crates/roxlap-formats/fuzz`.
              # Needs the nightly toolchain the shell already ships.
              cargo-fuzz
              # QE — `msrv-check`: the CI msrv job locally (cargo check
              # --workspace --all-targets on the pinned 1.95).
              msrvCheck
            ] ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux linuxRuntimeLibs;

            # `sdl3` (roxlap-sdl-demo) links libSDL3 at build time via
            # pkg-config; mkShell exposes `buildInputs` on
            # PKG_CONFIG_PATH so `sdl3.pc` is discoverable. macOS uses
            # the Homebrew copy on the default path.
            buildInputs =
              pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.sdl3 pkgs.alsa-lib ];

            # winit + softbuffer link these via dlopen at runtime;
            # nix mkShell only sets PATH / PKG_CONFIG_PATH, so we add
            # the lib search path explicitly. macOS skips this — the
            # Cocoa / Metal frameworks are always on the dyld path.
            shellHook = pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath linuxRuntimeLibs}:''${LD_LIBRARY_PATH:-}"
            '';
          };
        });
    };
}
