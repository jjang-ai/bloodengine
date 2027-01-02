{
  description = "BloodEngine — Native hardware-first LLM & omnimodal inference engine written in Blood";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            cmake
            ninja
            clang_18
            git
            curl
            python3
          ] ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
            glslang
            spirv-tools
            vulkan-headers
            vulkan-loader
            vulkan-tools
          ];
          shellHook = ''
            export PATH="$HOME/.blood/bin:$PATH"
            echo "BloodEngine dev shell ready. Run: python3 scripts/contribute.py"
          '';
        };
      });
    };
}
