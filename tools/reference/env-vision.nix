# CPU-only Python for the vision goldens and the tiny vision capture of this
# extension (test tooling; nothing here is shipped). The Muse-Glimmer image
# processor in transformers 5.17.0 is a torchvision backend, so the plain
# reference environment (torch, transformers) cannot import it; this adds
# torchvision and Pillow from the same nixpkgs revision Gufo v0.41.0 locks.
#   nix build --impure --expr 'import ./tools/reference/env-vision.nix' -o <dir>/python
let
  nixpkgs = builtins.getFlake "github:NixOS/nixpkgs/3ec636362e1816bc2f0888fa0fa2c69f1bc9e504";
  pkgs = nixpkgs.legacyPackages.x86_64-linux;
in
pkgs.python313.withPackages (ps: [
  ps.torch
  ps.torchvision
  ps.pillow
  ps.transformers
  ps.safetensors
  ps.numpy
])
