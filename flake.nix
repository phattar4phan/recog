{
  description = "ViT fine-tuning";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { nixpkgs, ... }:
  let 
    system = "x86_64-linux";
    pkgs = nixpkgs.legacyPackages.${system};
    libraries = pkgs.lib.makeLibraryPath [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
    ];
  in {
    devShells.${system}.default = pkgs.mkShell {
      packages = [ pkgs.python312 pkgs.uv ];
      UV_PYTHON = "${pkgs.python312}/bin/python3.12";
      UV_PYTHON_DOWNLOADS = "never";
      TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";

      shellHook = ''
        export LD_LIBRARY_PATH="${libraries}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        if [ ! -d "env" ]; then
          uv venv env
        fi

        source env/bin/activate
        export UV_PROJECT_ENVIRONMENT=env
        fish

      '';
    };
  };
}