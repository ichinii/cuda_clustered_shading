{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:
pkgs.mkShell.override { stdenv = pkgs.cudaPackages.backendStdenv; } {
  nativeBuildInputs = [ pkgs.cudaPackages.cuda_nvcc ];

  buildInputs = with pkgs; [
    cudaPackages.cuda_cudart
    libGL libGLU glew glfw glm
  ];

  shellHook = ''
    export LD_LIBRARY_PATH=/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath (with pkgs; [
      libGL glfw glew libx11 libxrandr libxi libxcursor libxinerama
    ])}:$LD_LIBRARY_PATH
  '';
}
