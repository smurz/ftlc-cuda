# FTLC CUDA 0.8.0 for Linux x86-64 and WSL

Run these commands in the extracted directory. The package contains the
native compiler and examples. Download the FTLC frontend separately.

```bash
set -e
mkdir -p artifacts
export FTLC="$PWD/artifacts/ftlc"
curl -fL https://github.com/rysana-os/ftlc/releases/download/0.4.26/ftlc-x64-linux -o "$FTLC"
echo '35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c  artifacts/ftlc' | sha256sum -c -
chmod +x "$FTLC"
export PATH="$PWD/bin:$PATH"
ftlc-cuda --version
ftlc-cuda examples/elementwise.cu -arch=sm_89 --ptx -o artifacts/elementwise.ptx
```

Stop if checksum verification fails. PTX generation works without a GPU,
Python or a CUDA Toolkit. Keep `FTLC` set in future shells, or put the
verified `ftlc` on `PATH`. The compiler needs Linux algorithm sockets or
`/usr/bin/openssl` to check the frontend.

To assemble a CUBIN, install NVIDIA `ptxas` and put it on `PATH` or set
`PTXAS` to its absolute path. Choose the target for your GPU.

```bash
ftlc-cuda examples/softmax.cu --cooperative -arch=sm_89 -o artifacts/softmax.cubin
```

The compiler supports a subset of device CUDA C++. The host program
loads the module and launches its kernels. Review the cooperative
scheduling contract before using it with your own data.

[CLI guide](https://github.com/smurz/ftlc-cuda/blob/v0.8.0/docs/cli.md) ·
[Benchmarks](https://github.com/smurz/ftlc-cuda/blob/v0.8.0/docs/optimization-08.md) ·
[Source](https://github.com/smurz/ftlc-cuda/tree/v0.8.0) · [License](https://github.com/smurz/ftlc-cuda/blob/v0.8.0/LICENSE)
