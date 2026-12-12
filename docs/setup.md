

## Getting started 

General Requirements:

- Python 3.10
- torch 2.0.1
- CUDA 11.8 (shipped with the PyTorch conda package; no CUDA toolkit or `nvcc` needed)
- pytorch3d 0.7.5
- pytorch-lightning 2.0.0
- aitviewer 1.8.0

Install the environment:

```bash
ENV_NAME=arctic_env
conda create -n $ENV_NAME python=3.10
conda activate $ENV_NAME
```

Install PyTorch:

```bash
conda install pytorch::pytorch=2.0.1 torchvision=0.15.2 pytorch-cuda=11.8 mkl=2023.1 numpy=1.22.3 -c pytorch -c nvidia
```

Install PyTorch3D:

```bash
# pytorch3d 0.7.5
conda install -c fvcore -c iopath -c conda-forge fvcore iopath
conda install pytorch3d=0.7.5 -c pytorch3d
```

Install packages:

```bash
pip install --no-build-isolation chumpy==0.70 scipy==1.7.3
pip install -r requirements.txt
```

Notes:
- PyTorch 2.0.1 with CUDA 11.8 is the oldest PyTorch with native kernels for Hopper GPUs (H100/H200, sm_90), and the pytorch3d 0.7.5 package above is prebuilt for it, so nothing is compiled and no system CUDA toolkit is needed (only an NVIDIA driver that supports CUDA 11.8 or newer). The previous PyTorch 1.13 + CUDA 11.6 setup has no sm_90 kernels.
- `pytorch::` picks the official build from the `pytorch` channel, which the pytorch3d package is built against; otherwise conda may pick the Anaconda rebuild from `defaults`. `mkl=2023.1` avoids `undefined symbol: iJIT_NotifyEvent` (MKL 2024.1 or newer breaks PyTorch builds older than 2.3), and `numpy=1.22.3` keeps NumPy below 1.23.
- PyTorch must be installed before `requirements.txt`, or pip pulls the latest torch from PyPI as a dependency of smplx, aitviewer and pytorch_lightning.
- chumpy 0.70's `setup.py` imports pip, so it fails to build in pip's isolated build environment. `scipy==1.7.3` (aitviewer needs `scipy<1.8`) stops pip from upgrading NumPy to 2.x while installing chumpy.
- `requirements.txt` pins `setuptools<82` because setuptools 82 removed `pkg_resources`, which pytorch_lightning 2.0.0 imports.

Install this version of numpy to avoid conflicts:

```bash
pip install numpy==1.22.4
```

Modify `smplx` package to return 21 joints for instead of 16:

```bash
vim /home/<user_name>/anaconda3/envs/<env_name>/lib/<python_version>/site-packages/smplx/body_models.py

# uncomment L1681
joints = self.vertex_joint_selector(vertices, joints)
```

If you are unsure about where `body_models.py` is, run these on a terminal:

```bash
python
>>> import smplx
>>> print(smplx.__file__)
```

