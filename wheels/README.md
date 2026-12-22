# flash-attn wheels

建置 image 時，Dockerfile 依序尋找 flash-attn wheel：

1. 本目錄（平放，不分子目錄）
2. GitHub Release `flash-attn-wheels-${TORCH_CUDA_VARIANT}`
3. 都沒有就**讓建置失敗**。要在本機編譯（約一小時、很吃記憶體）才加
   `--build-arg FLASH_ATTN_BUILD_FROM_SOURCE=true`

第 3 點以前是自動改成編譯：映像升到 Python 3.11 後 Release 只有 cp310，
2026-12-22 在 GB10 上因此把可用記憶體壓到 7 GiB。升 Python 或 torch 時，
要先把對應的 wheel 放上 Release。

比對的是含版本與架構的**完整檔名**，例如
`flash_attn-2.8.3-cp311-cp311-linux_aarch64.whl`。cu128 與 cu130 的產物檔名
規則相同但 ABI 不相容，靠 `FLASH_ATTN_VERSION` 區分（cu128→2.6.3、
cu130→2.8.3），因此本目錄放錯 variant 的 wheel 不會被誤裝。

Release 上有對應檔案時 build 會自動下載，不需要在本目錄放東西。
映像用 Python 3.11，cu130 目前的狀況：

| 平台 | cp311 | 說明 |
|---|---|---|
| `linux_aarch64`（GB10） | 有 | 只含 sm_120，torch 2.13.0 |
| `linux_x86_64`（A4000） | **沒有** | 只有舊的 cp310。x86 第一次建置要用下面「產生新的 wheel」的指令編一顆（要加 `FLASH_ATTN_BUILD_FROM_SOURCE=true`），上傳後就能直接下載 |

## 產生新的 wheel

換 CUDA、Python、torch 版本或新增 CPU 架構時才需要。先確認機器有足夠的可用記憶體：

```bash
docker buildx build --target flash-wheel \
  --build-arg FLASH_ATTN_BUILD_FROM_SOURCE=true \
  --build-arg CUDA_BASE_IMAGE=nvidia/cuda:13.0.3-cudnn-devel-ubuntu22.04 \
  --build-arg TORCH_CUDA_VARIANT=cu130 \
  --build-arg FLASH_ATTN_VERSION=2.8.3 \
  --build-arg TORCH_ARCH_LIST="8.6;9.0;12.0" \
  --build-arg TORCH_VERSION=2.13.0 \
  -o type=local,dest=wheels-out .
```

`TORCH_VERSION` 決定 wheel 綁定的 ABI，務必與部署時安裝的 torch 一致 ——
兩者不符會在 `import flash_attn` 當場失敗。各棧的完整組合與存放位置：

| CUDA variant | flash-attn | torch | torchaudio | Release tag |
|---|---|---|---|---|
| cu130（現行） | 2.8.3 | 2.13.0 | 2.11.0 | [`flash-attn-wheels-cu130`](https://github.com/CreateIntelligens/VoxCPM360/releases/tag/flash-attn-wheels-cu130) |
| cu128 | 2.6.3 | 2.11.0 | 2.11.0 | [`flash-attn-wheels-cu128`](https://github.com/CreateIntelligens/VoxCPM360/releases/tag/flash-attn-wheels-cu128) |

torchaudio 的版號自 2.12 起與 torch 脫鉤，兩者不必同號。

手動取得（正常情況下 build 會自動下載，不需要這步）：

```bash
gh release download flash-attn-wheels-cu130 -R CreateIntelligens/VoxCPM360 \
  --pattern 'flash_attn-2.8.3-cp311-cp311-linux_aarch64.whl' --dir wheels/
```

導出後上傳到對應的 Release，其他機器即可免編譯：

```bash
gh release upload flash-attn-wheels-cu130 -R CreateIntelligens/VoxCPM360 \
  wheels-out/flash_attn-2.8.3-cp311-cp311-linux_x86_64.whl
```

> BuildKit 會回收舊的編譯層，`--target flash-wheel` 不保證命中快取。
> 導出前先確認是否真的需要重編。
