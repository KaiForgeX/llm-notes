[目录](README.md) · 02 / 04

# 60 MB 的文件里，藏着几张表？

先把 GPU 和网络拿掉。用 [Karpathy 的 llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb) 和 stories15M 看一个小模型怎样续写。它和第一篇的 llama.cpp 是两个独立项目，文件格式也不同。这里不需要下载 Qwen。

## 先跑起来

准备 Git、C 编译器和约 61 MB 的[模型文件](https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin)。在新的空目录执行：

```bash
git clone https://github.com/karpathy/llama2.c.git
cd llama2.c
git checkout --detach 350e04fe35433e6d2941dce5a1f53308f87058eb
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin -o stories15M.bin
```

PowerShell 7 下也可以用 `curl.exe`。保留仓库自带的 `tokenizer.bin`，在仓库根目录运行。Linux 可以按[上游用法](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/README.md#L27-L51)编译：

```bash
gcc -O3 run.c -lm -o run
./run stories15M.bin -i Once -t 0 -n 64
```

### Windows 复现实录

我用的是 PowerShell 7 和 MinGW-w64 GCC 16.1.0。只编译 run.c 时链接器找不到 mmap 和 munmap；加上 win.c 后又遇到两个错误。这个版本的 [win.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/win.c#L131-L180) 第 136 行向 VirtualProtect 传的指针类型不匹配，第 175 行还重复定义了工具链已有的 clock_gettime。

下面只为这个版本生成临时副本。先用 `gcc --version` 确认工具链，已有可用程序可直接跳过。如果系统没有 clock_gettime，不能删掉兼容实现。

```powershell
$s = Get-Content win.c -Raw -Encoding ascii
if ($s -notmatch 'uint32_t oldProtect = 0;' -or $s -notmatch '// Portable clock_gettime') { throw 'Check revision' }
if (Test-Path win-local.c) { throw 'win-local.c already exists' }
$s = $s.Substring(0,$s.IndexOf('// Portable clock_gettime')).Replace('uint32_t oldProtect = 0;','DWORD oldProtect = 0;')
Set-Content win-local.c $s -Encoding ascii -NoNewline
gcc -O3 run.c win-local.c -lm -o demo.exe
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
.\demo.exe stories15M.bin -i Once -t 0 -n 64
```

这次从上游提交导出干净源码后复现，开头为 “Once upon a time, there was a little girl named Lily.”。温度 0 选择得分最大的 token，64 是循环步数上限，含提示处理。一次读数约 119.54 tok/s。早期没带这些参数的运行记录约 166.29 tok/s。两次输入、长度等条件不同，不能据此认定性能下降。[计时逻辑](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L743-L780)跳过第一步，也没有把提示和生成完全分开。

## 拆开 60,816,028 字节

本次检查点 SHA-256 为 `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a`。文件名里的 15M 指约 1500 万个参数。用 Python 读前 28 字节即可验证下面的尺寸。

```python
import struct
from pathlib import Path

p = Path("stories15M.bin")
with p.open("rb") as f:
    print(struct.unpack("<7i", f.read(28)))
print(p.stat().st_size)
```

输出 `(288, 768, 6, 6, 6, 32000, 256)`，依次是向量宽度、前馈层中间宽度、层数、查询头数、KV 头数、词表大小、最大序列长度。这是[旧版检查点的布局](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L111-L163)，只适用于这个例子。这里词表大小为正，输入和输出共享一套矩阵。

| 内容 | 计算 | 字节数 |
| --- | --- | ---: |
| 配置 | 7 × 4 | 28 |
| 词嵌入 | 32000 × 288 × 4 | 36,864,000 |
| 注意力的 Q、K、V、O 四个矩阵 | 6 × 4 × 288 × 288 × 4 | 7,962,624 |
| 前馈网络的三个矩阵 | 6 × 3 × 288 × 768 × 4 | 15,925,248 |
| 归一化系数 | (6 × 2 + 1) × 288 × 4 | 14,976 |
| 旧布局保留的位置数据 | 256 × 48 × 4 | 49,152 |
| 合计 | 与文件大小相同 | 60,816,028 |

所以词嵌入约占 61%。另外那个 tokenizer.bin 保存文本片段和分词需要的信息。一个负责把文本变成编号，另一个按编号取向量。

## 在断点里跟一个 token

阅读顺序从 [generate](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L729-L778) 开始。循环每次把一个编号和当前位置交给 forward，得到一张候选得分表。提示还没读完就取提示里的下一个编号，读完才交给 sample。

1. **查表。** [run.c 245–246 行](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L245-L246)按 token × 288 找到起点。假设编号为 7，跳过 2016 个 float，也就是 8064 字节，复制接下来的 288 个数到 x。编号 7 仅用于说明地址运算。
2. **写缓存。** [252–263 行](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L252-L263)先对 x 做 RMSNorm，按均方根调整尺度，再用三套权重得到 Q、K、V。Q 表示当前要找什么，K 用来匹配，V 提供要取回的内容。K、V 直接写入该层当前位置。
3. **加位置信息。** [264–279 行](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L264-L279)把 Q 和 K 每两个分量配成一对，按位置旋转。两个位置的旋转角之差会影响点积，这就是 RoPE。这里 V 不旋转。
4. **读历史。** [281–321 行](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L281-L321)每头处理 288/6 = 48 个数。用当前 Q 与位置 0 到 pos 的 K 做点积，除以 √48，按位置做 softmax，再加权求和 V。两个位置若归一化前得分都是 0，权重就各为 0.5，得到两个 V 的平均值。
5. **加回原向量。** [322–360 行](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L322-L360)先把多头结果投影后加回 x，再经过归一化、带门控的前馈网络（FFN），再加回 x。两次加法叫残差连接。中间向量可以扩到 768，做加法时已回到 288。
6. **选下一个编号。** 最后的矩阵乘法产生 32000 个未归一化分数（logits）。[691–712 行](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L691-L712)温度为 0 时直接取最大值；正温度时调整分数再转概率，可按 top-p 只在累计概率达到阈值的一组候选里抽样。这里比较的是词表候选，第四步比较的是历史位置。

## 缓存究竟省了什么？

令层号从 0 开始。第 2 层、位置 3 的 K 从第 `(2 × 256 + 3) × 288 = 148320` 个 float 偏移处开始。下一步直接复用已经旋转过的 K 和之前的 V，仍需拿新的 Q 去读历史。

这份代码[预分配两块缓存](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L75-L90)，合计 2 × 6 × 256 × 288 × 4 = 3,538,944 字节，即 3.375 MiB。它是运行时开销，没有算进权重文件。不同 KV 头数、缓存类型或混合注意力架构要重新算。

**自己试试**　只把最大长度从 256 假设为 512，其他量不变，缓存会变成 6.75 MiB。这个算式能预测分配量，不能证明模型在新长度上仍能答对。

[下一篇 · 整数和缩放因子](03-quant.md)
