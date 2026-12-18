[目录](README.md) · 01 / 05

# 从权重到第一条回答

第一次在 Colab 里点运行，最让我困惑的是，模型还没下载，怎么先编译了？

把它拆成三样东西就好理解了。**推理引擎**是能执行计算的程序，**权重**是训练出来的数值，**客户端**把输入交给程序，再显示结果。编译 `llama-server` 和下载权重可以交换顺序。到加载那一步，两者才必须对得上。现成二进制如果支持你的系统、GPU 后端和模型架构，也可以省掉编译。

这里的“自己部署”是在 Colab 的远程虚拟机上运行服务。笔记本电脑只打开浏览器时，模型没有占用笔记本的显存。第二篇才是在自己电脑上跑。

## 先读懂文件名

以 [Qwen4-35B-A3B 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 为例：

- B 表示十亿。官方按 35B 主体、每个 token 激活约 3B 来描述，另列约 20B 的 n-gram 嵌入和 2B 的多 token 预测模块（MTP）。不同发布包包含的组件可能不同。
- MoE 叫混合专家。可以把专家理解为多套可选的计算分支，路由器根据输入选择其中一部分。下一步可能选到另一组，所以不能只准备 3B 权重。
- n-gram 表可按一段相邻 token 组成的模式查向量。表大、每次读取的行少，部署时可以考虑把这部分放在主存，并观察速度变化。
- FP16 和 BF16 每个数都占 2 字节。BF16 留给指数的位更多，范围更宽，有效数字更少。Q4 一般表示使用了约 4 位的量化方案，分组参数和混合精度会改变最终大小。

架构给出计算规则，权重给出具体数字。开放权重只说明能按相应条件拿到参数，训练数据、训练脚本、再分发权限还要各自查证。

### 两个分片都要下载吗？

看 [Unsloth 的 UD-IQ2_XXS 目录](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XXS)。这是一套社区量化版本。GGUF 是引擎读取的文件格式，里面能存张量、类型和模型元数据。文件名中的量化标签用于选版本，分片编号标出同一套文件的各个部分。

| 文件名末尾 | 字节数 |
| --- | ---: |
| `00001-of-00002.gguf` | 11,876,524,128 |
| `00002-of-00002.gguf` | 11,520,258,240 |
| 合计 | 23,396,782,368 |

约 23.40 GB，换成二进制单位是 21.79 GiB。两个分片放同一目录，保留原名，给引擎传第一片。切换量化版本时重新核对目录，别把另一档量化的第二片随手拼进来。参阅[发布者对第二片的说明](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md)。

**为什么约 15 GiB 的显卡有机会运行这套文件？** 文件可以分布在显存和主存。笔记里用过 `-ot "per_layer_token_embd=CPU"`，指定匹配的张量放在 CPU 端。以加载日志里的实际分配为准。还要给上下文缓存和临时计算留空间。光靠文件大小无法保证某张卡能跑。

## 最小复现路线

下面是按实验整理的 Linux / Colab **示例**，需要支持该模型的 llama.cpp、CUDA 环境和充足的内存与磁盘。每个 Bash 块在同一个工作目录运行。在 Colab 中，Bash 块首行另加 `%%bash`。下载前先检查资源和当前费率。

```bash
set -e
nvidia-smi
free -h
df -h .
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp rev-parse HEAD
cmake -S llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j 2
build/bin/llama-server --version
```

第一次构建会花时间。先记下提交号，后面复现可用同一版本。如果换了 Colab 运行时，先确认文件还在、GPU 是否变化。[Colab FAQ](https://research.google.com/colaboratory/faq.html) 说明了资源的动态性。不要把某次分配到的 A100、T4、L4 或每小时用量当成保证。

安装下载工具后，只拉所选目录。以下命令会下载约 23.4 GB。

```bash
set -e
python -m pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ2_XXS/*.gguf' --local-dir models
wc -c models/UD-IQ2_XXS/*.gguf
```

在同一运行时执行下方 Python。用后台子进程让后续单元还能发请求。仅监听回环地址，Colab 里的 127.0.0.1 指向那台虚拟机。

```python
import subprocess
from pathlib import Path

parts = sorted(Path("models/UD-IQ2_XXS").glob("*.gguf"))
assert [f.stat().st_size for f in parts] == [11876524128, 11520258240], "重新核对分片和版本"
with open("server.log", "w") as log:
    server = subprocess.Popen([
        "build/bin/llama-server", "-m", str(parts[0]), "--alias", "study",
        "--host", "127.0.0.1", "--port", "18080", "-np", "1",
        "-c", "8192", "-ngl", "99", "-ot", "per_layer_token_embd=CPU"
    ], stdout=log, stderr=subprocess.STDOUT)
```

这里先用一个并发槽，给它 8192 个 token 的上下文，尝试把尽量多的层放到 GPU。具体选项以所用版本的 `--help` 和[服务端文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)为准。换版本时如果分片大小变化，先检查发布者的文件清单。

```python
import requests

base = "http://127.0.0.1:18080"
print("进程返回码", server.poll())  # None 表示进程仍在
print(Path("server.log").read_text(errors="replace")[-1200:])
assert server.poll() is None
r = requests.get(base + "/health", timeout=5)
print(r.status_code, r.text)
```

连接被拒绝时看进程和日志，503 可能还在加载，稍后只重跑检查单元。确认 200 后再测一条短请求。

```python
r = requests.post(base + "/v1/chat/completions", timeout=120, json={
    "model": "study", "messages": [{"role": "user", "content": "用一句话解释串口。"}],
    "max_tokens": 256, "stream": False
})
print(r.status_code, r.text[:500])
r.raise_for_status()
print(r.json()["choices"][0]["message"].get("content"))
```

收到 200 后还要看正文、结束原因和 token 用量。若只看到推理过程或截断，先检查输出预算。实验结束时执行 `server.terminate()` 和 `server.wait(timeout=30)`，保存必要记录，再释放云端运行时。

## 两个真实卡点

**8080 绑定失败。** 当时改到 18080 后继续。绑定报错本身不能证明是哪个程序占用了端口。换端口时要一起改启动参数、健康检查和客户端地址。反复重跑启动单元前先看旧进程是否还活着。

**短请求能答，接到桌面客户端却失败。** 当时记录的客户端输入量级约 102.6K，早期配置只有 8192。系统提示、工具定义、历史对话都可能占空间。先关掉多余工具、开空会话，比较同一句话的请求长度，再考虑加大上下文。后来尝试了 L4 和 128K 配置，配置值本身不能证明长文本回答准确。涉及跨机访问时，本节回环示例只覆盖服务端自测。

## 看懂两种速度

Prefill 是读入已有提示并建立缓存，Decode 是逐步追加输出。历史对话中转述过约 485 和 50 token/s 两个数，分别对应这两个阶段，未保留完整基准条件。假设读 970 个 token、写 100 个 token，粗估耗时为 970/485 + 100/50 ≈ 4 秒，另有排队和通信等开销。不能用第一项估算全文生成速度。

**复习题**　现在下载了所有权重，但模型启动时报“不识别架构”，应该重下哪个分片？先查引擎版本和模型支持情况，再核对文件完整性。重下同样的数据无法给程序增加新的计算逻辑。

[下一篇 · 在 CPU 上看一次推理](02-forward.md)
