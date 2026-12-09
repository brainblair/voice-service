# BM1688 语音告警查询

本项目在 BM1688 上运行语音告警查询，对应 R11 和 R12。`edge-voice.service` 支持两种输入模式。`wav` 模式通过本机 socket 接收音频文件，适合音频硬件未接入时联调。`alsa` 模式通过麦克风收音并用扬声器播报。两种模式共用模型和告警库，同一时间启用一种。

## 项目架构

```mermaid
flowchart TD
    Service["systemd · edge-voice.service"] --> Mode{"config.yaml 中的 capture.mode"}
    Mode -->|alsa| Mic["ALSA 麦克风采集"]
    Mode -->|wav| Socket["本机 socket 接收 wake.wav 和可选的 question.wav"]
    Mic --> KWS{"KWS 检测到你好小亚？"}
    Socket --> KWS
    KWS -->|ALSA 唤醒| ASR["Silero VAD 分段 → X-ASR 转写"]
    KWS -->|WAV 唤醒且提供问题| ASR
    KWS -->|WAV 未命中或只测唤醒| Result["返回 awake 和可用的逐字分数"]
    KWS -->|ALSA 未命中| Mic
    ASR --> Dialog{"edge-voice-dialog 判断意图"}
    Dialog -->|查询当前告警| DB["只读 SQLite 中的活动告警"]
    Dialog -->|其他问题| Unknown["未知"]
    DB --> TTS["CuteTTS 合成"]
    Unknown --> TTS
    TTS -->|alsa| Speaker["扬声器播报"]
    TTS -->|wav| Reply["返回答复文本和合成 WAV"]
```

| 组件 | 职责 |
| --- | --- |
| `edge_voice.py` | 读取配置，组织语音问答，并调用查询程序 |
| `dialog_router.py` | 汇总识别文本的对话入口，读取结构化意图及答复供语音与命令行使用 |
| `bm1688_audio.py` | 顺序加载 KWS、X-ASR、Silero VAD 和 CuteTTS，管理录音、识别和播放 |
| `wav_input.py` | 通过本机 socket 收发 WAV，复用服务已经加载的模型 |
| `edge-voice-dialog` | 匹配当前告警问题，通过现有告警查询逻辑只读 `edge_alarm_event` 中 `status = 'active'` 的记录 |
| `bin/edge-voice` | ARM64 可执行入口，调用系统 `python3` 和独立运行库 |
| `edge-voice.service` | 通过 systemd 管理语音进程和开机自启 |

告警采集服务继续维护现场 SQLite 数据库。语音程序集成的是原生告警表 `edge_alarm_event`。南向业务库的 `business_fault` 使用另一套结构，接入后才能从语音查询。

## 部署

### 从已有安装包提取模型

如果板端已有共享模型，可直接进入对应模式的安装步骤。需要从旧 `.run` 导入模型时，把 [提取脚本](extract-bm1688-models.sh) 传到旧包所在目录，在板端执行。

```sh
df -h /data
sudo sh ./extract-bm1688-models.sh ./edge-voice-bm1688-0.1.3.run
```

脚本校验旧包，从中提取 `models/` 到 `/data/edge-agent/voice-deploy/models/`，约占 1.06 GiB。目标目录已经存在时，脚本会停止并保留现有文件。提取成功后可将板端旧 `.run` 移出数据盘以回收空间。

### 部署前准备

板端需要 BM1688、Ubuntu 22.04 ARM64、CPython 3.10、Sophon 驱动及 BMRuntime 和 libsndfile。`alsa` 模式还需要可用的录音和播放设备，以及 `arecord`、`aplay`。服务直接调用系统 `python3`，运行库从数据盘加载，无需 `venv`、`ensurepip` 或 `pip`。

在板端进入 `edge-voice-bm1688-0.1.13.run` 所在目录，按下面的模式执行。首次安装运行库时，需要把 `edge-voice-runtime-cpython310-v1.tar.gz` 一起传过去，在所选安装命令末尾加 `--runtime ./edge-voice-runtime-cpython310-v1.tar.gz`。已装过同一运行库的板卡只需传程序包，共享模型也直接复用。

### WAV 模式安装与运行

```sh
sudo sh ./edge-voice-bm1688-0.1.13.run --input wav
```

`--input wav` 将 `capture.mode` 设为 `wav`。服务从 `/data/edge-agent/voice-deploy/run/voice.sock` 接收文件。把本项目的 `test/` 目录复制到板端 `/data/voice-service/`。之前已复制过的板卡只需更新 `test/run.sh`。

```sh
cd /data/voice-service/test

# 只测 KWS 唤醒
sh ./run.sh ./wake.wav

# 唤醒后问当前告警，保存 CuteTTS 合成结果
sh ./run.sh ./wake.wav --question-wav ./question.wav --output ./reply.wav
```

输入格式为 16 kHz、单声道、16 位 PCM WAV，每段最长 10 秒。`awake: true` 表示唤醒成功。完整问答会打印识别文本和答复，并将 TTS 音频写到 `--output` 指定的新文件。测试期间服务持续运行。样例和诊断说明见 [WAV 直送测试](test/README.md)。

### ALSA 麦克风模式安装与运行

接好麦克风和扬声器后，分别查看可用的录音和播放设备。

```sh
arecord -l
aplay -l
```

把下面的设备值换成实际的 ALSA PCM 名称，例如 `plughw:0,0`，卡号和设备号分别以两个列表为准。回到安装包所在目录执行安装。

```sh
sudo sh ./edge-voice-bm1688-0.1.13.run --input alsa \
  --capture-device '填入实际录音设备' \
  --playback-device '填入实际播放设备'
```

服务启动后，说「你好，小亚」，再问「现在有什么告警？」。播报结束后可以继续追问，空闲 8 秒后回到等待唤醒。

修改 `conversation.listen_timeout_seconds` 可调整继续听的秒数。保存后重启服务并查看日志。

```sh
vim /data/edge-agent/voice-deploy/edge-voice-bm1688/config.yaml
sudo systemctl restart edge-voice.service
sudo tail -F /data/edge-agent/voice-deploy/log/edge-voice.log
```

### 切换模式

可重新执行目标模式的安装命令，也可编辑 `/data/edge-agent/voice-deploy/edge-voice-bm1688/config.yaml`，将 `capture.mode` 改成 `wav` 或 `alsa`。切换到 ALSA 时同时检查录音和播放设备配置。保存后执行 `sudo systemctl restart edge-voice.service`。

安装器校验共享模型，再等待服务就绪并设置开机自启。启动失败时，安装器会恢复上一版服务。两种模式切换时无需重传模型或运行库。

### 配置音频设备和真实告警库

安装时可用 `--capture-device`、`--playback-device` 和 `--alarm-db` 指定设备和库路径。升级保留已有配置，并将旧默认唤醒词「你好小检」迁移为「你好小亚」。自定义唤醒词会随配置保留。

| `config.yaml` 配置项 | 填写方式 |
| --- | --- |
| `capture.mode` | `alsa` 使用实体设备，`wav` 通过本机 socket 接收 WAV |
| `capture.device`、`playback.device` | 填板端实际使用的 ALSA 采集和播放设备 |
| `capture.channels`、`capture.mic_channel` | 填采集通道数和麦克风通道索引，索引从 0 开始。输入格式为 16 kHz、16 位 PCM |
| `models.*.project` | 模型项目目录。安装器在每个版本里建立指向共享 `models/` 的链接 |
| `alarms.databases` | 真实告警 SQLite 路径。默认项为 `/data/edge-agent/data/gps-clock-alarms.sqlite3`，可追加现场使用的其他原生告警库 |
| `alarms.rule_titles` | 配置规则 ID 对应的播报名称 |

### 调整 KWS 阈值

在同一个板端 `config.yaml` 的 `models.kws` 下修改，WAV 与 ALSA 共用这些设置。保存后执行 `sudo systemctl restart edge-voice.service`。WAV 测试结果中的 `candidate_tokens` 会显示候选字使用的阈值。

| 字段 | 默认值 | 对「你好小亚」的作用 |
| --- | --- | --- |
| `threshold` | `0.75` | 综合分数门槛。该词的综合分数取「你、好」得分的几何平均 |
| `token_threshold` | `0.75` | 「你、好」各自必须达到的单字阈值，两字使用同一个配置值 |
| `default_suffix_threshold` | `0.50` | 后缀字的默认阈值。「小」当前使用这个值 |
| `suffix_thresholds.你好小亚.亚` | `0.03` | 「亚」的联调阈值，覆盖默认后缀阈值。也可在同一词下给「小」指定独立阈值 |
| `min_all_token_score` | `0.10` | 全部对齐字的几何平均分数下限 |
| `required_hits` | `2` | 唤醒前必须连续命中的窗口数，允许设置为 1 到 5 |

分数阈值要求大于 `0` 且不高于 `1`。升级时安装器会补齐新增字段，已有调参值会保留。此前「你、好」的单字阈值跟随 `threshold`，升级时会用原 `threshold` 的值初始化 `token_threshold`。

安装后可用命令行验证真实库查询。单独检查模型加载前应停止语音服务，以免同时加载两套模型。

```sh
cd /data/edge-agent/voice-deploy/edge-voice-bm1688
./bin/edge-voice --ask "现在有什么告警？"
./bin/edge-voice --check-models
```

## 使用

### 告警答复

两种模式都查询真实告警库。告警恢复后，下一次查询会将该条告警从答复中移除。

| 查询结果 | 播报 |
| --- | --- |
| 有活动告警 | 播报告警数量，按级别从高到低读出告警 |
| 查询成功且没有活动告警 | 「当前无活动告警」 |
| 告警库不可读 | 「当前告警状态暂时无法确认」；部分库不可读时提示覆盖不全 |
| 问历史告警或其他问题 | 「未知」 |

### 对话结果与 LLM 接入位置

`dialog_router.resolve_dialog()` 是 WAV、ALSA 和命令行的共同对话入口。它调用 `edge-voice-dialog --json`，读取带版本的 JSON 结果。`edge-voice-dialog` 默认仍可输出纯文本。

```json
{"schema_version": 1, "intent": "unknown", "reply": "未知"}
```

`current_alarms` 表示匹配了当前告警查询。告警库不可读时也保留该意图，并返回查询状态。`unknown` 表示规则未匹配，现有答复是「未知」。WAV 完整问答会额外返回 `intent`。后续可在 `resolve_dialog()` 为 `unknown` 分支接入文本问答，继续沿用现有音频输入、TTS 和告警查询链路。

### 服务管理和日志

```sh
systemctl is-enabled edge-voice.service
systemctl status edge-voice.service
sudo journalctl -u edge-voice.service -b -f
sudo systemctl restart edge-voice.service
sudo systemctl stop edge-voice.service
```

修改 `config.yaml` 后重启服务即可。前台联调时先停掉服务，再运行 `./bin/edge-voice` 查看终端输出。

语音进程的运行日志在 `/data`，每个文件最多约 2 MiB，保留 3 个轮转文件。systemd 状态和标准错误可用 `journalctl` 查看。唤醒、识别和播放事件可按组件筛选。

```sh
sudo tail -F /data/edge-agent/voice-deploy/log/edge-voice.log
sudo tail -F /data/edge-agent/voice-deploy/log/edge-voice.log | grep --line-buffered '\[KWS\]'
```

WAV 和 ALSA 每完成一次 KWS 窗口判定，就输出一条 `[KWS] Window`。日志内容为每个唤醒字的置信度，例如 `你=0.998535 好=1 小=0.999512 亚=0.0630493`。完整候选使用对齐分数，其余窗口使用各字峰值。`--` 表示该窗口没有可用分数。

### 安装位置和磁盘占用

| 位置 | 内容 |
| --- | --- |
| `/data/edge-agent/voice-deploy/models/` | 共享模型与配套文件 |
| `/data/edge-agent/voice-deploy/runtime/` | 按版本保存的共享运行库 |
| `/data/edge-agent/voice-deploy/run/voice.sock` | WAV 模式的本机音频输入 socket |
| `/data/edge-agent/voice-deploy/releases/install.*/edge-voice-bm1688/` | 每次安装保存程序、配置和共享目录链接。旧程序可用于回退 |
| `/data/edge-agent/voice-deploy/edge-voice-bm1688` | 指向当前版本的符号链接 |
| `/etc/systemd/system/edge-voice.service` | 服务配置。开机自启还会在 `multi-user.target.wants/` 下增加链接 |
| `/data/edge-agent/voice-deploy/log/` | 轮转语音日志 |

数据盘需容纳共享模型、共享运行库、程序包及保留的旧程序。安装器不会清理早期一体包及其部署目录。语音临时文件写入版本目录的 `tmp/`。

### 命令行验证

`--ask` 直接查询真实数据库并打印答复，适合排查告警数据。可用 `--alarm-db` 临时指定库路径，重复传入该参数可查询多个库。使用离线快照时，结果只代表快照时刻。`--check-models` 只验证模型能否加载，完整音频链路需通过前台或 systemd 启动后实测。

从源码构建查询程序时，将 `voice-service` 和现有项目的 `alarm-service` 源码放在同一上级目录，CMake 会引用同级的告警核心库。

Windows 可用 `cmake -S voice-service -B .test-tmp/edge-voice-standalone` 配置，再构建 `edge-voice-dialog` 目标。运行 `edge_voice.py --dialog <程序路径> --demo` 可用文本模拟唤醒和识别，验证活动告警过滤和「未知」回复。主机查询回归与 ARM64 模拟查询已通过，目标板的真实录音、模型推理和播放仍需联调。

使用 Zig 0.13.0 交叉编译入口 `zig cc -target aarch64-linux-gnu.2.35 -mcpu=cortex_a53 -O2 -s launcher.c -o edge-voice`。用 `build_bm1688.py` 生成 ARM64 查询程序，再用 `package_bm1688.py --kind program`（传入 `--launcher` 和 `--dialog`）和 `make_installer.py` 制作 `.run`。`package_bm1688.py --kind runtime` 生成 `.tar.gz` 运行库。没有旧安装包时，可用 `--kind models` 生成模型归档并把其中的 `models/` 放到共享目录。

Git 仓库保存源码、合成测试音频以及 `dist/` 中的程序包和运行库。旧版 `edge-voice-bm1688-0.1.3.run` 保留在本地用于提取权重。需要重建制品时，打包脚本从各模型项目读取依赖。
