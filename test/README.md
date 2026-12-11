# BM1688 WAV 直送测试（R11/R12）

以下命令用于 WAV 输入模式。升级到 `0.1.15` 可复用已部署的模型和运行库。

```sh
cd /data/voice-service
sudo sh ./dist/edge-voice-bm1688-0.1.15.run --input wav
```

更新板端 `/data/voice-service/test/run.sh` 后，由 `linaro` 直接发送 WAV。

```sh
cd /data/voice-service/test
sh ./run.sh
```

默认将 `wake.wav` 直接发到板端 Unix socket。KWS 在正在运行的 `edge-voice.service` 进程里推理，返回 `awake`、连续命中次数和可用的单字分数。`awake: false` 表示该 WAV 未满足唤醒条件。模型无法找到按序匹配的候选字时，结果里没有 `candidate_tokens`。

`candidate_score` 对「你好小亚」取「你、好」的几何平均。默认「你、好」各为 `0.75`，「小」为 `0.50`，「亚」联调值为 `0.03`，并要求连续命中两个窗口。可在板端同一个 `config.yaml` 的 `models.kws` 下调整，见 [修改配置](../README.md#修改配置)。

服务每次 KWS 推理只记录各字的置信度。可先开一个终端跟踪日志，再发送 WAV。

```sh
sudo tail -n 0 -F /data/edge-agent/voice-deploy/log/edge-voice.log \
  | grep --line-buffered -F '[KWS] Window'
```

日志格式为 `你=0.998535 好=1 小=0.999512 亚=0.0630493`。完整候选使用单字对齐分数，其余窗口用各字峰值。`--` 表示没有可用分数，唤醒结果仍由 `run.sh` 的 JSON 输出提供。

要继续测试识别、真实告警查询和 TTS，带上第二段音频。

```sh
sh ./run.sh ./wake.wav --question-wav ./question.wav --output ./reply.wav
```

`reply.wav` 由板端 TTS 合成，终端会显示答复文本和意图 `current_alarms` 或 `unknown`。默认样例是 Windows 中文合成语音。可替换成真人录音，格式为 16 kHz、单声道、16 位 PCM WAV，每段最长 10 秒。测试无需麦克风或扬声器，脚本也无需重启服务。
